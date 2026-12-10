//! Playing games: one game ([`play_game`]), many games in parallel
//! ([`run_jobs_with`]) and per-pairing summaries ([`summarize`]).
//!
//! Every game's seeds derive from `(seed, pairing, pair index)` (game seed)
//! and the player index (agent seeds) only, and every game builds fresh
//! players, so results do not depend on the number of threads or on
//! scheduling (only the measured times do).

use std::io::IsTerminal;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fow_core::{Color, DrawReason, Game, Move, Outcome};
use fow_agents::make_player;
use fow_engine::{mix_seed, AgentInfo, Limits, Player};

use crate::stats::{elo_ci, mean_ci95, Wdl};

/// One game to play: player indices (into the spec list) and the game seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub white: usize,
    pub black: usize,
    pub seed: u64,
    /// Index of the pairing (match = 0) and of the colour-swapped pair.
    pub pairing: usize,
    pub pair: usize,
}

/// Referee-side per-colour statistics of one game. Agents never see these.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SideStats {
    pub moves: u32,
    /// Moves after which the opponent could capture our king in the true
    /// position.
    pub capturable: u32,
    /// ... and the opponent did so on the next ply.
    pub exploited: u32,
    /// Total thinking time in `choose_move` (ns).
    pub think_ns: u64,
    /// Total time in `observe` (ns): belief updates for belief agents.
    pub observe_ns: u64,
}

#[derive(Clone, Debug)]
pub struct GameRecord {
    pub job: Job,
    pub outcome: Outcome,
    pub moves: Vec<Move>,
    /// Indexed by colour.
    pub side: [SideStats; 2],
}

impl GameRecord {
    pub fn plies(&self) -> u32 {
        self.moves.len() as u32
    }

    /// Score of player index `p` (must be one of the two players).
    pub fn score_of(&self, p: usize) -> f32 {
        let c = if self.job.white == p {
            Color::White
        } else {
            Color::Black
        };
        self.outcome.score_for(c)
    }
}

/// Seed of pair `pair` in pairing `pairing`.
pub fn game_seed(seed: u64, pairing: usize, pair: usize) -> u64 {
    mix_seed(mix_seed(seed, pairing as u64), pair as u64)
}

/// Colour-balanced jobs for one pairing of players `a` and `b`: `games`
/// rounded up to an even number; game `2k` has `a` as White, `2k + 1` the
/// same seed with colours swapped.
pub fn pairing_jobs(a: usize, b: usize, games: usize, seed: u64, pairing: usize) -> Vec<Job> {
    let pairs = games.div_ceil(2);
    let mut v = Vec::with_capacity(2 * pairs);
    for pair in 0..pairs {
        let s = game_seed(seed, pairing, pair);
        v.push(Job {
            white: a,
            black: b,
            seed: s,
            pairing,
            pair,
        });
        v.push(Job {
            white: b,
            black: a,
            seed: s,
            pairing,
            pair,
        });
    }
    v
}

/// Callback for every ply: game after the move, the move, mover's info.
pub type PlyHook<'a> = &'a mut dyn FnMut(&Game, Move, Option<AgentInfo>);

/// Seed handed to player `player` (index into the spec list) in a game
/// with seed `game_seed`. Keyed by player, not colour, so the colour-swapped
/// twin of a self-play game is a different game.
pub fn agent_seed(game_seed: u64, player: usize) -> u64 {
    mix_seed(game_seed, player as u64)
}

/// Plays one game. Players and their seeds are indexed by colour; each gets
/// `new_game(colour, seed)` and every observation.
pub fn play_game(
    players: [&mut Player; 2],
    seeds: [u64; 2],
    max_plies: u32,
    limits: &Limits,
    mut hook: Option<PlyHook>,
) -> (Game, [SideStats; 2]) {
    let ps = players;
    let mut game = Game::new().with_max_plies(max_plies);
    for c in Color::ALL {
        ps[c.index()].new_game(c, seeds[c.index()]);
    }
    let mut stats = [SideStats::default(); 2];
    for c in Color::ALL {
        let t = Instant::now();
        ps[c.index()].observe(&game.observation(c));
        stats[c.index()].observe_ns += t.elapsed().as_nanos() as u64;
    }
    let mut pending = [false; 2];
    while !game.is_over() {
        let mover = game.side_to_move();
        let (mi, oi) = (mover.index(), (!mover).index());
        let t0 = Instant::now();
        let m = ps[mi].choose_move(&game, limits);
        stats[mi].think_ns += t0.elapsed().as_nanos() as u64;
        stats[mi].moves += 1;
        if let Err(e) = game.push(m) {
            panic!("{} played an illegal move: {e}", ps[mi].name());
        }
        if pending[oi] {
            pending[oi] = false;
            if game.outcome() == Some(Outcome::Win { winner: mover }) {
                stats[oi].exploited += 1;
            }
        }
        if !game.is_over() {
            let pos = game.position();
            if pos
                .king_square(mover)
                .is_some_and(|k| pos.attacks_square(!mover, k))
            {
                stats[mi].capturable += 1;
                pending[mi] = true;
            }
        }
        if let Some(h) = hook.as_mut() {
            h(&game, m, ps[mi].last_info());
        }
        for c in Color::ALL {
            let t = Instant::now();
            ps[c.index()].observe(&game.observation(c));
            stats[c.index()].observe_ns += t.elapsed().as_nanos() as u64;
        }
    }
    (game, stats)
}

/// Plays all jobs on `threads` threads; results are in job order. With
/// `inner > 0` every game thread runs its agents' internal parallel work
/// (belief updates) on a private pool of `inner` threads instead of the
/// shared global pool, which bounds the total CPU use to about
/// `threads * inner`. Results are identical for any thread counts.
pub fn run_jobs_with(
    specs: &[String],
    jobs: &[Job],
    threads: usize,
    inner: usize,
    max_plies: u32,
    limits: &Limits,
) -> Vec<GameRecord> {
    let n = jobs.len();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<GameRecord>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let progress = std::io::stderr().is_terminal() && n >= 20;
    let step = (n / 50).max(1);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, n.max(1)) {
            s.spawn(|| {
                let pool = (inner > 0).then(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(inner)
                        .build()
                        .expect("thread pool")
                });
                let work = || loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let job = jobs[i];
                    let mut w = make_player(&specs[job.white]).expect("spec validated");
                    let mut b = make_player(&specs[job.black]).expect("spec validated");
                    let seeds = [agent_seed(job.seed, job.white), agent_seed(job.seed, job.black)];
                    let (game, side) = play_game([&mut w, &mut b], seeds, max_plies, limits, None);
                    *slots[i].lock().unwrap() = Some(GameRecord {
                        job,
                        outcome: game.outcome().expect("finished"),
                        moves: game.moves().to_vec(),
                        side,
                    });
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if progress && (d.is_multiple_of(step) || d == n) {
                        eprint!("\r  {d}/{n} games");
                    }
                };
                match &pool {
                    Some(p) => p.install(work),
                    None => work(),
                }
            });
        }
    });
    if progress {
        eprint!("\r{}\r", " ".repeat(30));
    }
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every job ran"))
        .collect()
}

/// Outcome reason buckets.
pub const REASONS: [&str; 5] = ["king-capture", "fifty-move", "repetition", "no-moves", "max-plies"];

pub fn reason_index(o: &Outcome) -> usize {
    match o {
        Outcome::Win { .. } => 0,
        Outcome::Draw(DrawReason::FiftyMove) => 1,
        Outcome::Draw(DrawReason::Repetition) => 2,
        Outcome::Draw(DrawReason::NoLegalMoves) => 3,
        Outcome::Draw(DrawReason::MaxPlies) => 4,
    }
}

pub fn result_str(o: &Outcome) -> &'static str {
    match o.winner() {
        Some(Color::White) => "1-0",
        Some(Color::Black) => "0-1",
        None => "1/2-1/2",
    }
}

/// Referee-side FoW metrics of one player, aggregated.
#[derive(Clone, Copy, Debug, Default)]
pub struct SideAgg {
    pub games: u64,
    pub moves: u64,
    pub capturable: u64,
    pub exploited: u64,
    pub think_ns: u64,
    pub observe_ns: u64,
}

impl SideAgg {
    pub fn add(&mut self, s: &SideStats) {
        self.games += 1;
        self.moves += s.moves as u64;
        self.capturable += s.capturable as u64;
        self.exploited += s.exploited as u64;
        self.think_ns += s.think_ns;
        self.observe_ns += s.observe_ns;
    }

    pub fn capturable_rate(&self) -> f64 {
        self.capturable as f64 / self.moves.max(1) as f64
    }

    pub fn exploit_rate(&self) -> f64 {
        if self.capturable == 0 {
            f64::NAN
        } else {
            self.exploited as f64 / self.capturable as f64
        }
    }

    /// Mean `choose_move` time per move (µs).
    pub fn us_per_move(&self) -> f64 {
        self.think_ns as f64 / 1000.0 / self.moves.max(1) as f64
    }

    /// Mean `observe` time (belief updates) per own move (µs).
    pub fn observe_us_per_move(&self) -> f64 {
        self.observe_ns as f64 / 1000.0 / self.moves.max(1) as f64
    }

    /// Mean total compute (`choose_move` + `observe`) per own move (µs).
    pub fn total_us_per_move(&self) -> f64 {
        self.us_per_move() + self.observe_us_per_move()
    }
}

/// Summary of all games between players `a` and `b` (from `a`'s side).
#[derive(Clone, Debug)]
pub struct PairingSummary {
    pub a: usize,
    pub b: usize,
    pub games: usize,
    pub pairs: usize,
    pub wdl: Wdl,
    pub as_white: Wdl,
    pub as_black: Wdl,
    pub score: f64,
    pub ci95: f64,
    pub elo: f64,
    pub elo_lo: f64,
    pub elo_hi: f64,
    pub elo_clamped: bool,
    /// Score of the White player over all games.
    pub white_score: f64,
    pub mean_plies: f64,
    pub reasons: [usize; 5],
    /// FoW metrics of `a` and `b`.
    pub fow: [SideAgg; 2],
}

/// Summarises the records of one pairing.
pub fn summarize(a: usize, b: usize, recs: &[&GameRecord]) -> PairingSummary {
    let mut wdl = Wdl::default();
    let mut as_white = Wdl::default();
    let mut as_black = Wdl::default();
    let mut white = Wdl::default();
    let mut reasons = [0usize; 5];
    let mut fow = [SideAgg::default(); 2];
    let mut plies = 0u64;
    let mut by_pair: std::collections::BTreeMap<usize, (f64, u32)> = Default::default();
    for r in recs {
        let s = r.score_of(a);
        wdl.add(s);
        if r.job.white == a {
            as_white.add(s);
        } else {
            as_black.add(s);
        }
        white.add(r.outcome.score_for(Color::White));
        reasons[reason_index(&r.outcome)] += 1;
        plies += r.plies() as u64;
        let (ca, cb) = if r.job.white == a {
            (Color::White, Color::Black)
        } else {
            (Color::Black, Color::White)
        };
        fow[0].add(&r.side[ca.index()]);
        fow[1].add(&r.side[cb.index()]);
        let e = by_pair.entry(r.job.pair).or_default();
        e.0 += s as f64;
        e.1 += 1;
    }
    let xs: Vec<f64> = by_pair.values().map(|&(s, n)| s / n as f64).collect();
    let (score, ci95) = mean_ci95(&xs);
    let (elo, elo_lo, elo_hi, elo_clamped) = elo_ci(score, ci95, recs.len());
    PairingSummary {
        a,
        b,
        games: recs.len(),
        pairs: xs.len(),
        wdl,
        as_white,
        as_black,
        score,
        ci95,
        elo,
        elo_lo,
        elo_hi,
        elo_clamped,
        white_score: white.score(),
        mean_plies: plies as f64 / recs.len().max(1) as f64,
        reasons,
        fow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_independent_of_thread_count() {
        let specs = vec!["greedy".to_string(), "random".to_string()];
        let jobs = pairing_jobs(0, 1, 8, 42, 0);
        assert_eq!(jobs.len(), 8);
        assert_eq!(jobs[0].seed, jobs[1].seed);
        assert_eq!((jobs[1].white, jobs[1].black), (1, 0));
        let r1 = run_jobs_with(&specs, &jobs, 1, 0, 200, &Limits::NONE);
        let r3 = run_jobs_with(&specs, &jobs, 3, 0, 200, &Limits::NONE);
        for (x, y) in r1.iter().zip(&r3) {
            assert_eq!(x.moves, y.moves);
            assert_eq!(x.outcome, y.outcome);
            assert_eq!(x.side[0].capturable, y.side[0].capturable);
        }
        // Self-play: the colour-swapped twin is a different game.
        let same = vec!["greedy:temp=1".to_string(), "greedy:temp=1".to_string()];
        let r = run_jobs_with(&same, &pairing_jobs(0, 1, 2, 5, 0), 1, 0, 200, &Limits::NONE);
        assert_ne!(r[0].moves, r[1].moves);
        let refs: Vec<&GameRecord> = r1.iter().collect();
        let s = summarize(0, 1, &refs);
        assert_eq!(s.games, 8);
        assert_eq!(s.pairs, 4);
        assert_eq!(s.wdl.games(), 8);
        assert_eq!(s.as_white.games() + s.as_black.games(), 8);
        assert_eq!(s.reasons.iter().sum::<usize>(), 8);
    }

    #[test]
    fn belief_agents_from_the_full_registry() {
        // E4/E5 (fow-agents registry) play through the arena; results do
        // not depend on the number of game threads.
        let specs = vec![
            "search:worlds=4,depth=1,states=2000,kcworlds=8".to_string(),
            "bayes:worlds=8,states=2000".to_string(),
        ];
        let jobs = pairing_jobs(0, 1, 4, 9, 0);
        let r1 = run_jobs_with(&specs, &jobs, 1, 0, 120, &Limits::NONE);
        let r2 = run_jobs_with(&specs, &jobs, 2, 1, 120, &Limits::NONE);
        for (x, y) in r1.iter().zip(&r2) {
            assert_eq!(x.moves, y.moves);
            assert_eq!(x.outcome, y.outcome);
        }
        assert!(r1.iter().all(|r| r.side[0].observe_ns > 0 && r.side[1].observe_ns > 0));
        assert!(make_player("oracle-search:depth=2").unwrap().is_cheating());
    }

    #[test]
    fn capturable_metric_counts_referee_truth() {
        // 1.f3 e5 2.g4?? Qh4: White's second move leaves the king capturable
        // and Black (oracle) exploits it.
        let mut w = make_player("random").unwrap();
        let mut b = make_player("oracle-greedy").unwrap();
        let mut seen = 0;
        for seed in 0..20 {
            let seeds = [agent_seed(seed, 0), agent_seed(seed, 1)];
            let (g, st) = play_game([&mut w, &mut b], seeds, 200, &Limits::NONE, None);
            // The oracle never leaves its king capturable...
            assert_eq!(st[1].capturable, 0, "{:?}", g.moves());
            // ...and exploits every chance (one-ply king capture), which
            // ends the game.
            assert!(st[0].capturable <= 1);
            assert_eq!(st[0].exploited, st[0].capturable);
            seen += st[0].capturable;
        }
        assert!(seen > 0);
    }
}
