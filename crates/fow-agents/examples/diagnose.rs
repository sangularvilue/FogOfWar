//! Where does E5 (or E6) lose? Referee-side diagnostics of `search` or
//! `issearch` decisions (`--search issearch:...` selects E6; evaluation
//! only: the referee inspects the agent's belief after the fact; the agent
//! never sees any of this).
//!
//! ```text
//! cargo run --release -p fow-agents --example diagnose -- \
//!     [--search SPEC] [--opponent SPEC] [--games N] [--seed S] \
//!     [--threads T] [--belief-threads B] [--max-plies P]
//! ```
//!
//! Games run on `T` threads (default 3); every game runs inside its own
//! rayon pool of `B` threads (default 1), so belief times are per-core and
//! the machine load is bounded by `T·B`. Results do not depend on either.
//!
//! For every decision of the search agent it records whether the true
//! position is in the belief P (and its rank / log-weight), |P| and the
//! belief status, and the wall-clock time of every belief update. For every
//! move that leaves our king capturable in the **true** position it
//! classifies the cause:
//!
//! * `belief-lost`   — the true state is not in P;
//! * `avoidable`     — some legal move was safe in **every** state of P
//!   (DESIGN.md §7 "avoidable king loss"): a deliberate risk or a sampling
//!   miss of the search;
//! * `unavoidable`   — every move leaves the king capturable in some state
//!   of P;
//!
//! and splits `avoidable` by the agent's own estimate P_kc(m) of the move
//! it chose (0 = it never saw the danger in its sample). Calibration: the
//! sum of the agent's P_kc of its chosen moves over all decisions (the
//! expected number of king-capturable events) next to the actual count.

use std::collections::BTreeMap;

use fow_agents::common::sample_worlds;
use fow_agents::common::Tracker;
use fow_agents::issearch::{IsSearchAgent, IsSearchConfig};
use fow_agents::kingsafe::KingTest;
use fow_agents::search::{SearchAgent, SearchConfig};
use fow_agents::{make_agent, Agent};
use fow_belief::eval as beval;
use fow_core::{Color, Game, Move};
use fow_engine::{mix_seed, EngineConfig, Limits};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The engine under test: E5 `search` or E6 `issearch`.
enum Tested {
    E5(SearchAgent),
    E6(IsSearchAgent),
}

impl Tested {
    fn new(spec: &str) -> Tested {
        if spec.starts_with("issearch") {
            Tested::E6(IsSearchAgent::new(
                IsSearchConfig::parse(spec).expect("issearch spec"),
            ))
        } else {
            Tested::E5(SearchAgent::new(
                SearchConfig::parse(spec).expect("search spec"),
            ))
        }
    }

    fn new_game(&mut self, c: Color, seed: u64) {
        match self {
            Tested::E5(a) => a.new_game(c, seed),
            Tested::E6(a) => a.new_game(c, seed),
        }
    }

    fn observe(&mut self, obs: &fow_core::Observation) {
        match self {
            Tested::E5(a) => a.observe(obs),
            Tested::E6(a) => a.observe(obs),
        }
    }

    fn choose_move(&mut self, limits: &Limits) -> Move {
        match self {
            Tested::E5(a) => a.choose_move(limits),
            Tested::E6(a) => a.choose_move(limits),
        }
    }

    fn tracker(&self) -> &Tracker {
        match self {
            Tested::E5(a) => a.tracker(),
            Tested::E6(a) => a.tracker(),
        }
    }

    /// The agent's own P_kc estimate of `m` at its last decision.
    fn chosen_kc(&self, m: Move) -> f64 {
        let (moves, kc) = match self {
            Tested::E5(a) => match a.last_decision() {
                Some(d) => (d.moves.clone(), d.kc.clone()),
                None => return 0.0,
            },
            Tested::E6(a) => match a.last_decision() {
                Some(d) => (d.moves.clone(), d.kc.clone()),
                None => return 0.0,
            },
        };
        moves
            .binary_search(&m)
            .ok()
            .and_then(|i| kc.get(i).copied())
            .unwrap_or(0.0)
    }
}

#[derive(Default, Clone)]
struct Acc {
    games: usize,
    wins: f64,
    decisions: usize,
    contained: usize,
    exact: usize,
    sampled: usize,
    approx: usize,
    len_sum: f64,
    lp_sum: f64,
    lp_n: usize,
    rank0: usize,
    kc_events: usize,
    kc_belief_lost: usize,
    kc_avoidable: usize,
    kc_avoidable_unseen: usize,
    kc_unavoidable: usize,
    chosen_kc_sum: f64,
    /// Σ over all decisions of the agent's P_kc of the chosen move.
    pred_kc_sum: f64,
    /// Σ over all decisions of the exact P_kc over P (belief weights) of
    /// the chosen move and of the safest move; decisions whose chosen move
    /// is more than 0.05 riskier than the safest one.
    exact_kc_sum: f64,
    min_kc_sum: f64,
    excess_decisions: usize,
    /// The same with every state of P weighted equally.
    flat_kc_sum: f64,
    lost_by_kc: usize,
    losses: usize,
    by_status: BTreeMap<&'static str, (usize, usize)>,
    /// Seconds of every belief update (opponent ply, own ply).
    upd_opp: Vec<f64>,
    upd_own: Vec<f64>,
    /// Belief seconds per decision (updates since the previous decision).
    per_decision: Vec<f64>,
    search_secs: f64,
    peak_mem: usize,
    peak_len: usize,
    resamples: u64,
    replay_ok: u64,
    replay_failed: u64,
    constraint: u64,
    rejuvenations: u64,
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.games += o.games;
        self.wins += o.wins;
        self.decisions += o.decisions;
        self.contained += o.contained;
        self.exact += o.exact;
        self.sampled += o.sampled;
        self.approx += o.approx;
        self.len_sum += o.len_sum;
        self.lp_sum += o.lp_sum;
        self.lp_n += o.lp_n;
        self.rank0 += o.rank0;
        self.kc_events += o.kc_events;
        self.kc_belief_lost += o.kc_belief_lost;
        self.kc_avoidable += o.kc_avoidable;
        self.kc_avoidable_unseen += o.kc_avoidable_unseen;
        self.kc_unavoidable += o.kc_unavoidable;
        self.chosen_kc_sum += o.chosen_kc_sum;
        self.pred_kc_sum += o.pred_kc_sum;
        self.exact_kc_sum += o.exact_kc_sum;
        self.min_kc_sum += o.min_kc_sum;
        self.excess_decisions += o.excess_decisions;
        self.flat_kc_sum += o.flat_kc_sum;
        self.lost_by_kc += o.lost_by_kc;
        self.losses += o.losses;
        for (k, v) in &o.by_status {
            let e = self.by_status.entry(k).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
        self.upd_opp.extend_from_slice(&o.upd_opp);
        self.upd_own.extend_from_slice(&o.upd_own);
        self.per_decision.extend_from_slice(&o.per_decision);
        self.search_secs += o.search_secs;
        self.peak_mem = self.peak_mem.max(o.peak_mem);
        self.peak_len = self.peak_len.max(o.peak_len);
        self.resamples += o.resamples;
        self.replay_ok += o.replay_ok;
        self.replay_failed += o.replay_failed;
        self.constraint += o.constraint;
        self.rejuvenations += o.rejuvenations;
    }
}

fn play(spec: &str, opp: &str, g: usize, seed: u64, max_plies: u32) -> Acc {
    let s = mix_seed(seed, g as u64);
    let me = if g.is_multiple_of(2) {
        Color::White
    } else {
        Color::Black
    };
    let mut agent = Tested::new(spec);
    let mut other: Box<dyn Agent> = make_agent(opp).expect("opponent spec");
    agent.new_game(me, mix_seed(s, 1));
    other.new_game(!me, mix_seed(s, 2));
    let mut game = Game::new().with_max_plies(max_plies);
    let mut acc = Acc {
        games: 1,
        ..Acc::default()
    };
    let mut pending = 0.0f64;
    let observe = |agent: &mut Tested, game: &Game, acc: &mut Acc, pending: &mut f64| {
        let before = agent.tracker().belief().stats().updates;
        agent.observe(&game.observation(me));
        let st = agent.tracker().belief().stats();
        if st.updates > before {
            let dt = st.last_update_seconds;
            *pending += dt;
            if game.side_to_move() == me && game.ply() > 0 {
                acc.upd_opp.push(dt);
            } else {
                acc.upd_own.push(dt);
            }
        }
        acc.peak_mem = acc.peak_mem.max(st.memory_bytes);
    };
    observe(&mut agent, &game, &mut acc, &mut pending);
    other.observe(&game.observation(!me));
    let limits = Limits::NONE;
    let mut last_was_kc = false;
    while !game.is_over() {
        let c = game.side_to_move();
        let m: Move = if c == me {
            acc.per_decision.push(pending);
            pending = 0.0;
            let truth = game.position().clone();
            let t = std::time::Instant::now();
            let m = agent.choose_move(&limits);
            acc.search_secs += t.elapsed().as_secs_f64();
            let b = agent.tracker().belief();
            let st = fow_agents::common::status_str(b.status());
            acc.decisions += 1;
            acc.len_sum += b.len() as f64;
            match b.status() {
                fow_belief::BeliefStatus::Exact => acc.exact += 1,
                fow_belief::BeliefStatus::Sampled => acc.sampled += 1,
                fow_belief::BeliefStatus::Approximate => acc.approx += 1,
            }
            let lp = beval::log_prob(b, &truth);
            let contained = lp.is_some();
            if let Some(l) = lp {
                acc.contained += 1;
                acc.lp_sum += l;
                acc.lp_n += 1;
                if beval::rank(b, &truth) == Some(0) {
                    acc.rank0 += 1;
                }
            }
            let e = acc.by_status.entry(st).or_default();
            e.0 += 1;
            let after = truth.after(m);
            let kc_true = fow_agents::common::king_capturable(&after, me);
            last_was_kc = kc_true;
            let chosen_kc = agent.chosen_kc(m);
            acc.pred_kc_sum += chosen_kc;
            if !b.is_empty() {
                // Exact risk over P of every legal move (referee-side).
                let mut moves = truth.legal_moves().to_vec();
                moves.sort_unstable();
                let all = sample_worlds(b, b.len(), 0);
                let kt = KingTest::new(&b.states()[0], &moves, me);
                let pk = kt.probs(b.states(), &all);
                let i = moves.binary_search(&m).expect("legal move");
                let mn = pk.iter().copied().fold(f64::INFINITY, f64::min);
                acc.exact_kc_sum += pk[i];
                acc.min_kc_sum += mn;
                acc.excess_decisions += (pk[i] > mn + 0.05) as usize;
                let flat: Vec<(usize, f64)> =
                    (0..b.len()).map(|k| (k, 1.0 / b.len() as f64)).collect();
                acc.flat_kc_sum += kt.probs(b.states(), &flat)[i];
            }
            if kc_true {
                e.1 += 1;
                acc.kc_events += 1;
                acc.chosen_kc_sum += chosen_kc;
                if !contained {
                    acc.kc_belief_lost += 1;
                } else {
                    let mut moves = truth.legal_moves().to_vec();
                    moves.sort_unstable();
                    let safe_somewhere = moves.iter().any(|&x| {
                        b.states()
                            .iter()
                            .all(|p| !fow_agents::common::king_capturable(&p.after(x), me))
                    });
                    if safe_somewhere {
                        acc.kc_avoidable += 1;
                        if chosen_kc == 0.0 {
                            acc.kc_avoidable_unseen += 1;
                        }
                    } else {
                        acc.kc_unavoidable += 1;
                    }
                }
            }
            m
        } else {
            other.choose_move(&limits)
        };
        game.push(m).unwrap();
        observe(&mut agent, &game, &mut acc, &mut pending);
        other.observe(&game.observation(!me));
        if c != me && game.is_over() && last_was_kc {
            acc.lost_by_kc += 1;
        }
    }
    let st = agent.tracker().belief().stats();
    acc.peak_len = st.peak_len;
    acc.resamples = st.resamples;
    acc.replay_ok = st.replay_recoveries;
    acc.replay_failed = st.failed_replays;
    acc.constraint = st.constraint_recoveries;
    acc.rejuvenations = st.rejuvenations;
    let sc = game.outcome().unwrap().score_for(me) as f64;
    acc.wins += sc;
    if sc < 0.25 {
        acc.losses += 1;
    }
    acc
}

fn pctl(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn ms_line(name: &str, v: &[f64]) -> String {
    let mut v = v.to_vec();
    let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
    format!(
        "{name:<22} n={:>6}  mean {:>8.2} ms  p50 {:>8.2}  p95 {:>8.2}  max {:>9.1}",
        v.len(),
        mean * 1e3,
        pctl(&mut v, 0.5) * 1e3,
        pctl(&mut v, 0.95) * 1e3,
        pctl(&mut v, 1.0) * 1e3
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut spec = "search".to_string();
    let mut opp = "bayes".to_string();
    let mut games = 40usize;
    let mut seed = 7u64;
    let mut threads = 3usize;
    let mut belief_threads = 1usize;
    let mut max_plies = 400u32;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--search" => spec = v,
            "--opponent" => opp = v,
            "--games" => games = v.parse().unwrap(),
            "--seed" => seed = v.parse().unwrap(),
            "--threads" => threads = v.parse().unwrap(),
            "--belief-threads" => belief_threads = v.parse().unwrap(),
            "--max-plies" => max_plies = v.parse().unwrap(),
            a => panic!("unknown argument {a}"),
        }
        i += 2;
    }
    let t0 = std::time::Instant::now();
    // `threads` plain worker threads, each with a private rayon pool of
    // `belief_threads` for the belief updates of its games (a rayon pool
    // per game called from another pool's worker would let that worker
    // start further games while waiting, oversubscribing the machine).
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Acc>>> = (0..games).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.clamp(1, games.max(1)) {
            sc.spawn(|| {
                let inner = rayon::ThreadPoolBuilder::new()
                    .num_threads(belief_threads.max(1))
                    .build()
                    .unwrap();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= games {
                        break;
                    }
                    let acc = inner.install(|| play(&spec, &opp, g, seed, max_plies));
                    *slots[g].lock().unwrap() = Some(acc);
                }
            });
        }
    });
    let accs: Vec<Acc> = slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every game played"))
        .collect();
    let mut a = Acc::default();
    for x in &accs {
        a.add(x);
    }
    let pc = |x: usize, n: usize| 100.0 * x as f64 / n.max(1) as f64;
    println!(
        "diagnose: {spec} vs {opp}, {games} games (colours alternate), seed {seed}, \
         {threads} game threads x {belief_threads} belief threads, {:.0} s",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "score {:.1}%  losses {}  ... of which right after our king-capturable move {}",
        100.0 * a.wins / a.games as f64,
        a.losses,
        a.lost_by_kc
    );
    println!(
        "decisions {}: belief exact {:.1}% / sampled {:.1}% / approx {:.1}%; mean |P| {:.0}; peak |P| {}",
        a.decisions,
        pc(a.exact, a.decisions),
        pc(a.sampled, a.decisions),
        pc(a.approx, a.decisions),
        a.len_sum / a.decisions.max(1) as f64,
        a.peak_len
    );
    println!(
        "true state in P {:.1}% of decisions; mean ln w(true) {:.2}; true state is the MAP state {:.1}%",
        pc(a.contained, a.decisions),
        a.lp_sum / a.lp_n.max(1) as f64,
        pc(a.rank0, a.decisions)
    );
    println!(
        "king left capturable (true position): {} = {:.2}% of decisions",
        a.kc_events,
        pc(a.kc_events, a.decisions)
    );
    println!(
        "  belief lost (truth not in P)            {:>4}",
        a.kc_belief_lost
    );
    println!(
        "  avoidable (a move safe in all of P)     {:>4}  (agent's P_kc of chosen move was 0: {})",
        a.kc_avoidable, a.kc_avoidable_unseen
    );
    println!(
        "  unavoidable given P                     {:>4}",
        a.kc_unavoidable
    );
    println!(
        "  mean P_kc estimate of the chosen move   {:.3}",
        a.chosen_kc_sum / a.kc_events.max(1) as f64
    );
    println!(
        "  calibration: Σ P_kc(chosen) over all decisions {:.1} (agent's estimate) / {:.1} \
         (exact over P) / {:.1} (states of P weighted equally) vs {} events",
        a.pred_kc_sum, a.exact_kc_sum, a.flat_kc_sum, a.kc_events
    );
    println!(
        "  risk taken: Σ min_m P_kc(m) over P {:.1}, so {:.1} expected events above the \
         safest move; chosen move > safest + 0.05 in {} decisions ({:.2}%)",
        a.min_kc_sum,
        a.exact_kc_sum - a.min_kc_sum,
        a.excess_decisions,
        pc(a.excess_decisions, a.decisions)
    );
    for (k, (n, kc)) in &a.by_status {
        println!(
            "  status {k:<8}: {n:>5} decisions, king left capturable {:.2}%",
            pc(*kc, *n)
        );
    }
    println!("{}", ms_line("belief update (opp)", &a.upd_opp));
    println!("{}", ms_line("belief update (own)", &a.upd_own));
    println!("{}", ms_line("belief per decision", &a.per_decision));
    println!(
        "search {:.2} ms/decision; belief memory peak {:.1} MB; per game: resamples {:.1}, \
         replays ok/failed {:.2}/{:.2}, rejuvenations {:.2}, constraint recoveries {:.2}",
        a.search_secs * 1e3 / a.decisions.max(1) as f64,
        a.peak_mem as f64 / 1e6,
        a.resamples as f64 / a.games.max(1) as f64,
        a.replay_ok as f64 / a.games.max(1) as f64,
        a.replay_failed as f64 / a.games.max(1) as f64,
        a.rejuvenations as f64 / a.games.max(1) as f64,
        a.constraint as f64 / a.games.max(1) as f64,
    );
}
