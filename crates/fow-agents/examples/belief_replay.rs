//! Belief quality and cost on a fixed corpus of recorded games
//! (evaluation only: the referee checks beliefs against the truth after the
//! fact).
//!
//! ```text
//! cargo run --release -p fow-agents --example belief_replay -- \
//!     --corpus FILE [--spec "search:states=100000"] [--threads T] \
//!     [--belief-threads B] [--side both|white|black] [--max-games N]
//! ```
//!
//! The corpus holds one game per line: the UCI moves from the standard
//! start, separated by spaces (`belief_replay --make-corpus` turns an
//! arena `--out` JSON file into one). Every game is replayed through the
//! referee and the chosen players' beliefs are tracked with exactly the
//! belief configuration of the agent `--spec` (`search:...` or
//! `bayes:...`). At every decision point (the owner to move, game not over)
//! it records the belief status, whether the true position is in P and its
//! log-weight; it also times every update. Because the corpus is fixed,
//! belief configurations are compared on identical observation streams
//! (paired).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use fow_agents::bayes::BayesConfig;
use fow_agents::common::belief_seed;
use fow_agents::search::SearchConfig;
use fow_belief::{eval as beval, Belief, BeliefConfig, BeliefStatus};
use fow_core::{Color, Game, Move};
use fow_engine::{mix_seed, EngineConfig};

#[derive(Default, Clone)]
struct Acc {
    beliefs: usize,
    decisions: usize,
    exact: usize,
    sampled: usize,
    approx: usize,
    contained: usize,
    contained_by: [usize; 3],
    by: [usize; 3],
    lp_sum: f64,
    lp_n: usize,
    lp_unif: f64,
    rank0: usize,
    len_sum: f64,
    upd_opp: Vec<f64>,
    upd_own: Vec<f64>,
    per_decision: Vec<f64>,
    peak_mem: usize,
    peak_len: usize,
    resamples: u64,
    replay_ok: u64,
    replay_failed: u64,
    rejuvenations: u64,
    lb_failed: u64,
    constraint: u64,
    built: u64,
    moves: u64,
    fast: u64,
    /// Truth-loss diagnostics: updates after which the truth left P.
    lost: usize,
    lost_resample: usize,
    lost_own: usize,
    /// At opponent-ply losses with a resampling: log10(w(true parent)·|P|)
    /// and log10(π(true move)·#moves).
    lost_rel_parent: Vec<f64>,
    lost_rel_move: Vec<f64>,
    /// Plies from a loss until P emptied (recovery).
    empty_lag: Vec<f64>,
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.beliefs += o.beliefs;
        self.decisions += o.decisions;
        self.exact += o.exact;
        self.sampled += o.sampled;
        self.approx += o.approx;
        self.contained += o.contained;
        for i in 0..3 {
            self.contained_by[i] += o.contained_by[i];
            self.by[i] += o.by[i];
        }
        self.lp_sum += o.lp_sum;
        self.lp_n += o.lp_n;
        self.lp_unif += o.lp_unif;
        self.rank0 += o.rank0;
        self.len_sum += o.len_sum;
        self.upd_opp.extend_from_slice(&o.upd_opp);
        self.upd_own.extend_from_slice(&o.upd_own);
        self.per_decision.extend_from_slice(&o.per_decision);
        self.peak_mem = self.peak_mem.max(o.peak_mem);
        self.peak_len = self.peak_len.max(o.peak_len);
        self.resamples += o.resamples;
        self.replay_ok += o.replay_ok;
        self.replay_failed += o.replay_failed;
        self.rejuvenations += o.rejuvenations;
        self.lb_failed += o.lb_failed;
        self.constraint += o.constraint;
        self.built += o.built;
        self.moves += o.moves;
        self.fast += o.fast;
        self.lost += o.lost;
        self.lost_resample += o.lost_resample;
        self.lost_own += o.lost_own;
        self.lost_rel_parent.extend_from_slice(&o.lost_rel_parent);
        self.lost_rel_move.extend_from_slice(&o.lost_rel_move);
        self.empty_lag.extend_from_slice(&o.empty_lag);
    }
}

fn status_index(s: BeliefStatus) -> usize {
    match s {
        BeliefStatus::Exact => 0,
        BeliefStatus::Sampled => 1,
        BeliefStatus::Approximate => 2,
    }
}

fn replay(moves: &[Move], sides: &[Color], cfg: &BeliefConfig, g: usize) -> Acc {
    let mut acc = Acc::default();
    let mut game = Game::new().with_max_plies(10_000);
    let mut beliefs: Vec<Belief> = sides
        .iter()
        .map(|&c| {
            Belief::new(
                c,
                BeliefConfig {
                    seed: belief_seed(mix_seed(g as u64, c.index() as u64)),
                    ..cfg.clone()
                },
            )
        })
        .collect();
    let mut pending = vec![0.0f64; beliefs.len()];
    for b in beliefs.iter_mut() {
        b.update(&game.observation(b.me()));
    }
    let prior = cfg.prior.build();
    let mut probs = Vec::new();
    let mut had = vec![true; beliefs.len()];
    let mut lost_at: Vec<Option<u32>> = vec![None; beliefs.len()];
    for &m in moves {
        if game.is_over() {
            break;
        }
        let mover = game.side_to_move();
        let pre = game.position().clone();
        let pre_rel: Vec<Option<f64>> = beliefs
            .iter()
            .map(|b| {
                beval::log_prob(b, &pre)
                    .map(|lp| lp / std::f64::consts::LN_10 + (b.len() as f64).log10())
            })
            .collect();
        let legal = pre.legal_moves();
        prior.move_probs(&pre, &legal, &mut probs);
        let mi = legal.iter().position(|&x| x == m).expect("legal");
        let rel_move = (probs[mi] * legal.len() as f64).log10();
        game.push(m).expect("corpus move legal");
        if game.is_over() {
            break; // nothing is decided after the final observation
        }
        for (bi, b) in beliefs.iter_mut().enumerate() {
            let obs = game.observation(b.me());
            let before = b.stats().clone();
            b.update(&obs);
            let st = b.stats();
            let has = beval::contains(b, game.position());
            if had[bi] && !has {
                acc.lost += 1;
                lost_at[bi] = Some(game.ply());
                if st.resamples > before.resamples {
                    acc.lost_resample += 1;
                    if mover != b.me() {
                        if let Some(r) = pre_rel[bi] {
                            acc.lost_rel_parent.push(r);
                            acc.lost_rel_move.push(rel_move);
                        }
                    }
                }
                if mover == b.me() {
                    acc.lost_own += 1;
                }
            }
            if st.constraint_recoveries + st.rejuvenations + st.replay_recoveries
                > before.constraint_recoveries + before.rejuvenations + before.replay_recoveries
            {
                if let Some(l) = lost_at[bi].take() {
                    acc.empty_lag.push((game.ply() - l) as f64);
                }
            }
            if has {
                lost_at[bi] = None;
            }
            had[bi] = has;
            pending[bi] += st.last_update_seconds;
            acc.peak_mem = acc.peak_mem.max(st.memory_bytes);
            if mover == b.me() {
                acc.upd_own.push(st.last_update_seconds);
                continue;
            }
            acc.upd_opp.push(st.last_update_seconds);
            // A decision point of this belief's owner.
            acc.per_decision.push(pending[bi]);
            pending[bi] = 0.0;
            acc.decisions += 1;
            let si = status_index(b.status());
            acc.by[si] += 1;
            match b.status() {
                BeliefStatus::Exact => acc.exact += 1,
                BeliefStatus::Sampled => acc.sampled += 1,
                BeliefStatus::Approximate => acc.approx += 1,
            }
            acc.len_sum += b.len() as f64;
            let truth = game.position();
            if let Some(lp) = beval::log_prob(b, truth) {
                acc.contained += 1;
                acc.contained_by[si] += 1;
                acc.lp_sum += lp;
                acc.lp_unif += -(b.len() as f64).ln();
                acc.lp_n += 1;
                if beval::rank(b, truth) == Some(0) {
                    acc.rank0 += 1;
                }
            }
        }
    }
    for b in &beliefs {
        let st = b.stats();
        acc.beliefs += 1;
        acc.peak_len = acc.peak_len.max(st.peak_len);
        acc.resamples += st.resamples;
        acc.replay_ok += st.replay_recoveries;
        acc.replay_failed += st.failed_replays;
        acc.rejuvenations += st.rejuvenations;
        acc.lb_failed += st.failed_rejuvenations;
        acc.constraint += st.constraint_recoveries;
        acc.built += st.total_expand.built;
        acc.moves += st.total_expand.moves;
        acc.fast += st.total_expand.fast_accepted + st.total_expand.fast_rejected;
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
        "{name:<22} n={:>6}  mean {:>8.2} ms  p50 {:>8.2}  p95 {:>8.2}  p99 {:>8.1}  max {:>8.1}",
        v.len(),
        mean * 1e3,
        pctl(&mut v, 0.5) * 1e3,
        pctl(&mut v, 0.95) * 1e3,
        pctl(&mut v, 0.99) * 1e3,
        pctl(&mut v, 1.0) * 1e3
    )
}

/// Applies `--belief key=value,...` overrides to the agent's belief
/// configuration (`states`, `to`, `parents`, `replays`, `lookback`,
/// `lbparents`, `lbstates`, `lbmax`, `samples`).
fn apply_overrides(cfg: &mut BeliefConfig, spec: &str) {
    for kv in spec.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').expect("key=value");
        let n: usize = v.parse().expect("integer value");
        let opt = (n > 0).then_some(n);
        match k {
            "states" => cfg.max_states = n,
            "to" => cfg.resample_to = opt,
            "parents" => cfg.max_parents = opt,
            "replays" => {
                cfg.replay_attempts = (n as u32).min(2);
                cfg.max_total_replays = n as u32;
            }
            "lookback" => cfg.lookback = n,
            "lbparents" => cfg.lookback_parents = opt,
            "lbstates" => cfg.lookback_states = opt,
            "lbmax" => cfg.max_total_lookbacks = n as u32,
            "samples" => cfg.recovery_samples = n,
            _ => panic!("unknown belief override {k}"),
        }
    }
}

/// Extracts the `"moves": [...]` arrays of an arena `--out` JSON file.
fn make_corpus(json: &str) -> String {
    let mut out = String::new();
    let mut rest = json;
    while let Some(i) = rest.find("\"moves\"") {
        rest = &rest[i + 7..];
        // Only `"moves": [ ... ]` (game records), not `"moves": 123`.
        let t = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ':');
        if !t.starts_with('[') {
            continue;
        }
        let Some(open) = rest.find('[') else { break };
        let Some(close) = rest.find(']') else { break };
        let list: Vec<&str> = rest[open + 1..close]
            .split(',')
            .map(|s| s.trim().trim_matches('"'))
            .filter(|s| !s.is_empty())
            .collect();
        out.push_str(&list.join(" "));
        out.push('\n');
        rest = &rest[close..];
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut corpus = String::new();
    let mut spec = "search".to_string();
    let mut threads = 3usize;
    let mut belief_threads = 1usize;
    let mut side = "both".to_string();
    let mut max_games = usize::MAX;
    let mut overrides = String::new();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--make-corpus" => {
                // --make-corpus IN.json OUT.txt
                let out = args.get(i + 2).expect("--make-corpus IN.json OUT.txt");
                let text = std::fs::read_to_string(&v).expect("read json");
                let c = make_corpus(&text);
                std::fs::write(out, &c).expect("write corpus");
                println!("wrote {} games to {out}", c.lines().count());
                return;
            }
            "--corpus" => corpus = v,
            "--spec" => spec = v,
            "--threads" => threads = v.parse().unwrap(),
            "--belief-threads" => belief_threads = v.parse().unwrap(),
            "--side" => side = v,
            "--max-games" => max_games = v.parse().unwrap(),
            "--belief" => overrides = v,
            a => panic!("unknown argument {a}"),
        }
        i += 2;
    }
    let mut cfg = if spec.starts_with("bayes") {
        BayesConfig::parse(&spec)
            .expect("bayes spec")
            .belief_config()
    } else {
        SearchConfig::parse(&spec)
            .expect("search spec")
            .belief_config()
    };
    apply_overrides(&mut cfg, &overrides);
    let sides: Vec<Color> = match side.as_str() {
        "white" => vec![Color::White],
        "black" => vec![Color::Black],
        _ => vec![Color::White, Color::Black],
    };
    let text = std::fs::read_to_string(&corpus).expect("--corpus FILE");
    let games: Vec<Vec<Move>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(max_games)
        .map(|l| {
            l.split_whitespace()
                .map(|u| Move::from_uci(u).expect("uci"))
                .collect()
        })
        .collect();
    let n = games.len();
    let t0 = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Acc>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.clamp(1, n.max(1)) {
            sc.spawn(|| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(belief_threads.max(1))
                    .build()
                    .unwrap();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= n {
                        break;
                    }
                    let a = pool.install(|| replay(&games[g], &sides, &cfg, g));
                    *slots[g].lock().unwrap() = Some(a);
                }
            });
        }
    });
    let mut a = Acc::default();
    for s in slots {
        a.add(&s.into_inner().unwrap().expect("replayed"));
    }
    let pc = |x: usize, n: usize| 100.0 * x as f64 / n.max(1) as f64;
    println!(
        "belief_replay: {corpus} ({n} games, sides {side}), spec {spec} belief [{overrides}], {threads}x{belief_threads} threads, {:.0} s",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "decisions {}: exact {:.1}% / sampled {:.1}% / approx {:.1}%; mean |P| {:.0}; peak |P| {}",
        a.decisions,
        pc(a.exact, a.decisions),
        pc(a.sampled, a.decisions),
        pc(a.approx, a.decisions),
        a.len_sum / a.decisions.max(1) as f64,
        a.peak_len
    );
    println!(
        "truth in P {:.1}% (exact {:.1}%, sampled {:.1}%, approx {:.1}%); mean ln w(true) {:.3} (uniform {:.3}); MAP {:.1}%",
        pc(a.contained, a.decisions),
        pc(a.contained_by[0], a.by[0]),
        pc(a.contained_by[1], a.by[1]),
        pc(a.contained_by[2], a.by[2]),
        a.lp_sum / a.lp_n.max(1) as f64,
        a.lp_unif / a.lp_n.max(1) as f64,
        pc(a.rank0, a.decisions)
    );
    println!("{}", ms_line("update (opponent ply)", &a.upd_opp));
    println!("{}", ms_line("update (own ply)", &a.upd_own));
    println!("{}", ms_line("belief per decision", &a.per_decision));
    let nb = a.beliefs.max(1) as f64;
    println!(
        "memory peak {:.1} MB; per belief: resamples {:.2}, replays ok/failed {:.2}/{:.2}, \
         rejuvenations ok/failed {:.2}/{:.2}, constraint recoveries {:.2}; moves examined {:.2}M, built {:.2}M, fast-decided {:.2}M",
        a.peak_mem as f64 / 1e6,
        a.resamples as f64 / nb,
        a.replay_ok as f64 / nb,
        a.replay_failed as f64 / nb,
        a.rejuvenations as f64 / nb,
        a.lb_failed as f64 / nb,
        a.constraint as f64 / nb,
        a.moves as f64 / 1e6,
        a.built as f64 / 1e6,
        a.fast as f64 / 1e6,
    );
    let med = |v: &[f64]| {
        let mut v = v.to_vec();
        pctl(&mut v, 0.5)
    };
    let below = |v: &[f64], x: f64| pc(v.iter().filter(|&&y| y < x).count(), v.len());
    println!(
        "truth lost {:.2}/belief: {:.0}% at a resampling, {:.0}% at own ply; at opp-ply resampling losses (n={}): \
         median log10 w(parent)|P| {:.2} (<-1: {:.0}%), median log10 pi(move)n {:.2} (<-0.6: {:.0}%); \
         P emptied after {:.0}% of losses, lag p50 {:.0} p90 {:.0} plies",
        a.lost as f64 / nb,
        pc(a.lost_resample, a.lost),
        pc(a.lost_own, a.lost),
        a.lost_rel_parent.len(),
        med(&a.lost_rel_parent),
        below(&a.lost_rel_parent, -1.0),
        med(&a.lost_rel_move),
        below(&a.lost_rel_move, -0.6),
        pc(a.empty_lag.len(), a.lost),
        med(&a.empty_lag),
        {
            let mut v = a.empty_lag.clone();
            pctl(&mut v, 0.9)
        },
    );
}
