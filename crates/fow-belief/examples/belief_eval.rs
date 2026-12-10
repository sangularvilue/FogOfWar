//! Belief-tracker evaluation harness (evaluation only: it checks beliefs
//! against the referee's true position after the fact).
//!
//! ```text
//! cargo run --release -p fow-belief --example belief_eval -- \
//!     --games N --seed S [--mover random|greedy] [--max-states M]
//!     [--max-plies P] [--prior softmax|uniform] [--max-parents N]
//!     [--lookback N] [--replays N]
//! ```
//!
//! `--max-parents`, `--lookback`, `--replays` set the corresponding
//! [`BeliefConfig`] fields (`--replays N`: N total, at most 2 per event;
//! default: the `BeliefConfig` defaults).
//!
//! Plays games through the referee with simple movers for both sides (the
//! movers only use their own observation), keeps a `Belief` for both
//! players and reports, per ply bucket, |P| statistics, the fraction of
//! exact beliefs, the true-state survival rate, the mean log-probability of
//! the true state under the belief weights vs under uniform weights
//! (−ln|P|), and update times.

use std::time::Instant;

use fow_belief::{eval, Belief, BeliefConfig, BeliefStatus, ExpandCounts, PriorConfig};
use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, PieceKind};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Mover {
    Random,
    Greedy,
}

const VALUE: [i32; 6] = [1, 3, 3, 5, 9, 1000];

fn pick(obs: &Observation, mover: Mover, rng: &mut Rng) -> Move {
    let moves = obs.legal_moves();
    if mover == Mover::Greedy {
        let mut best: Option<(i32, Move)> = None;
        for &m in moves.iter() {
            if let Some(p) = obs.known_piece_at(m.to) {
                if p.color != obs.observer {
                    let v = VALUE[p.kind.index()];
                    if best.is_none_or(|(bv, _)| v > bv) {
                        best = Some((v, m));
                    }
                }
            } else if obs.ep_square == Some(m.to)
                && obs.own[PieceKind::Pawn.index()] & (1u64 << m.from) != 0
                && best.is_none()
            {
                best = Some((1, m));
            }
        }
        if let Some((_, m)) = best {
            return m;
        }
    }
    moves[rng.below(moves.len())]
}

struct Sample {
    ply: u32,
    len: usize,
    status: BeliefStatus,
    contained: bool,
    log_prob: Option<f64>,
    secs: f64,
    opp_ply: bool,
}

#[derive(Default)]
struct Totals {
    replay_recoveries: u64,
    failed_replays: u64,
    rejuvenations: u64,
    failed_rejuvenations: u64,
    constraint_recoveries: u64,
    peak_mem: usize,
    resamples: u64,
    expand: ExpandCounts,
    expand_secs: f64,
    phase_expand: f64,
    phase_merge: f64,
    update_secs: f64,
    peak_len: usize,
}

fn add_counts(a: &mut ExpandCounts, b: &ExpandCounts) {
    a.add(b);
}

/// Belief options beyond `--max-states` / `--prior`.
#[derive(Default)]
struct Extra {
    max_parents: Option<usize>,
    lookback: usize,
    replays: Option<u32>,
}

fn parse_args() -> (usize, u64, Mover, usize, u32, PriorConfig, Extra) {
    let mut extra = Extra::default();
    let mut games = 20;
    let mut seed = 0u64;
    let mut mover = Mover::Random;
    let mut max_states = 1_000_000;
    let mut max_plies = 150;
    let mut prior = PriorConfig::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--games" => games = v.parse().expect("--games N"),
            "--seed" => seed = v.parse().expect("--seed S"),
            "--mover" => {
                mover = match v.as_str() {
                    "random" => Mover::Random,
                    "greedy" => Mover::Greedy,
                    _ => panic!("--mover random|greedy"),
                }
            }
            "--max-states" => max_states = v.parse().expect("--max-states M"),
            "--max-plies" => max_plies = v.parse().expect("--max-plies P"),
            "--max-parents" => extra.max_parents = Some(v.parse().expect("--max-parents N")),
            "--lookback" => extra.lookback = v.parse().expect("--lookback N"),
            "--replays" => extra.replays = Some(v.parse().expect("--replays N")),
            "--prior" => {
                prior = match v.as_str() {
                    "softmax" => PriorConfig::default(),
                    "uniform" => PriorConfig::uniform(),
                    _ => panic!("--prior softmax|uniform"),
                }
            }
            "-h" | "--help" => {
                println!("belief_eval --games N --seed S [--mover random|greedy] [--max-states M] [--max-plies P] [--prior softmax|uniform] [--max-parents N] [--lookback N] [--replays N]");
                std::process::exit(0);
            }
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    (games, seed, mover, max_states, max_plies, prior, extra)
}

fn pct(sorted: &[usize], q: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

fn main() {
    let (games, seed, mover, max_states, max_plies, prior, extra) = parse_args();
    let mut template = BeliefConfig {
        max_states,
        prior,
        max_parents: extra.max_parents,
        lookback: extra.lookback,
        ..BeliefConfig::default()
    };
    if let Some(r) = extra.replays {
        template.replay_attempts = r.min(2);
        template.max_total_replays = r;
    }
    println!(
        "belief_eval: games={games} seed={seed} mover={mover:?} max_states={max_states} max_parents={:?} lookback={} replays={} max_plies={max_plies} prior={:?} threads={}",
        template.max_parents,
        template.lookback,
        template.max_total_replays,
        prior.kind,
        rayon::current_num_threads()
    );
    let t_all = Instant::now();
    let mut samples: Vec<Sample> = Vec::new();
    let mut totals = Totals::default();
    let mut results = [0usize; 3]; // white wins, black wins, draws
    let mut plies_total = 0u64;
    for g in 0..games {
        let gseed = seed.wrapping_mul(1_000_003).wrapping_add(g as u64);
        let mut rng = Rng::new(gseed ^ 0x9e37);
        let mut game = Game::new().with_max_plies(max_plies);
        let mut beliefs = [Color::White, Color::Black].map(|c| {
            Belief::new(
                c,
                BeliefConfig {
                    seed: gseed.wrapping_mul(2).wrapping_add(c.index() as u64),
                    ..template.clone()
                },
            )
        });
        for b in beliefs.iter_mut() {
            b.update(&game.observation(b.me()));
        }
        while !game.is_over() {
            let side = game.side_to_move();
            let m = pick(&game.observation(side), mover, &mut rng);
            game.push(m).unwrap();
            for b in beliefs.iter_mut() {
                let obs = game.observation(b.me());
                b.update(&obs);
                let st = b.stats();
                totals.peak_mem = totals.peak_mem.max(st.memory_bytes);
                let opp_ply = side != b.me();
                if opp_ply {
                    totals.expand_secs += st.last_update_seconds;
                }
                if game.is_over() {
                    continue; // final observation: not part of the table
                }
                let truth = game.position();
                let lp = eval::log_prob(b, truth);
                samples.push(Sample {
                    ply: obs.ply,
                    len: b.len(),
                    status: b.status(),
                    contained: lp.is_some(),
                    log_prob: lp,
                    secs: st.last_update_seconds,
                    opp_ply,
                });
            }
        }
        plies_total += game.ply() as u64;
        match game.outcome().and_then(|o| o.winner()) {
            Some(Color::White) => results[0] += 1,
            Some(Color::Black) => results[1] += 1,
            None => results[2] += 1,
        }
        for b in &beliefs {
            let st = b.stats();
            totals.replay_recoveries += st.replay_recoveries;
            totals.failed_replays += st.failed_replays;
            totals.rejuvenations += st.rejuvenations;
            totals.failed_rejuvenations += st.failed_rejuvenations;
            totals.constraint_recoveries += st.constraint_recoveries;
            totals.resamples += st.resamples;
            totals.update_secs += st.total_update_seconds;
            totals.peak_len = totals.peak_len.max(st.peak_len);
            add_counts(&mut totals.expand, &st.total_expand);
            totals.phase_expand += st.total_phase_seconds.expand;
            totals.phase_merge += st.total_phase_seconds.merge;
        }
    }

    println!(
        "{} games, {} plies (mean {:.1}); white wins {}, black wins {}, draws {}; wall {:.1}s",
        games,
        plies_total,
        plies_total as f64 / games.max(1) as f64,
        results[0],
        results[1],
        results[2],
        t_all.elapsed().as_secs_f64()
    );
    println!();
    println!(
        "{:<7} {:>6} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6} {:>7} {:>7} {:>9} {:>9} {:>9}",
        "plies",
        "n",
        "mean|P|",
        "med|P|",
        "p95|P|",
        "max|P|",
        "exact",
        "approx",
        "surv",
        "survEx",
        "lp_prior",
        "lp_unif",
        "upd_ms"
    );
    let buckets: [(u32, u32, &str); 5] = [
        (0, 20, "0-20"),
        (21, 40, "21-40"),
        (41, 60, "41-60"),
        (61, u32::MAX, "61+"),
        (0, u32::MAX, "all"),
    ];
    for (lo, hi, name) in buckets {
        let sel: Vec<&Sample> = samples
            .iter()
            .filter(|s| s.ply >= lo && s.ply <= hi)
            .collect();
        if sel.is_empty() {
            continue;
        }
        let n = sel.len();
        let mut lens: Vec<usize> = sel.iter().map(|s| s.len).collect();
        lens.sort_unstable();
        let mean_len = lens.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let exact = sel
            .iter()
            .filter(|s| s.status == BeliefStatus::Exact)
            .count();
        let approx = sel
            .iter()
            .filter(|s| s.status == BeliefStatus::Approximate)
            .count();
        let surv = sel.iter().filter(|s| s.contained).count();
        let exact_surv = sel
            .iter()
            .filter(|s| s.status == BeliefStatus::Exact && s.contained)
            .count();
        let with_lp: Vec<&&Sample> = sel.iter().filter(|s| s.log_prob.is_some()).collect();
        let lp_prior =
            with_lp.iter().map(|s| s.log_prob.unwrap()).sum::<f64>() / with_lp.len().max(1) as f64;
        let lp_unif =
            with_lp.iter().map(|s| -(s.len as f64).ln()).sum::<f64>() / with_lp.len().max(1) as f64;
        let upd_ms = sel.iter().map(|s| s.secs).sum::<f64>() * 1e3 / n as f64;
        println!(
            "{:<7} {:>6} {:>9.0} {:>9} {:>9} {:>9} {:>6.3} {:>6.3} {:>7.3} {:>7.3} {:>9.3} {:>9.3} {:>9.2}",
            name,
            n,
            mean_len,
            pct(&lens, 0.5),
            pct(&lens, 0.95),
            lens[n - 1],
            exact as f64 / n as f64,
            approx as f64 / n as f64,
            surv as f64 / n as f64,
            if exact > 0 { exact_surv as f64 / exact as f64 } else { f64::NAN },
            lp_prior,
            lp_unif,
            upd_ms
        );
    }
    let opp: Vec<&Sample> = samples.iter().filter(|s| s.opp_ply).collect();
    let own: Vec<&Sample> = samples.iter().filter(|s| !s.opp_ply).collect();
    let mean_ms =
        |v: &[&Sample]| v.iter().map(|s| s.secs).sum::<f64>() * 1e3 / v.len().max(1) as f64;
    let tail_ms = |v: &[&Sample]| {
        let mut t: Vec<f64> = v.iter().map(|s| s.secs * 1e3).collect();
        t.sort_by(|a, b| a.total_cmp(b));
        let q = |x: f64| {
            t.get(((t.len().max(1) - 1) as f64 * x).round() as usize)
                .copied()
        };
        (q(0.95).unwrap_or(0.0), t.last().copied().unwrap_or(0.0))
    };
    let (opp95, oppmax) = tail_ms(&opp);
    let (own95, ownmax) = tail_ms(&own);
    println!();
    println!(
        "update time: opponent-ply {:.2} ms (p95 {:.1}, max {:.1}; n={}), own-ply {:.2} ms (p95 {:.1}, max {:.1}; n={})",
        mean_ms(&opp),
        opp95,
        oppmax,
        opp.len(),
        mean_ms(&own),
        own95,
        ownmax,
        own.len()
    );
    let e = &totals.expand;
    println!(
        "expansion work: {} parents ({} pruned before movegen), {} moves examined, {} children built, {} consistent",
        e.parents, e.parents_pruned, e.moves, e.built, e.consistent
    );
    if totals.expand_secs > 0.0 {
        println!(
            "opponent-ply updates: {:.1}s total = {:.1}s child generation/checks + {:.1}s merge/resample/materialise + {:.1}s other",
            totals.expand_secs,
            totals.phase_expand,
            totals.phase_merge,
            totals.expand_secs - totals.phase_expand - totals.phase_merge
        );
        println!(
            "end-to-end throughput: {:.2} M parents/s, {:.2} M moves examined/s, {:.2} M children built/s (child generation only: {:.2} M moves/s)",
            e.parents as f64 / totals.expand_secs / 1e6,
            e.moves as f64 / totals.expand_secs / 1e6,
            e.built as f64 / totals.expand_secs / 1e6,
            e.moves as f64 / totals.phase_expand.max(1e-9) / 1e6
        );
    }
    println!(
        "recoveries: {} replay ok, {} replay failed, {} lookback ok, {} lookback failed, {} constraint sampling; resamples: {}; peak |P| {}; peak memory {:.1} MB; bytes/state {}",
        totals.replay_recoveries,
        totals.failed_replays,
        totals.rejuvenations,
        totals.failed_rejuvenations,
        totals.constraint_recoveries,
        totals.resamples,
        totals.peak_len,
        totals.peak_mem as f64 / 1e6,
        std::mem::size_of::<fow_core::Position>() + 8
    );
    println!("total update time {:.1}s", totals.update_secs);
}
