//! Throughput benchmark of the belief update.
//!
//! `cargo run --release -p fow-belief --example belief_bench [-- --min-states N --seed S]`
//!
//! Plays random games until a belief with at least `N` states (default
//! 200 000) is about to absorb an opponent ply, then times the pieces of
//! that update (expansion with each prior, transposition merging, the full
//! update) with 1 thread and with all threads.

use std::time::Instant;

use fow_belief::expand::{Batch, ExpandCtx};
use fow_belief::key::{group_parts, materialize_entries, Entry, KeyKind, Sources};
use fow_belief::{Belief, BeliefConfig, ExpandCounts, MovePrior, PriorConfig, UniformPrior};
use fow_core::rng::Rng;
use fow_core::{Color, Game, Observation, Position};
use rayon::prelude::*;

fn find_case(min_states: usize, seed: u64) -> (Belief, Observation) {
    for g in 0.. {
        let mut rng = Rng::new(seed + g);
        let mut game = Game::new().with_max_plies(150);
        let mut bs = [Color::White, Color::Black].map(|c| Belief::new(c, BeliefConfig::default()));
        while !game.is_over() {
            let side = game.side_to_move();
            let moves = game.legal_moves();
            let m = moves[rng.below(moves.len())];
            let waiting = (!side).index();
            let before = bs[waiting].clone();
            game.push(m).unwrap();
            let obs = game.observation(!side);
            if before.len() >= min_states && !game.is_over() {
                return (before, obs);
            }
            for b in bs.iter_mut() {
                b.update(&game.observation(b.me()));
            }
        }
    }
    unreachable!()
}

fn expand_par(
    parents: &[Position],
    w: &[f64],
    obs: &Observation,
    prior: &dyn MovePrior,
) -> (Vec<Vec<Entry>>, ExpandCounts) {
    let ctx = ExpandCtx::new(obs, prior);
    let parts: Vec<Batch> = parents
        .par_chunks(256)
        .zip(w.par_chunks(256))
        .enumerate()
        .map(|(i, (p, w))| {
            let mut b = Batch::default();
            ctx.expand_slice(p, w, i * 256, &mut b);
            b
        })
        .collect();
    let mut counts = ExpandCounts::default();
    let mut out = Vec::new();
    for b in parts {
        counts.add(&b.counts);
        out.push(b.entries);
    }
    (out, counts)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str, d: u64| -> u64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(|v| v.parse().unwrap())
            .unwrap_or(d)
    };
    let min_states = get("--min-states", 200_000) as usize;
    let seed = get("--seed", 1);
    let (belief, obs) = find_case(min_states, seed);
    println!(
        "case: {:?} to absorb opponent ply {}, |P| = {}",
        belief.me(),
        obs.ply,
        belief.len()
    );
    let parents = belief.states();
    let pw = belief.weights();
    let soft = PriorConfig::default().build();
    let threads = rayon::current_num_threads();
    for nt in [1, threads] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nt)
            .build()
            .unwrap();
        pool.install(|| {
            for (name, prior) in [("uniform", &UniformPrior as &dyn MovePrior), ("softmax", soft.as_ref())] {
                let t = Instant::now();
                let (parts, c) = expand_par(parents, pw, &obs, prior);
                let dt = t.elapsed().as_secs_f64();
                println!(
                    "[{nt} thr] expand ({name:7}): {:.3}s  {:.2} M parents/s  {:.1} M moves/s  {:.1} M children built/s  ({} moves, {} built, {} consistent)",
                    dt,
                    c.parents as f64 / dt / 1e6,
                    c.moves as f64 / dt / 1e6,
                    c.built as f64 / dt / 1e6,
                    c.moves,
                    c.built,
                    c.consistent
                );
                if name == "softmax" {
                    let n: usize = parts.iter().map(|p| p.len()).sum();
                    let src = Sources { parents, pool: &[] };
                    let t = Instant::now();
                    let g = group_parts(parts, src, KeyKind::Exact);
                    let tg = t.elapsed().as_secs_f64();
                    let (s, _) = materialize_entries(&g, src);
                    println!(
                        "[{nt} thr] merge: group {:.3}s + materialise {:.3}s  ({} children -> {} states)",
                        tg,
                        t.elapsed().as_secs_f64() - tg,
                        n,
                        s.len()
                    );
                }
            }
            let mut naive = ExpandCtx::new(&obs, soft.as_ref());
            naive.naive = true;
            let t = Instant::now();
            let parts: Vec<Batch> = parents
                .par_chunks(256)
                .zip(pw.par_chunks(256))
                .enumerate()
                .map(|(i, (p, w))| {
                    let mut b = Batch::default();
                    naive.expand_slice(p, w, i * 256, &mut b);
                    b
                })
                .collect();
            let dt = t.elapsed().as_secs_f64();
            let built: u64 = parts.iter().map(|b| b.counts.built).sum();
            println!(
                "[{nt} thr] naive expand (no prefilter): {:.3}s  {:.1} M child-checks/s",
                dt,
                built as f64 / dt / 1e6
            );
            let mut b = belief.clone();
            let t = Instant::now();
            b.update(&obs);
            println!(
                "[{nt} thr] full update: {:.3}s  -> |P| = {} ({:?})",
                t.elapsed().as_secs_f64(),
                b.len(),
                b.status()
            );
        });
    }
    println!(
        "memory: {} bytes/state (Position {} + weight 8)",
        std::mem::size_of::<Position>() + 8,
        std::mem::size_of::<Position>()
    );
}
