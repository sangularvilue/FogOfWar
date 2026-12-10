//! Micro-benchmarks for fow-core.
//!
//! `cargo run --release -p fow-core --example bench [-- --depth D]`
//!
//! Prints slider-table build time, perft 1..=D (default 5) from the start
//! position with nodes/second, and movegen, make-move, visibility and
//! observation throughput on positions sampled from random playouts — both
//! "hot" (64 positions, cache-resident) and "cold" (20 000 positions, a
//! working set of several MB, closer to a particle filter's access pattern).

use std::hint::black_box;
use std::time::Instant;

use fow_core::rng::Rng;
use fow_core::{Color, Position};

fn sample(n: usize, seed: u64) -> Vec<Position> {
    let mut rng = Rng::new(seed);
    let mut positions = Vec::with_capacity(n);
    while positions.len() < n {
        let mut p = Position::startpos();
        for _ in 0..rng.below(100) + 4 {
            let moves = p.legal_moves();
            if moves.is_empty() || p.king_square(p.side_to_move()).is_none() {
                break;
            }
            let m = moves[rng.below(moves.len())];
            p.make_move(m);
        }
        if p.king_square(Color::White).is_some() && p.king_square(Color::Black).is_some() {
            positions.push(p);
        }
    }
    positions
}

/// Runs `f` over all positions `reps` times; returns calls per second.
fn rate(positions: &[Position], reps: usize, mut f: impl FnMut(&Position) -> u64) -> (f64, u64) {
    let t = Instant::now();
    let mut acc = 0u64;
    for _ in 0..reps {
        for p in positions {
            acc = acc.wrapping_add(f(black_box(p)));
        }
    }
    let s = t.elapsed().as_secs_f64();
    ((reps * positions.len()) as f64 / s, black_box(acc))
}

fn report(label: &str, positions: &[Position], reps: usize) {
    let (mg, total_moves) = rate(positions, reps, |p| p.legal_moves().len() as u64);
    let avg = total_moves as f64 / (reps * positions.len()) as f64;
    let (mm, _) = rate(positions, reps, |p| {
        let mut h = 0u64;
        for &m in p.legal_moves().iter() {
            let mut c = p.clone();
            c.make_move(m);
            h ^= black_box(&c).zobrist();
        }
        h
    });
    let (vis, _) = rate(positions, reps, |p| {
        p.visible(Color::White) ^ p.visible(Color::Black)
    });
    let (obs, _) = rate(positions, reps, |p| p.observation(p.side_to_move()).visible);
    let (both, _) = rate(positions, reps, |p| {
        let w = p.observation(Color::White);
        let b = p.observation(Color::Black);
        w.visible ^ b.visible
    });
    let (olm, _) = rate(positions, reps, |p| {
        p.observation(p.side_to_move()).legal_moves().len() as u64
    });
    println!(
        "[{label}: {} positions, avg {avg:.1} moves]",
        positions.len()
    );
    println!(
        "  movegen                  {:>8.2} M positions/s  ({:.1} ns)",
        mg / 1e6,
        1e9 / mg
    );
    println!(
        "  movegen + make all moves {:>8.2} M positions/s  ({:.1} M moves/s)",
        mm / 1e6,
        mm * avg / 1e6
    );
    println!(
        "  visible() x2             {:>8.2} M positions/s  ({:.1} ns per call)",
        vis / 1e6,
        0.5e9 / vis
    );
    println!(
        "  observation()            {:>8.2} M/s            ({:.1} ns)",
        obs / 1e6,
        1e9 / obs
    );
    println!(
        "  observation() x2         {:>8.2} M positions/s",
        both / 1e6
    );
    println!(
        "  obs.legal_moves()        {:>8.2} M/s            ({:.1} ns, incl. observation)",
        olm / 1e6,
        1e9 / olm
    );
}

fn main() {
    let mut depth = 5u32;
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--depth") {
        depth = args
            .get(i + 1)
            .and_then(|s| s.parse().ok())
            .expect("--depth N");
    }

    let t = Instant::now();
    fow_core::attacks::init();
    println!(
        "slider tables built in {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );

    let start = Position::startpos();
    for d in 1..=depth {
        let t = Instant::now();
        let n = start.perft(d);
        let s = t.elapsed().as_secs_f64();
        println!(
            "perft({d}) = {n:>12}   {:>8.3} s   {:>7.1} Mnodes/s",
            s,
            n as f64 / s.max(1e-9) / 1e6
        );
    }

    report("hot", &sample(64, 1), 20_000);
    report("cold", &sample(20_000, 2), 50);
}
