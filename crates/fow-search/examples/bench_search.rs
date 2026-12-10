//! Search benchmarks.
//!
//! `cargo run --release -p fow-search --example bench_search [-- --depth D --reps R]`
//!
//! * `search()` to a fixed depth (default 8) from the start position and a
//!   few middlegame positions: nodes, time, nodes/second.
//! * `score_root_moves()` at depths 1–4 on the same positions plus random
//!   FoW playout positions: mean wall time per call (searcher cleared
//!   before every call, as a PIMC caller would) and nodes per call.

use std::hint::black_box;
use std::time::Instant;

use fow_core::rng::Rng;
use fow_core::{Color, Position};
use fow_search::{SearchConfig, SearchLimits, Searcher};

const POSITIONS: [(&str, &str); 6] = [
    (
        "startpos",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ),
    (
        "qgd",
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8",
    ),
    (
        "slav",
        "r2q1rk1/pp1nbppp/2p1pn2/3p1b2/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 10",
    ),
    (
        "ruy",
        "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/5N1P/PPB2PP1/RNBQR1K1 w - - 0 13",
    ),
    (
        "open",
        "2r2rk1/pp1bqppp/2n1pn2/3p4/3P4/2PBPN2/P1Q2PPP/R4RK1 w - - 0 14",
    ),
];

fn arg(name: &str, default: u64) -> u64 {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Positions from random FoW playouts (both kings present, side to move
/// cannot capture the enemy king immediately).
fn random_positions(n: usize, seed: u64) -> Vec<Position> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    while out.len() < n {
        let mut p = Position::startpos();
        let plies = 10 + rng.below(40);
        let mut ok = true;
        for _ in 0..plies {
            let moves = p.legal_moves();
            if moves.is_empty() {
                ok = false;
                break;
            }
            p.make_move(moves[rng.below(moves.len())]);
            if p.king_square(Color::White).is_none() || p.king_square(Color::Black).is_none() {
                ok = false;
                break;
            }
        }
        if ok {
            let us = p.side_to_move();
            let them_k = p.king_square(!us).unwrap();
            if !p.attacks_square(us, them_k) {
                out.push(p);
            }
        }
    }
    out
}

fn main() {
    let depth = arg("--depth", 8) as u32;
    let reps = arg("--reps", 20) as usize;
    let mut s = Searcher::new(SearchConfig::default());

    println!("== search(): fixed depth {depth}, fresh table per position ==");
    let mut total_nodes = 0u64;
    let mut total_time = 0f64;
    for (name, fen) in POSITIONS {
        let pos = Position::from_fen(fen).unwrap();
        s.clear();
        let t = Instant::now();
        let r = s.search(&pos, &SearchLimits::fixed_depth(depth));
        let secs = t.elapsed().as_secs_f64();
        total_nodes += r.nodes;
        total_time += secs;
        let pv: Vec<String> = r.pv.iter().take(8).map(|m| m.to_uci()).collect();
        println!(
            "  {name:<9} d{:<2} sel{:<3} {:>6} cp {:>10} nodes {:>8.1} ms {:>6.2} Mnps  pv {}",
            r.depth,
            r.seldepth,
            r.score,
            r.nodes,
            secs * 1e3,
            r.nodes as f64 / secs / 1e6,
            pv.join(" ")
        );
    }
    println!(
        "  total: {total_nodes} nodes in {:.1} ms = {:.2} Mnps",
        total_time * 1e3,
        total_nodes as f64 / total_time / 1e6
    );

    println!(
        "\n== score_root_moves(): mean per call over {reps} reps, cleared before each call =="
    );
    let mut named: Vec<(String, Position)> = POSITIONS
        .iter()
        .map(|(n, f)| (n.to_string(), Position::from_fen(f).unwrap()))
        .collect();
    let randoms = random_positions(200, 12345);
    println!(
        "  {:<9} {:>5} {:>22} {:>22} {:>22} {:>22}",
        "position", "moves", "depth 1", "depth 2", "depth 3", "depth 4"
    );
    for (name, pos) in named.drain(..) {
        let mut line = format!("  {name:<9} {:>5}", pos.legal_moves().len());
        for d in 1..=4u32 {
            let mut nodes = 0;
            let t = Instant::now();
            for _ in 0..reps {
                s.clear();
                black_box(s.score_root_moves(black_box(&pos), d));
                nodes += s.nodes();
            }
            let per = t.elapsed().as_secs_f64() / reps as f64;
            line += &format!(" {:>9.3} ms {:>8} n", per * 1e3, nodes / reps as u64);
        }
        println!("{line}");
    }
    // Random FoW playout positions: aggregate (mean and worst case).
    let mut line = format!("  {:<9} {:>5}", "random200", "-");
    let mut worst_line = format!("  {:<9} {:>5}", "  (worst)", "-");
    for d in 1..=4u32 {
        let mut nodes = 0;
        let mut worst = 0f64;
        let t = Instant::now();
        for p in &randoms {
            let t1 = Instant::now();
            s.clear();
            black_box(s.score_root_moves(black_box(p), d));
            nodes += s.nodes();
            worst = worst.max(t1.elapsed().as_secs_f64());
        }
        let per = t.elapsed().as_secs_f64() / randoms.len() as f64;
        line += &format!(
            " {:>9.3} ms {:>8} n",
            per * 1e3,
            nodes / randoms.len() as u64
        );
        worst_line += &format!(" {:>9.3} ms {:>10}", worst * 1e3, "");
    }
    println!("{line}");
    println!("{worst_line}");
    // nps of score_root_moves itself
    let t = Instant::now();
    let mut nodes = 0;
    for p in &randoms {
        s.clear();
        black_box(s.score_root_moves(p, 3));
        nodes += s.nodes();
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "  score_root_moves depth 3 on random positions: {:.2} Mnps",
        nodes as f64 / secs / 1e6
    );
}
