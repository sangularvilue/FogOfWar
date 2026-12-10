//! FoW perft for an arbitrary position.
//!
//! `cargo run --release -p fow-core --example perft -- [--divide] "<FEN>" <depth>`
//!
//! Prints perft for depths 1..=depth (or, with `--divide`, the per-root-move
//! counts at `depth`).

use std::time::Instant;

use fow_core::{Position, START_FEN};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let divide = if let Some(i) = args.iter().position(|a| a == "--divide") {
        args.remove(i);
        true
    } else {
        false
    };
    let fen = args.first().map(String::as_str).unwrap_or(START_FEN);
    let depth: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let pos = Position::from_fen(fen).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    if divide {
        let mut total = 0;
        for (m, n) in pos.perft_divide(depth) {
            println!("{m} {n}");
            total += n;
        }
        println!("total {total}");
        return;
    }
    for d in 1..=depth {
        let t = Instant::now();
        let n = pos.perft(d);
        println!("perft({d}) = {n}  ({:.3} s)", t.elapsed().as_secs_f64());
    }
}
