//! FoW perft. Expected values were cross-checked against an independent
//! python-chess based FoW move generator (pseudo-legal moves, FoW castling,
//! king capture = terminal leaf).

mod common;

use common::*;
use fow_core::{Color, Position};

fn check(fen: &str, expected: &[u64]) {
    let p = Position::from_fen(fen).unwrap();
    for (i, &n) in expected.iter().enumerate() {
        assert_eq!(p.perft(i as u32 + 1), n, "perft({}) of {fen}", i + 1);
    }
}

#[test]
fn startpos() {
    // Depths 1-3 equal standard chess perft; from depth 4 on FoW counts
    // moves that would leave the king in check (standard: 197281, 4865609).
    check(fow_core::START_FEN, &[20, 400, 8902, 197_742, 4_897_256]);
}

#[test]
fn kiwipete() {
    check(KIWIPETE, &[48, 2_049, 98_903, 4_206_152]);
}

#[test]
fn other_positions() {
    check(
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[16, 278, 4_842, 88_871, 1_604_834],
    );
    check(
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[38, 1_845, 71_843, 3_500_355],
    );
    check(
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1_552, 71_104, 2_591_015],
    );
    check(
        "4k3/8/8/8/3p4/8/2P1P3/4K3 w - - 0 1",
        &[8, 52, 444, 3_521, 31_039],
    );
    check(
        "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
        &[26, 1_191, 33_887, 1_671_602],
    );
}

#[test]
fn king_capture_is_a_terminal_leaf() {
    // White can take the king at once: that branch counts 1 at every depth.
    let p = Position::from_fen("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1").unwrap();
    let kxk = mv("e1e8");
    for depth in 1..=4 {
        let divide = p.perft_divide(depth);
        let n = divide.iter().find(|(m, _)| *m == kxk).unwrap().1;
        assert_eq!(n, 1, "depth {depth}");
        assert_eq!(divide.iter().map(|x| x.1).sum::<u64>(), p.perft(depth));
    }
    // A position whose side to move has lost its king is itself a leaf.
    let dead = Position::from_fen("8/8/8/8/8/8/8/4R1K1 b - - 0 1").unwrap();
    assert_eq!(dead.king_square(Color::Black), None);
    assert_eq!(dead.perft(3), 1);
}

/// Perft using only the naive reference generator for move lists.
fn naive_perft(p: &Position, depth: u32) -> u64 {
    if depth == 0 || p.king_square(p.side_to_move()).is_none() {
        return 1;
    }
    let (moves, _) = naive_moves(p, p.side_to_move());
    moves
        .iter()
        .map(|&m| naive_perft(&p.after(m), depth - 1))
        .sum()
}

#[test]
fn perft_matches_naive_generator() {
    for fen in SAMPLE_FENS {
        let p = Position::from_fen(fen).unwrap();
        assert_eq!(p.perft(3), naive_perft(&p, 3), "{fen}");
    }
}
