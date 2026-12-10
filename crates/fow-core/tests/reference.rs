//! Cross-checks the bitboard implementation against the naive mailbox
//! reference in `common` on many random-playout positions.

mod common;

use common::*;
use fow_core::bitboard::squares_of;
use fow_core::{Color, Move, Position};

#[test]
fn movegen_and_visibility_match_naive_reference() {
    let positions = sample_positions(30_000, 1);
    let mut ep_seen = 0;
    let mut castle_seen = 0;
    let mut promo_seen = 0;
    for p in &positions {
        let stm = p.side_to_move();
        for c in Color::ALL {
            let fast = move_set(&p.moves_for(c));
            let (naive, victim) = naive_moves(p, c);
            assert_eq!(fast, naive, "moves for {c:?} differ in {}", p.to_fen());
            assert_eq!(
                p.visible(c),
                naive_visible(p, c),
                "visible({c:?}) differs in {}",
                p.to_fen()
            );
            if c == stm {
                assert_eq!(move_set(&p.legal_moves()), naive);
                ep_seen += victim.is_some() as u32;
            } else {
                assert!(victim.is_none());
            }
            castle_seen += naive
                .iter()
                .filter(|m| {
                    p.piece_at(m.from).unwrap().kind == fow_core::PieceKind::King
                        && m.from.abs_diff(m.to) == 2
                })
                .count();
            promo_seen += naive.iter().filter(|m| m.promo.is_some()).count();
        }
    }
    assert!(ep_seen > 100, "too few e.p. positions sampled: {ep_seen}");
    assert!(
        castle_seen > 1000,
        "too few castling moves sampled: {castle_seen}"
    );
    assert!(
        promo_seen > 1000,
        "too few promotions sampled: {promo_seen}"
    );
}

#[test]
fn is_legal_agrees_with_generation() {
    let positions = sample_positions(3_000, 2);
    for p in &positions {
        let legal = move_set(&p.legal_moves());
        for &m in &legal {
            assert!(p.is_legal(m));
        }
        // Every (from, to) pair, with and without promotion piece.
        for from in 0..64u8 {
            for to in 0..64u8 {
                if from == to {
                    continue;
                }
                let m = Move::new(from, to);
                assert_eq!(p.is_legal(m), legal.contains(&m), "{m} in {}", p.to_fen());
                let q = Move::with_promo(from, to, fow_core::PieceKind::Queen);
                assert_eq!(p.is_legal(q), legal.contains(&q), "{q} in {}", p.to_fen());
            }
        }
    }
}

#[test]
fn attacks_square_matches_capture_moves() {
    let positions = sample_positions(5_000, 3);
    for p in &positions {
        for by in Color::ALL {
            let moves = p.moves_for(by);
            // On squares holding an enemy piece, "attacked" == "some move captures there".
            for s in squares_of(p.occupancy(!by)) {
                let captured = moves.iter().any(|m| m.to == s);
                assert_eq!(
                    p.attacks_square(by, s),
                    captured,
                    "{by:?} {s} {}",
                    p.to_fen()
                );
                assert_eq!(p.attackers_of(by, s) != 0, captured);
            }
        }
    }
}

#[test]
fn make_move_bookkeeping() {
    let positions = sample_positions(5_000, 4);
    for p in &positions {
        for &m in p.legal_moves().iter() {
            let mut c = p.clone();
            let info = c.make_move(m);
            // Board consistency: bitboards vs mailbox.
            let mut occ = 0u64;
            for s in 0..64u8 {
                if let Some(pc) = c.piece_at(s) {
                    assert!(c.pieces(pc.color, pc.kind) & (1 << s) != 0);
                    occ |= 1 << s;
                }
            }
            assert_eq!(occ, c.occupancy(Color::White) | c.occupancy(Color::Black));
            assert_eq!(c.occupancy(Color::White) & c.occupancy(Color::Black), 0);
            assert_eq!(info.is_capture(), p.is_capture(m));
            assert_eq!(info.captured_king(), p.captures_king(m));
            assert_eq!(c.side_to_move(), !p.side_to_move());
            // FEN round trip of every child.
            let f = c.to_fen();
            assert_eq!(Position::from_fen(&f).unwrap().to_fen(), f);
            assert_eq!(Position::from_fen(&f).unwrap().zobrist(), c.zobrist());
        }
    }
}
