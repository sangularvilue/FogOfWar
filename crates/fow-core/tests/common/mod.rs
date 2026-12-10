//! Shared test helpers: an independent, deliberately naive mailbox move
//! generator / visibility implementation (written directly from the rules,
//! no bitboards), and a random-position sampler.
#![allow(dead_code)]

use std::collections::BTreeSet;

use fow_core::rng::Rng;
use fow_core::{
    make_square, parse_square, Bitboard, Color, Move, Piece, PieceKind, Position, Square,
};

pub const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

/// Start positions used by the random samplers.
pub const SAMPLE_FENS: &[&str] = &[
    fow_core::START_FEN,
    KIWIPETE,
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
    "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
    "4k3/1P6/8/2pP4/8/8/6p1/4K3 w - c6 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
];

fn on_board(f: i32, r: i32) -> Option<Square> {
    ((0..8).contains(&f) && (0..8).contains(&r)).then(|| make_square(f as u8, r as u8))
}

/// Naive FoW move generation for `c` "as if `c` were to move" (e.p. only if
/// `c` is the side to move). Returns the moves and the e.p. victim square
/// if an e.p. capture exists.
pub fn naive_moves(p: &Position, c: Color) -> (BTreeSet<Move>, Option<Square>) {
    let mut out = BTreeSet::new();
    let mut ep_victim = None;
    let at = |f: i32, r: i32| on_board(f, r).and_then(|s| p.piece_at(s));
    for sq in 0..64u8 {
        let Some(pc) = p.piece_at(sq) else { continue };
        if pc.color != c {
            continue;
        }
        let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
        let mut add = |to: Square, promo_ok: bool| {
            let to_rank = to / 8;
            if promo_ok && (to_rank == 0 || to_rank == 7) {
                for k in [
                    PieceKind::Queen,
                    PieceKind::Rook,
                    PieceKind::Bishop,
                    PieceKind::Knight,
                ] {
                    out.insert(Move::with_promo(sq, to, k));
                }
            } else {
                out.insert(Move::new(sq, to));
            }
        };
        match pc.kind {
            PieceKind::Pawn => {
                let dir = if c == Color::White { 1 } else { -1 };
                let start = if c == Color::White { 1 } else { 6 };
                if let Some(t) = on_board(f, r + dir) {
                    if p.piece_at(t).is_none() {
                        add(t, true);
                        if r == start {
                            if let Some(t2) = on_board(f, r + 2 * dir) {
                                if p.piece_at(t2).is_none() {
                                    add(t2, true);
                                }
                            }
                        }
                    }
                }
                for df in [-1, 1] {
                    if let Some(t) = on_board(f + df, r + dir) {
                        match p.piece_at(t) {
                            Some(q) if q.color != c => add(t, true),
                            // E.p.: the pawn that just double-pushed sits beside us.
                            None if c == p.side_to_move()
                                && p.ep_square() == Some(t)
                                && at(f + df, r) == Some(Piece::new(!c, PieceKind::Pawn)) =>
                            {
                                add(t, false);
                                ep_victim = on_board(f + df, r);
                            }
                            _ => {}
                        }
                    }
                }
            }
            PieceKind::Knight | PieceKind::King => {
                let deltas: &[(i32, i32)] = if pc.kind == PieceKind::Knight {
                    &[
                        (1, 2),
                        (2, 1),
                        (2, -1),
                        (1, -2),
                        (-1, -2),
                        (-2, -1),
                        (-2, 1),
                        (-1, 2),
                    ]
                } else {
                    &[
                        (0, 1),
                        (1, 1),
                        (1, 0),
                        (1, -1),
                        (0, -1),
                        (-1, -1),
                        (-1, 0),
                        (-1, 1),
                    ]
                };
                for &(df, dr) in deltas {
                    if let Some(t) = on_board(f + df, r + dr) {
                        if p.piece_at(t).is_none_or(|q| q.color != c) {
                            add(t, false);
                        }
                    }
                }
            }
            PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen => {
                let mut dirs = Vec::new();
                if pc.kind != PieceKind::Rook {
                    dirs.extend([(1, 1), (1, -1), (-1, -1), (-1, 1)]);
                }
                if pc.kind != PieceKind::Bishop {
                    dirs.extend([(0, 1), (1, 0), (0, -1), (-1, 0)]);
                }
                for (df, dr) in dirs {
                    let (mut tf, mut tr) = (f + df, r + dr);
                    while let Some(t) = on_board(tf, tr) {
                        match p.piece_at(t) {
                            None => add(t, false),
                            Some(q) => {
                                if q.color != c {
                                    add(t, false);
                                }
                                break;
                            }
                        }
                        tf += df;
                        tr += dr;
                    }
                }
            }
        }
    }
    // Castling: right held + empty squares strictly between king and rook.
    let rank = if c == Color::White { "1" } else { "8" };
    let sqn = |file: &str| parse_square(&format!("{file}{rank}")).unwrap();
    let rights = p.castling_rights();
    let king_home = p.piece_at(sqn("e")) == Some(Piece::new(c, PieceKind::King));
    if king_home && rights.kingside(c) && ["f", "g"].iter().all(|x| p.piece_at(sqn(x)).is_none()) {
        out.insert(Move::new(sqn("e"), sqn("g")));
    }
    if king_home
        && rights.queenside(c)
        && ["b", "c", "d"].iter().all(|x| p.piece_at(sqn(x)).is_none())
    {
        out.insert(Move::new(sqn("e"), sqn("c")));
    }
    (out, ep_victim)
}

/// Naive visibility: own squares, destinations, plus the e.p. victim.
pub fn naive_visible(p: &Position, c: Color) -> Bitboard {
    let (moves, victim) = naive_moves(p, c);
    let mut v = p.occupancy(c);
    for m in moves {
        v |= 1u64 << m.to;
    }
    if let Some(s) = victim {
        v |= 1u64 << s;
    }
    v
}

/// Move set of a `MoveList` as a sorted set (asserting no duplicates).
pub fn move_set(ml: &fow_core::MoveList) -> BTreeSet<Move> {
    let s: BTreeSet<Move> = ml.iter().copied().collect();
    assert_eq!(s.len(), ml.len(), "duplicate moves in list");
    s
}

/// Picks a random move, preferring "special" moves (captures, castling,
/// e.p., promotions, double pushes) half of the time so that they are well
/// represented.
pub fn biased_move(p: &Position, rng: &mut Rng) -> Option<Move> {
    let moves = p.legal_moves();
    if moves.is_empty() {
        return None;
    }
    if rng.chance(0.5) {
        let special: Vec<Move> = moves
            .iter()
            .copied()
            .filter(|&m| {
                let pc = p.piece_at(m.from).unwrap();
                p.is_capture(m)
                    || m.promo.is_some()
                    || (pc.kind == PieceKind::King && m.from.abs_diff(m.to) == 2)
                    || (pc.kind == PieceKind::Pawn && m.from.abs_diff(m.to) == 16)
            })
            .collect();
        if let Some(&m) = rng.choose(&special) {
            return Some(m);
        }
    }
    Some(moves[rng.below(moves.len())])
}

/// `n` positions sampled from random playouts (kings may be missing in a
/// few of them, right after a king capture).
pub fn sample_positions(n: usize, seed: u64) -> Vec<Position> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let fen = SAMPLE_FENS[rng.below(SAMPLE_FENS.len())];
        let mut p = Position::from_fen(fen).unwrap();
        out.push(p.clone());
        for _ in 0..200 {
            if out.len() >= n {
                break;
            }
            let king_gone =
                p.king_square(Color::White).is_none() || p.king_square(Color::Black).is_none();
            if king_gone {
                break;
            }
            let Some(m) = biased_move(&p, &mut rng) else {
                break;
            };
            p.make_move(m);
            out.push(p.clone());
        }
    }
    out
}

/// Plays UCI moves from a FEN (panicking on illegal moves).
pub fn play(fen: &str, moves: &[&str]) -> Position {
    let mut p = Position::from_fen(fen).unwrap();
    for s in moves {
        let m = Move::from_uci(s).unwrap();
        assert!(p.is_legal(m), "illegal {s} in {}", p.to_fen());
        p.make_move(m);
    }
    p
}

pub fn sq(name: &str) -> Square {
    parse_square(name).unwrap()
}

pub fn mv(uci: &str) -> Move {
    Move::from_uci(uci).unwrap()
}

pub fn bbs(names: &[&str]) -> Bitboard {
    names.iter().fold(0, |b, n| b | (1u64 << sq(n)))
}
