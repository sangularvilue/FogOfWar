//! FoW-legal (= pseudo-legal) move generation.
//!
//! A single generator, [`generate`], works from a [`GenInput`]: the mover's
//! own pieces plus *what it knows* about the rest of the board. The
//! [`crate::Position`] feeds it the true board, the
//! [`crate::Observation`] feeds it only what the observer can see. Because
//! sliders, knights and kings never need to look into the fog (their rays
//! stop at the first occupied square, which is always own or visible), pawn
//! pushes only need "visible and empty", and captures only need visible
//! enemies, both inputs yield the same move set when the observer is to
//! move. Sharing the code makes that invariant structural.

use crate::attacks::{king_attacks, knight_attacks, pawn_attacks, sliders};
use crate::bitboard::{squares_of, RANK_3, RANK_6};
use crate::castling::{geometry, CastleSide};
use crate::moves::{Move, MoveList};
use crate::types::{Bitboard, Color, PieceKind, Square};

/// Input of [`generate`].
#[derive(Clone, Debug)]
pub(crate) struct GenInput {
    /// The colour whose moves are generated.
    pub us: Color,
    /// Mover's pieces by kind.
    pub own: [Bitboard; 6],
    /// Union of `own`.
    pub own_occ: Bitboard,
    /// Enemy pieces the mover knows about (all of them for a `Position`,
    /// the visible ones for an `Observation`).
    pub enemy: Bitboard,
    /// Squares known to be empty (targets for pawn pushes).
    pub empty: Bitboard,
    /// Castling legal now, `[kingside, queenside]`.
    pub castle: [bool; 2],
    /// En-passant destination, if the mover can capture en passant.
    pub ep: Option<Square>,
}

#[inline(always)]
fn push_pawn_moves(list: &mut MoveList, from: Square, to: Square, promo_rank: bool) {
    if promo_rank {
        for k in PieceKind::PROMOTIONS {
            list.push(Move::with_promo(from, to, k));
        }
    } else {
        list.push(Move::new(from, to));
    }
}

/// Generates all moves described by `g` into `list` (which is not cleared).
#[inline]
pub(crate) fn generate(g: &GenInput, list: &mut MoveList) {
    let t = sliders();
    let us = g.us;
    let own_occ = g.own_occ;
    let occ = own_occ | g.enemy;
    let targets = !own_occ;

    // Pawns.
    let pawns = g.own[PieceKind::Pawn.index()];
    if pawns != 0 {
        let (single, double, last_rank_shift): (Bitboard, Bitboard, i8) = match us {
            Color::White => {
                let s = (pawns << 8) & g.empty;
                (s, ((s & RANK_3) << 8) & g.empty, 8)
            }
            Color::Black => {
                let s = (pawns >> 8) & g.empty;
                (s, ((s & RANK_6) >> 8) & g.empty, -8)
            }
        };
        let promo_rank = |sq: Square| match us {
            Color::White => sq >= 56,
            Color::Black => sq < 8,
        };
        for to in squares_of(single) {
            let from = (to as i8 - last_rank_shift) as Square;
            push_pawn_moves(list, from, to, promo_rank(to));
        }
        for to in squares_of(double) {
            let from = (to as i8 - 2 * last_rank_shift) as Square;
            list.push(Move::new(from, to));
        }
        for from in squares_of(pawns) {
            let att = pawn_attacks(us, from);
            for to in squares_of(att & g.enemy) {
                push_pawn_moves(list, from, to, promo_rank(to));
            }
            if let Some(ep) = g.ep {
                if att & (1u64 << ep) != 0 {
                    list.push(Move::new(from, ep));
                }
            }
        }
    }

    for from in squares_of(g.own[PieceKind::Knight.index()]) {
        for to in squares_of(knight_attacks(from) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(g.own[PieceKind::Bishop.index()]) {
        for to in squares_of(t.bishop(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(g.own[PieceKind::Rook.index()]) {
        for to in squares_of(t.rook(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(g.own[PieceKind::Queen.index()]) {
        for to in squares_of(t.queen(from, occ) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(g.own[PieceKind::King.index()]) {
        for to in squares_of(king_attacks(from) & targets) {
            list.push(Move::new(from, to));
        }
    }
    for side in CastleSide::ALL {
        if g.castle[side.index()] {
            let geo = geometry(us, side);
            list.push(Move::new(geo.king_from, geo.king_to));
        }
    }
}
