//! Opponent-ply expansion: every state × every opponent legal move, keeping
//! the children consistent with the received observation.
//!
//! The authoritative test is `child.observation(me).same_info(obs)`. In
//! front of it sit cheap *necessary* conditions that never reject a
//! consistent child (verified against the naive filter in tests):
//!
//! 1. per parent — the observer's pieces of the parent, minus at most one
//!    captured piece, must equal `obs.own`; the parent's enemy pieces on
//!    `obs.visible` may differ from `obs.enemy_visible` only on squares one
//!    move can touch (≤ 4 for castling);
//! 2. per move — the move must capture exactly the observer's piece that
//!    disappeared (or none), every visible square it touches must show what
//!    the move puts there, and all remaining discrepancies must lie on
//!    touched squares.

use fow_core::bitboard::bb;
use fow_core::castling::{geometry, CastleSide};
use fow_core::{file_of, Bitboard, Color, Move, Observation, PieceKind, Position};

use crate::key::{Entry, KeyKind};
use crate::prior::MovePrior;

/// No enemy piece visible on this square (in [`ExpandCtx::ev_board`]).
const NONE: u8 = 6;

/// Work counters of one expansion (summed over parents).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpandCounts {
    /// Parent states processed.
    pub parents: u64,
    /// Parents rejected before move generation.
    pub parents_pruned: u64,
    /// Opponent legal moves examined (moves of non-pruned parents).
    pub moves: u64,
    /// Children actually built and checked with `same_info`.
    pub built: u64,
    /// Consistent children produced (before transposition merging).
    pub consistent: u64,
}

impl ExpandCounts {
    pub fn add(&mut self, o: &ExpandCounts) {
        self.parents += o.parents;
        self.parents_pruned += o.parents_pruned;
        self.moves += o.moves;
        self.built += o.built;
        self.consistent += o.consistent;
    }
}

/// Output buffer of an expansion chunk: one compact [`Entry`] per
/// consistent child (in parent order, then move-generation order).
#[derive(Default)]
pub struct Batch {
    pub entries: Vec<Entry>,
    pub counts: ExpandCounts,
}

/// Everything needed to expand parents against one observation.
pub struct ExpandCtx<'a> {
    pub me: Color,
    pub opp: Color,
    pub obs: &'a Observation,
    vis: Bitboard,
    ev: [Bitboard; 6],
    ev_board: [u8; 64],
    own_occ: Bitboard,
    pub prior: &'a dyn MovePrior,
    /// Key stored in the entries ([`KeyKind::Exact`] requires every parent
    /// to have at most 16 enemy pieces).
    pub key_kind: KeyKind,
    /// Skip all prefilters (testing only).
    pub naive: bool,
}

impl<'a> ExpandCtx<'a> {
    pub fn new(obs: &'a Observation, prior: &'a dyn MovePrior) -> Self {
        let mut ev_board = [NONE; 64];
        for k in 0..6 {
            let mut b = obs.enemy_visible[k];
            while b != 0 {
                ev_board[b.trailing_zeros() as usize] = k as u8;
                b &= b - 1;
            }
        }
        ExpandCtx {
            me: obs.observer,
            opp: !obs.observer,
            obs,
            vis: obs.visible,
            ev: obs.enemy_visible,
            ev_board,
            own_occ: obs.own_occupancy(),
            prior,
            key_kind: KeyKind::Exact,
            naive: false,
        }
    }

    /// The enemy piece the observation shows on visible square `sq`.
    #[inline(always)]
    fn shown(&self, sq: u8) -> u8 {
        self.ev_board[sq as usize]
    }

    /// Expands a slice of parents into `out`; `base` is the index of
    /// `parents[0]` in the full parent array (entries refer to parents by
    /// global index).
    pub fn expand_slice(
        &self,
        parents: &[Position],
        weights: &[f64],
        base: usize,
        out: &mut Batch,
    ) {
        let mut kept: Vec<(usize, (u64, u64))> = Vec::with_capacity(16);
        let mut probs: Vec<f64> = Vec::with_capacity(64);
        for (i, (p, &w)) in parents.iter().zip(weights).enumerate() {
            let gi = u32::try_from(base + i).expect("too many parents");
            self.expand_parent(p, gi, w, out, &mut kept, &mut probs);
        }
    }

    #[inline]
    fn expand_parent(
        &self,
        parent: &Position,
        gi: u32,
        w: f64,
        out: &mut Batch,
        kept: &mut Vec<(usize, (u64, u64))>,
        probs: &mut Vec<f64>,
    ) {
        let (me, opp) = (self.me, self.opp);
        out.counts.parents += 1;
        if parent.side_to_move() != opp {
            out.counts.parents_pruned += 1;
            return;
        }
        let po = parent.occupancy(me);
        let lost = po & !self.own_occ;
        let mut disc: Bitboard = 0;
        if !self.naive {
            // (1) our pieces: at most one may disappear, none may appear.
            if self.own_occ & !po != 0 || lost.count_ones() > 1 {
                out.counts.parents_pruned += 1;
                return;
            }
            for k in PieceKind::ALL {
                if parent.pieces(me, k) & !lost != self.obs.own[k.index()] {
                    out.counts.parents_pruned += 1;
                    return;
                }
            }
            // (1') enemy discrepancies on visible squares.
            for k in PieceKind::ALL {
                disc |= (parent.pieces(opp, k) & self.vis) ^ self.ev[k.index()];
            }
            if disc.count_ones() > 4 {
                out.counts.parents_pruned += 1;
                return;
            }
        }

        let moves = parent.legal_moves();
        out.counts.moves += moves.len() as u64;
        kept.clear();
        for (i, &m) in moves.iter().enumerate() {
            if !self.naive && !self.move_may_fit(parent, m, po, lost, disc) {
                continue;
            }
            let child = parent.after(m);
            out.counts.built += 1;
            if child.observation(me).same_info(self.obs) {
                kept.push((i, self.key_kind.key(&child, opp)));
            }
        }
        if kept.is_empty() {
            return;
        }
        out.counts.consistent += kept.len() as u64;
        if self.prior.is_uniform() {
            let p = w / moves.len() as f64;
            for (i, h) in kept.drain(..) {
                out.entries.push(Entry::child(h, gi, i, moves[i], p));
            }
        } else {
            self.prior.move_probs(parent, &moves, probs);
            for (i, h) in kept.drain(..) {
                out.entries
                    .push(Entry::child(h, gi, i, moves[i], w * probs[i]));
            }
        }
    }

    /// Necessary conditions for `parent.after(m)` to be consistent.
    #[inline(always)]
    fn move_may_fit(
        &self,
        parent: &Position,
        m: Move,
        po: Bitboard,
        lost: Bitboard,
        disc: Bitboard,
    ) -> bool {
        let Some(piece) = parent.piece_at(m.from) else {
            return false;
        };
        let moved = piece.kind;
        let (from_b, to_b) = (bb(m.from), bb(m.to));
        // Which of our pieces does the move capture?
        let cap: Bitboard = if po & to_b != 0 {
            to_b
        } else if moved == PieceKind::Pawn
            && file_of(m.from) != file_of(m.to)
            && parent.piece_at(m.to).is_none()
        {
            // en passant: the victim stands behind the destination
            match self.opp {
                Color::White => to_b >> 8,
                Color::Black => to_b << 8,
            }
        } else {
            0
        };
        if cap != lost {
            return false;
        }
        let placed = m.promo.unwrap_or(moved).index() as u8;
        let mut touched = from_b | to_b;
        let vis = self.vis;
        if vis & from_b != 0 && self.shown(m.from) != NONE {
            return false;
        }
        if vis & to_b != 0 && self.shown(m.to) != placed {
            return false;
        }
        if moved == PieceKind::King && m.from.abs_diff(m.to) == 2 {
            let side = if m.to > m.from {
                CastleSide::Kingside
            } else {
                CastleSide::Queenside
            };
            let g = geometry(self.opp, side);
            touched |= bb(g.rook_from) | bb(g.rook_to);
            if vis & bb(g.rook_from) != 0 && self.shown(g.rook_from) != NONE {
                return false;
            }
            if vis & bb(g.rook_to) != 0 && self.shown(g.rook_to) != PieceKind::Rook.index() as u8 {
                return false;
            }
        }
        disc & !touched == 0
    }
}
