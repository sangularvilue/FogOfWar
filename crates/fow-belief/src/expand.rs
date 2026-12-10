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
//!
//! ## Exact fast path (no child is built to decide consistency)
//!
//! Our observation after an opponent move is a function of our pieces and
//! of the board's occupancy on a small **sensitivity set** `S` of squares
//! (computed once per parent from the parent position):
//!
//! * every square on a ray of one of our sliders (up to and including the
//!   first blocker) — the ray, hence our visible set, changes only if the
//!   occupancy of one of these squares changes;
//! * the push squares (one and two ahead) and the capture squares of our
//!   pawns — pushes are visible iff empty, captures iff enemy-occupied;
//! * for each castling right we hold: the squares between king and rook and
//!   the king / rook home squares;
//!
//! knight and king targets are visible whatever stands on them, so they are
//! not sensitive. A double push additionally "touches" its e.p. square
//! (an e.p. capture for us appears iff one of our pawns attacks it, i.e.
//! iff that square is in `S`).
//!
//! For an opponent move that captures none of our pieces and touches no
//! square of `S`, the child's visible set, our pieces, our castling rights,
//! `castle_legal` and `ep_square` (= none) are exactly the parent's
//! `visible(me)`, pieces, rights, `can_castle` and none. So such a move is
//! consistent **iff** those parent-level facts match the observation
//! (`static_ok`, once per parent) **and** the move-level conditions of 2.
//! hold — which are then exact, not just necessary, because the visible set
//! is known to be `obs.visible`. Every other move takes the slow path (2. as
//! a prefilter, then the authoritative test). Consistent fast-path children
//! are not built at all: their 128-bit state key is derived incrementally
//! from the parent's (see [`child_enemy_key`]). Tests check that the fast
//! path produces exactly the naive filter's entries.

use fow_core::attacks::{pawn_attacks_set, sliders};
use fow_core::bitboard::{bb, squares_of, RANK_2, RANK_7};
use fow_core::castling::{geometry, CastleSide, RIGHTS_MASK};
use fow_core::{file_of, Bitboard, Color, Move, Observation, PieceKind, Position, Square};

use crate::key::{enemy_key, Entry, KeyKind};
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
    /// Moves decided exactly by the fast path (no child built), accepted.
    pub fast_accepted: u64,
    /// Moves decided exactly by the fast path, rejected.
    pub fast_rejected: u64,
}

impl ExpandCounts {
    pub fn add(&mut self, o: &ExpandCounts) {
        self.parents += o.parents;
        self.parents_pruned += o.parents_pruned;
        self.moves += o.moves;
        self.built += o.built;
        self.consistent += o.consistent;
        self.fast_accepted += o.fast_accepted;
        self.fast_rejected += o.fast_rejected;
    }
}

/// Output buffer of an expansion chunk: one compact [`Entry`] per
/// consistent child (in parent order, then move-generation order).
#[derive(Default)]
pub struct Batch {
    pub entries: Vec<Entry>,
    pub counts: ExpandCounts,
    /// Mixture priors: `mass[k]` = Σ over parents of weight × Σ over the
    /// consistent moves of π_k (empty for a single-model prior).
    pub mass: Vec<f64>,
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
    /// Current mixture weights when `prior` has several components (empty
    /// otherwise; see [`MovePrior::num_components`]).
    pub mix: &'a [f64],
    /// Key stored in the entries ([`KeyKind::Exact`] requires every parent
    /// to have at most 16 enemy pieces).
    pub key_kind: KeyKind,
    /// Skip all prefilters (testing only).
    pub naive: bool,
    /// Use the exact fast path (default; `false` = prefilter + full check
    /// for every move, for testing and benchmarks). Never changes results.
    pub fast: bool,
}

/// How one opponent move relates to the observation.
enum Verdict {
    /// Certainly inconsistent.
    Reject,
    /// Certainly consistent (fast path; no child built).
    Accept,
    /// Certainly inconsistent by the fast path's visible-set argument
    /// (counted separately from the plain prefilter's rejections).
    FastReject,
    /// Must be checked by building the child.
    Check,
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
            mix: &[],
            key_kind: KeyKind::Exact,
            naive: false,
            fast: true,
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
        let mut kept: Vec<(usize, (u64, u64))> = Vec::with_capacity(32);
        let mut probs: Vec<f64> = Vec::with_capacity(64);
        for (i, (p, &w)) in parents.iter().zip(weights).enumerate() {
            let gi = u32::try_from(base + i).expect("too many parents");
            self.expand_parent(p, gi, w, out, &mut kept, &mut probs);
        }
    }

    /// Squares of `parent` whose occupancy may influence our observation
    /// after an opponent move (see the module docs).
    #[inline]
    fn sensitivity(&self, parent: &Position) -> Bitboard {
        let me = self.me;
        let occ = parent.occupied();
        let t = sliders();
        let q = parent.pieces(me, PieceKind::Queen);
        let mut s = 0;
        for sq in squares_of(parent.pieces(me, PieceKind::Bishop) | q) {
            s |= t.bishop(sq, occ);
        }
        for sq in squares_of(parent.pieces(me, PieceKind::Rook) | q) {
            s |= t.rook(sq, occ);
        }
        let pawns = parent.pieces(me, PieceKind::Pawn);
        s |= pawn_attacks_set(me, pawns);
        s |= match me {
            Color::White => (pawns << 8) | ((pawns & RANK_2) << 16),
            Color::Black => (pawns >> 8) | ((pawns & RANK_7) >> 16),
        };
        let r = parent.castling_rights();
        for side in CastleSide::ALL {
            if r.has(me, side) {
                let g = geometry(me, side);
                s |= g.between | bb(g.king_from) | bb(g.rook_from);
            }
        }
        s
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
        if self.naive {
            for (i, &m) in moves.iter().enumerate() {
                let child = parent.after(m);
                out.counts.built += 1;
                if child.observation(me).same_info(self.obs) {
                    kept.push((i, self.key_kind.key(&child, opp)));
                }
            }
        } else {
            // Fast-path data of this parent.
            let (sens, static_ok) = if self.fast {
                let sens = self.sensitivity(parent);
                let static_ok = lost == 0
                    && self.obs.side_to_move == me
                    && self.obs.ep_square.is_none()
                    && parent.castling_rights().of(me) == self.obs.own_castling
                    && [
                        parent.can_castle(me, CastleSide::Kingside),
                        parent.can_castle(me, CastleSide::Queenside),
                    ] == self.obs.castle_legal
                    && parent.visible(me) == self.vis;
                (sens, static_ok)
            } else {
                (!0, false)
            };
            let pkey = match self.key_kind {
                KeyKind::Exact if self.fast => enemy_key(parent, opp),
                _ => None,
            };
            for (i, &m) in moves.iter().enumerate() {
                match self.classify(parent, m, po, lost, disc, sens, static_ok) {
                    Verdict::Reject => {}
                    Verdict::FastReject => out.counts.fast_rejected += 1,
                    Verdict::Accept => {
                        out.counts.fast_accepted += 1;
                        let key = match pkey {
                            Some(pk) => child_enemy_key(pk, parent, m, opp),
                            None => self.key_kind.key(&parent.after(m), opp),
                        };
                        kept.push((i, key));
                    }
                    Verdict::Check => {
                        let child = parent.after(m);
                        out.counts.built += 1;
                        if child.observation(me).same_info(self.obs) {
                            kept.push((i, self.key_kind.key(&child, opp)));
                        }
                    }
                }
            }
        }
        if kept.is_empty() {
            return;
        }
        out.counts.consistent += kept.len() as u64;
        let k = self.mix.len();
        if k > 1 {
            self.prior.component_probs(parent, &moves, probs);
            let n = moves.len();
            if out.mass.len() < k {
                out.mass.resize(k, 0.0);
            }
            for (c, m) in out.mass.iter_mut().enumerate().take(k) {
                let row = &probs[c * n..(c + 1) * n];
                *m += w * kept.iter().map(|&(i, _)| row[i]).sum::<f64>();
            }
            for (i, h) in kept.drain(..) {
                let p: f64 = (0..k).map(|c| self.mix[c] * probs[c * n + i]).sum();
                out.entries.push(Entry::child(h, gi, i, moves[i], w * p));
            }
        } else if self.prior.is_uniform() {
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

    /// Classifies `parent.after(m)`: the conditions of the module docs (2.)
    /// — necessary in general, exact on the fast path (no capture of ours,
    /// no sensitive square touched, `static_ok`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn classify(
        &self,
        parent: &Position,
        m: Move,
        po: Bitboard,
        lost: Bitboard,
        disc: Bitboard,
        sens: Bitboard,
        static_ok: bool,
    ) -> Verdict {
        let Some(piece) = parent.piece_at(m.from) else {
            return Verdict::Reject;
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
            return Verdict::Reject;
        }
        let placed = m.promo.unwrap_or(moved).index() as u8;
        let mut touched = from_b | to_b;
        let vis = self.vis;
        if vis & from_b != 0 && self.shown(m.from) != NONE {
            return Verdict::Reject;
        }
        if vis & to_b != 0 && self.shown(m.to) != placed {
            return Verdict::Reject;
        }
        // Squares whose change can alter our view (beyond the moved pieces).
        let mut extra = 0;
        if moved == PieceKind::King && m.from.abs_diff(m.to) == 2 {
            let side = if m.to > m.from {
                CastleSide::Kingside
            } else {
                CastleSide::Queenside
            };
            let g = geometry(self.opp, side);
            touched |= bb(g.rook_from) | bb(g.rook_to);
            if vis & bb(g.rook_from) != 0 && self.shown(g.rook_from) != NONE {
                return Verdict::Reject;
            }
            if vis & bb(g.rook_to) != 0 && self.shown(g.rook_to) != PieceKind::Rook.index() as u8 {
                return Verdict::Reject;
            }
        } else if moved == PieceKind::Pawn && m.from.abs_diff(m.to) == 16 {
            extra = bb((m.from + m.to) / 2);
        }
        if disc & !touched != 0 {
            return Verdict::Reject;
        }
        if cap == 0 && (touched | extra) & sens == 0 {
            // Exact: the visible set is the parent's.
            if static_ok {
                Verdict::Accept
            } else {
                Verdict::FastReject
            }
        } else {
            Verdict::Check
        }
    }
}

/// Bits of the piece-kind sequence in an [`enemy_key`].
const KINDS_MASK: u64 = (1 << 48) - 1;

/// Removes the 3-bit field number `idx` from a packed kind sequence.
#[inline(always)]
fn remove_field(kinds: u64, idx: u32) -> u64 {
    let lo = (1u64 << (3 * idx)) - 1;
    (kinds & lo) | ((kinds >> 3) & !lo)
}

/// Inserts kind `k` as field number `idx` of a packed kind sequence.
#[inline(always)]
fn insert_field(kinds: u64, idx: u32, k: u64) -> u64 {
    let lo = (1u64 << (3 * idx)) - 1;
    (kinds & lo) | (k << (3 * idx)) | ((kinds & !lo) << 3)
}

/// Moves one enemy piece in a packed `(occupancy, kinds)` pair.
#[inline(always)]
fn move_field(occ: u64, kinds: u64, from: Square, to: Square, k: PieceKind) -> (u64, u64) {
    let i = (occ & (bb(from) - 1)).count_ones();
    let kinds = remove_field(kinds, i);
    let occ = occ ^ bb(from);
    let j = (occ & (bb(to) - 1)).count_ones();
    (occ | bb(to), insert_field(kinds, j, k.index() as u64))
}

/// [`enemy_key`] of `parent.after(m)` from the parent's key `pk`, for a move
/// `m` of `enemy` (the side to move of `parent`) — without building the
/// child. Valid for every legal move: the mover never loses pieces, and our
/// pieces are not part of the key.
#[inline]
pub fn child_enemy_key(pk: (u64, u64), parent: &Position, m: Move, enemy: Color) -> (u64, u64) {
    let moved = match parent.piece_at(m.from) {
        Some(p) => p.kind,
        None => return pk,
    };
    let (mut occ, b) = pk;
    let mut kinds = b & KINDS_MASK;
    let placed = m.promo.unwrap_or(moved);
    (occ, kinds) = move_field(occ, kinds, m.from, m.to, placed);
    if moved == PieceKind::King && m.from.abs_diff(m.to) == 2 {
        let side = if m.to > m.from {
            CastleSide::Kingside
        } else {
            CastleSide::Queenside
        };
        let g = geometry(enemy, side);
        (occ, kinds) = move_field(occ, kinds, g.rook_from, g.rook_to, PieceKind::Rook);
    }
    let mask = RIGHTS_MASK[m.from as usize] & RIGHTS_MASK[m.to as usize];
    let rights = (b >> 48) & 3 & ((mask >> (2 * enemy.index())) & 3) as u64;
    let ep = if moved == PieceKind::Pawn && m.from.abs_diff(m.to) == 16 {
        (m.from + m.to) as u64 / 2 + 1
    } else {
        0
    };
    (occ, kinds | (rights | ep << 2) << 48)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::rng::Rng;

    #[test]
    fn incremental_key_matches_child_key() {
        let mut rng = Rng::new(17);
        let fens = [
            fow_core::START_FEN,
            "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            "r3k2r/1P4P1/8/3pP3/8/8/1p4p1/R3K2R b KQkq - 0 1",
        ];
        let mut checked = 0;
        for fen in fens {
            for g in 0..40 {
                let mut p = Position::from_fen(fen).unwrap();
                for _ in 0..(g % 30) {
                    let ms = p.legal_moves();
                    if ms.is_empty() || p.king_square(p.side_to_move()).is_none() {
                        break;
                    }
                    p.make_move(ms[rng.below(ms.len())]);
                }
                let mover = p.side_to_move();
                let Some(pk) = enemy_key(&p, mover) else {
                    continue;
                };
                for &m in p.legal_moves().iter() {
                    let c = p.after(m);
                    assert_eq!(
                        child_enemy_key(pk, &p, m, mover),
                        enemy_key(&c, mover).unwrap(),
                        "{} {m}",
                        p.to_fen()
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 2500, "{checked}");
    }
}
