//! Fast "is our king capturable right after our move?" over many states.
//!
//! [`crate::common::king_capture_probs`] builds `pos.after(m)` for every
//! (state, move) pair. This module does the same test without building
//! positions, so it can run over the whole belief P (tens of thousands of
//! states) instead of a sample:
//!
//! * Our pieces are identical in every state of P, and so is the effect of
//!   our move on them; the only enemy piece a legal move can remove stands
//!   on a visible square (every legal destination is visible, and so is an
//!   en-passant victim), so it is the same piece in every state. Hence for
//!   each move `m` we precompute, once, from any state: our occupancy and
//!   king square after `m` and the square of the enemy piece it captures.
//! * Per state, the test is then a handful of bit operations and at most
//!   two slider lookups: is our king square attacked by the enemy pieces
//!   that remain, given the occupancy after `m`?
//!
//! The result is exactly `king_capturable(&pos.after(m), us)` (tested).

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks, sliders};
use fow_core::{Bitboard, Color, Move, PieceKind, Position, Square};

use crate::common::{total_weight, World};

/// Per-move template of the king test (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MoveTemplate {
    /// Our occupancy after the move.
    own_after: Bitboard,
    /// Our king square after the move (`None`: no king, never capturable).
    king: Option<Square>,
    /// Square of the enemy piece the move captures (empty if none).
    captured: Bitboard,
}

/// Precomputed king tests for one decision's moves.
#[derive(Clone, Debug)]
pub struct KingTest {
    us: Color,
    templates: Vec<MoveTemplate>,
}

impl KingTest {
    /// Templates for `moves` (legal in `reference`, any state of P).
    pub fn new(reference: &Position, moves: &[Move], us: Color) -> KingTest {
        let them = !us;
        let enemy_before = reference.occupancy(them);
        let templates = moves
            .iter()
            .map(|&m| {
                let after = reference.after(m);
                MoveTemplate {
                    own_after: after.occupancy(us),
                    king: after.king_square(us),
                    captured: enemy_before & !after.occupancy(them),
                }
            })
            .collect();
        KingTest { us, templates }
    }

    /// Number of moves.
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Whether there are no moves.
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }

    /// For every move: can the opponent capture our king right after it in
    /// `pos`? Writes one flag per move into `out`.
    pub fn capturable(&self, pos: &Position, out: &mut [bool]) {
        let them = !self.us;
        let t = sliders();
        let pawns = pos.pieces(them, PieceKind::Pawn);
        let knights = pos.pieces(them, PieceKind::Knight);
        let kings = pos.pieces(them, PieceKind::King);
        let diag = pos.pieces(them, PieceKind::Bishop) | pos.pieces(them, PieceKind::Queen);
        let ortho = pos.pieces(them, PieceKind::Rook) | pos.pieces(them, PieceKind::Queen);
        let enemy = pos.occupancy(them);
        for (tm, o) in self.templates.iter().zip(out.iter_mut()) {
            let Some(k) = tm.king else {
                *o = false;
                continue;
            };
            let keep = !tm.captured;
            let occ = tm.own_after | (enemy & keep);
            let d = diag & keep;
            let r = ortho & keep;
            *o = pawn_attacks(self.us, k) & pawns & keep != 0
                || knight_attacks(k) & knights & keep != 0
                || king_attacks(k) & kings & keep != 0
                || (d != 0 && t.bishop(k, occ) & d != 0)
                || (r != 0 && t.rook(k, occ) & r != 0);
        }
    }

    /// P_kc(m) over `worlds` (weights normalised by their sum).
    pub fn probs(&self, states: &[Position], worlds: &[World]) -> Vec<f64> {
        let mut kc = vec![0.0; self.len()];
        let mut flags = vec![false; self.len()];
        for &(i, w) in worlds {
            self.capturable(&states[i], &mut flags);
            for (k, &f) in kc.iter_mut().zip(&flags) {
                if f {
                    *k += w;
                }
            }
        }
        let tw = total_weight(worlds).max(1e-300);
        for x in kc.iter_mut() {
            *x /= tw;
        }
        kc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{king_capturable, king_capture_probs, sample_worlds};
    use fow_belief::{Belief, BeliefConfig};
    use fow_core::rng::Rng;
    use fow_core::Game;

    /// Random games; at every one of White's decisions the fast test must
    /// equal the make-move test in every state of the belief.
    #[test]
    fn matches_make_move_test() {
        let mut checked = 0usize;
        let mut positive = 0usize;
        for seed in 0..6u64 {
            let mut rng = Rng::new(seed);
            let mut g = Game::new();
            let us = Color::White;
            let mut b = Belief::new(us, BeliefConfig::default());
            b.update(&g.observation(us));
            while !g.is_over() && g.ply() < 80 {
                if g.side_to_move() == us && !b.is_empty() {
                    let mut moves = g.legal_moves().to_vec();
                    moves.sort_unstable();
                    let kt = KingTest::new(&b.states()[0], &moves, us);
                    let mut flags = vec![false; moves.len()];
                    for s in b.states().iter().take(400) {
                        kt.capturable(s, &mut flags);
                        for (j, &m) in moves.iter().enumerate() {
                            assert_eq!(flags[j], king_capturable(&s.after(m), us), "{m}");
                            positive += flags[j] as usize;
                            checked += 1;
                        }
                    }
                    let worlds = sample_worlds(&b, 64, seed);
                    let fast = kt.probs(b.states(), &worlds);
                    let slow = king_capture_probs(b.states(), &worlds, &moves, us);
                    for (a, c) in fast.iter().zip(&slow) {
                        assert!((a - c).abs() < 1e-12);
                    }
                }
                let moves = g.legal_moves();
                let m = moves[rng.below(moves.len())];
                g.push(m).unwrap();
                b.update(&g.observation(us));
            }
        }
        assert!(checked > 10_000, "{checked}");
        assert!(positive > 100, "{positive}");
    }
}
