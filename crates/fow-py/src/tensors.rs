//! Flat tensor encodings that the Python side exposes as NumPy arrays.
//!
//! All boards use the orientation of [`fow_core::encode`]: index
//! `plane * 64 + sq'` with `sq' = sq` for White and `sq ^ 56` (vertical
//! flip) for Black, so reshaping to `(planes, 8, 8)` gives
//! `[plane][rank from the observer's side][file a..h]`.

use fow_core::bitboard::squares_of;
use fow_core::encode::orient;
use fow_core::{Bitboard, Color, PieceKind, Position};

/// Planes of [`true_board_planes`].
pub const TRUE_BOARD_PLANES: usize = 12;
/// Planes of [`hidden_enemy_planes`].
pub const HIDDEN_ENEMY_PLANES: usize = 6;

#[inline]
fn set_bits(out: &mut [f32], plane: usize, b: Bitboard, c: Color) {
    for sq in squares_of(b) {
        out[plane * 64 + orient(sq, c) as usize] = 1.0;
    }
}

/// REFEREE / TRAINING-LABEL ONLY. One-hot planes of the *true* board from
/// `c`'s perspective: 0–5 `c`'s P,N,B,R,Q,K, 6–11 the opponent's.
/// `out.len()` must be `12 * 64`.
pub fn true_board_planes(pos: &Position, c: Color, out: &mut [f32]) {
    assert_eq!(out.len(), TRUE_BOARD_PLANES * 64);
    out.fill(0.0);
    for k in PieceKind::ALL {
        set_bits(out, k.index(), pos.pieces(c, k), c);
        set_bits(out, 6 + k.index(), pos.pieces(!c, k), c);
    }
}

/// REFEREE / TRAINING-LABEL ONLY. Opponent pieces of `c` standing on
/// squares outside `visible` (normally `visible(pos, c)`), planes P..K.
/// `out.len()` must be `6 * 64`.
pub fn hidden_enemy_planes(pos: &Position, visible: Bitboard, c: Color, out: &mut [f32]) {
    assert_eq!(out.len(), HIDDEN_ENEMY_PLANES * 64);
    out.fill(0.0);
    for k in PieceKind::ALL {
        set_bits(out, k.index(), pos.pieces(!c, k) & !visible, c);
    }
}

/// A bitboard as 64 booleans in `c`'s orientation.
pub fn bool_grid(b: Bitboard, c: Color) -> [bool; 64] {
    let mut out = [false; 64];
    for sq in squares_of(b) {
        out[orient(sq, c) as usize] = true;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::encode::observation_planes_vec;
    use fow_core::rng::Rng;
    use fow_core::Game;

    /// The observation planes are exactly the true board restricted to what
    /// the observer may know: own pieces fully, enemy pieces only where
    /// visible; and hidden + visible enemy = all enemy pieces.
    #[test]
    fn labels_consistent_with_observation_planes() {
        let mut rng = Rng::new(3);
        for _ in 0..40 {
            let mut g = Game::new().with_max_plies(150);
            while !g.is_over() {
                for c in Color::ALL {
                    let obs = g.observation(c);
                    let planes = observation_planes_vec(&obs);
                    let mut truth = vec![0.0; 12 * 64];
                    true_board_planes(g.position(), c, &mut truth);
                    let mut hidden = vec![0.0; 6 * 64];
                    hidden_enemy_planes(g.position(), obs.visible, c, &mut hidden);
                    let vis = bool_grid(obs.visible, c);
                    for i in 0..6 * 64 {
                        assert_eq!(planes[i], truth[i], "own plane {}", i / 64);
                        let enemy = truth[6 * 64 + i];
                        assert_eq!(planes[6 * 64 + i] + hidden[i], enemy);
                        if hidden[i] == 1.0 {
                            assert!(!vis[i % 64]);
                        }
                    }
                }
                let moves = g.legal_moves();
                g.push(moves[rng.below(moves.len())]).unwrap();
            }
        }
    }

    #[test]
    fn black_king_on_observer_back_rank() {
        let g = Game::new();
        let mut truth = vec![0.0; 12 * 64];
        true_board_planes(g.position(), Color::Black, &mut truth);
        // Black king e8 -> row 0 (observer's back rank), file e (4).
        assert_eq!(truth[5 * 64 + 4], 1.0);
        // White king e1 -> row 7 from Black's side.
        assert_eq!(truth[11 * 64 + 7 * 8 + 4], 1.0);
        assert_eq!(truth.iter().sum::<f32>(), 32.0);
    }
}
