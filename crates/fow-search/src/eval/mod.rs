//! Static evaluation.
//!
//! The searcher is generic over an [`Evaluator`], so the hand-written
//! evaluation can later be replaced (e.g. by a neural network) without
//! touching the search. The default is [`Pesto`]: tapered PeSTO material +
//! piece-square tables plus a tempo bonus, with every weight in
//! [`weights`].
//!
//! Scores are centipawns **from the side to move's point of view**.
//! Kings have no material value: a captured king ends the game and is
//! handled by the search, never by the evaluation.

pub mod weights;

use fow_core::{Color, PieceKind, Position};

pub use weights::{Weights, PESTO};

/// A static evaluation function.
///
/// Implementations must be deterministic (a pure function of the position
/// and of the evaluator's configuration) and return values well inside
/// `(-MATE_BOUND, MATE_BOUND)`; the searcher clamps anything outside that
/// range so it can never be mistaken for a king-capture score.
pub trait Evaluator {
    /// Centipawn score of `pos` from the side to move's point of view.
    fn evaluate(&mut self, pos: &Position) -> i32;
}

/// Packs a (middlegame, endgame) pair into one `i32` so both can be summed
/// with a single addition (the "Stockfish score" trick). Each component must
/// stay within `i16` range, which holds for any sum of piece values.
const fn pack(mg: i32, eg: i32) -> i32 {
    ((eg as u32) << 16).wrapping_add(mg as u32) as i32
}

#[inline(always)]
fn unpack_mg(s: i32) -> i32 {
    s as u16 as i16 as i32
}

#[inline(always)]
fn unpack_eg(s: i32) -> i32 {
    ((s.wrapping_add(0x8000) as u32) >> 16) as u16 as i16 as i32
}

/// Precomputed lookup tables derived from a [`Weights`] value: packed
/// material + PST, by piece index (`color * 6 + kind`) and square
/// (`a1 = 0`), from White's point of view (Black's entries are negated).
#[derive(Clone, Debug)]
pub struct Tables {
    psq: [[i32; 64]; 12],
    phase_inc: [i32; 6],
    max_phase: i32,
    tempo: i32,
}

impl Tables {
    /// Builds the tables (usable in `const` context).
    pub const fn build(w: &Weights) -> Tables {
        let mut psq = [[0i32; 64]; 12];
        let mut k = 0;
        while k < 6 {
            let mut sq = 0;
            while sq < 64 {
                // Printed tables have rank 8 first (index 0 = a8): a White
                // piece on `sq` (a1 = 0) reads entry `sq ^ 56`, a Black piece
                // reads the vertically mirrored entry `sq`.
                let wi = sq ^ 56;
                let bi = sq;
                psq[k][sq] = pack(
                    w.mg_material[k] + w.mg_pst[k][wi],
                    w.eg_material[k] + w.eg_pst[k][wi],
                );
                psq[6 + k][sq] = pack(
                    -(w.mg_material[k] + w.mg_pst[k][bi]),
                    -(w.eg_material[k] + w.eg_pst[k][bi]),
                );
                sq += 1;
            }
            k += 1;
        }
        Tables {
            psq,
            phase_inc: w.phase_inc,
            max_phase: w.max_phase,
            tempo: w.tempo,
        }
    }

    /// Evaluation of `pos` from the side to move's point of view.
    #[inline]
    pub fn evaluate(&self, pos: &Position) -> i32 {
        let mut s: i32 = 0;
        let mut phase = 0;
        // Pieces are counted in the loops: `count_ones` is a slow software
        // popcount on the baseline x86-64 target.
        for kind in PieceKind::ALL {
            let k = kind.index();
            let mut w = pos.pieces(Color::White, kind);
            let mut b = pos.pieces(Color::Black, kind);
            let wt = &self.psq[k];
            let bt = &self.psq[6 + k];
            let mut n = 0;
            while w != 0 {
                s = s.wrapping_add(wt[(w.trailing_zeros() & 63) as usize]);
                w &= w - 1;
                n += 1;
            }
            while b != 0 {
                s = s.wrapping_add(bt[(b.trailing_zeros() & 63) as usize]);
                b &= b - 1;
                n += 1;
            }
            phase += self.phase_inc[k] * n;
        }
        let phase = phase.min(self.max_phase);
        let mg = unpack_mg(s);
        let eg = unpack_eg(s);
        // Integer division truncates towards zero, so the result is exactly
        // antisymmetric under colour flipping.
        let white = (mg * phase + eg * (self.max_phase - phase)) / self.max_phase;
        let stm = match pos.side_to_move() {
            Color::White => white,
            Color::Black => -white,
        };
        stm + self.tempo
    }
}

/// Tables for the default [`PESTO`] weights, built at compile time.
static DEFAULT_TABLES: Tables = Tables::build(&PESTO);

/// Tapered PeSTO evaluation (material + piece-square tables + tempo).
#[derive(Clone, Debug)]
pub struct Pesto {
    tables: Tables,
}

impl Pesto {
    /// PeSTO with the default [`PESTO`] weights.
    pub fn new() -> Pesto {
        Pesto {
            tables: DEFAULT_TABLES.clone(),
        }
    }

    /// PeSTO-style evaluation with custom weights (for tuning).
    pub fn with_weights(w: &Weights) -> Pesto {
        Pesto {
            tables: Tables::build(w),
        }
    }
}

impl Default for Pesto {
    fn default() -> Self {
        Pesto::new()
    }
}

impl Evaluator for Pesto {
    #[inline]
    fn evaluate(&mut self, pos: &Position) -> i32 {
        self.tables.evaluate(pos)
    }
}

/// Default static evaluation (PeSTO), centipawns from the side to move's
/// point of view.
#[inline]
pub fn evaluate(pos: &Position) -> i32 {
    DEFAULT_TABLES.evaluate(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_round_trips() {
        for mg in [-9000, -1, 0, 1, 37, 9000] {
            for eg in [-9000, -1, 0, 1, 42, 9000] {
                let s = pack(mg, eg);
                assert_eq!((unpack_mg(s), unpack_eg(s)), (mg, eg));
                let sum = s.wrapping_add(pack(5, -7));
                assert_eq!((unpack_mg(sum), unpack_eg(sum)), (mg + 5, eg - 7));
            }
        }
    }

    #[test]
    fn startpos_is_tempo_only() {
        let p = Position::startpos();
        assert_eq!(evaluate(&p), PESTO.tempo);
        assert_eq!(Pesto::new().evaluate(&p), PESTO.tempo);
    }
}
