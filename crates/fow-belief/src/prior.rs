//! Opponent move models π(move | position).
//!
//! The belief weights a child state by `π(m | parent)`, where `parent` is a
//! full hypothetical position with the opponent to move and `m` one of its
//! legal moves. Implementations must be **pure** (deterministic functions of
//! their inputs) and thread-safe: the tracker calls them from rayon workers.
//!
//! * [`UniformPrior`] — `1/n` over the legal moves.
//! * [`SoftmaxPrior`] — softmax over cheap per-move features (captured
//!   value, promotions, castling, piece-square delta, moving onto a square
//!   the observer attacks, …) with a temperature, mixed with a uniform floor
//!   `ε`. Coefficients live in [`FeatureWeights`] so they can be fitted
//!   later (see [`SoftmaxPrior::features`]).

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks_set, sliders};
use fow_core::bitboard::{bb, squares_of};
use fow_core::{file_of, rank_of, Bitboard, Color, Move, PieceKind, Position};

/// Opponent move model. `moves` are all legal moves of
/// `pos.side_to_move()`; `out` must be filled with one probability per move
/// (same order), each `> 0`, summing to 1.
pub trait MovePrior: Send + Sync {
    fn move_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>);

    /// Short description for logs.
    fn name(&self) -> String;

    /// `true` if `move_probs` is always `1/n` (lets the tracker skip it).
    fn is_uniform(&self) -> bool {
        false
    }
}

/// π(m) = 1/n.
#[derive(Copy, Clone, Debug, Default)]
pub struct UniformPrior;

impl MovePrior for UniformPrior {
    fn move_probs(&self, _pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        out.clear();
        let p = 1.0 / moves.len().max(1) as f64;
        out.resize(moves.len(), p);
    }

    fn name(&self) -> String {
        "uniform".into()
    }

    fn is_uniform(&self) -> bool {
        true
    }
}

/// Number of per-move features of [`SoftmaxPrior`].
pub const NUM_FEATURES: usize = 11;

/// Feature names, in [`FeatureWeights::to_array`] order.
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "capture_value",
    "king_capture",
    "queen_promotion",
    "underpromotion",
    "castle",
    "pst_delta",
    "exposed",
    "hanging",
    "escape",
    "develop",
    "king_move",
];

/// Linear coefficients of the softmax prior (score = Σ coef·feature).
///
/// Feature definitions (mover = side to move, observer = the other side;
/// values in pawns: P 1, N 3, B 3.2, R 5, Q 9, K 10 for exposure):
///
/// | field | feature |
/// |---|---|
/// | `capture_value` | value of the captured piece (e.p. = 1; king excluded) |
/// | `king_capture` | 1 if the move captures the king |
/// | `queen_promotion` | 1 for promotion to a queen |
/// | `underpromotion` | 1 for promotion to N/B/R |
/// | `castle` | 1 for castling |
/// | `pst_delta` | piece-square-table gain of the moved piece, in pawns |
/// | `exposed` | value of the moved piece if the destination is attacked by the observer |
/// | `hanging` | same, but only if the destination is not defended by the mover |
/// | `escape` | value of the moved piece if its origin is attacked and its destination is not |
/// | `develop` | 1 for a knight/bishop leaving the mover's back rank |
/// | `king_move` | 1 for a non-castling king move |
///
/// Attack maps are those of the parent position (cheap approximation).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FeatureWeights {
    pub capture_value: f64,
    pub king_capture: f64,
    pub queen_promotion: f64,
    pub underpromotion: f64,
    pub castle: f64,
    pub pst_delta: f64,
    pub exposed: f64,
    pub hanging: f64,
    pub escape: f64,
    pub develop: f64,
    pub king_move: f64,
}

impl Default for FeatureWeights {
    /// Hand-set defaults (not fitted).
    fn default() -> Self {
        FeatureWeights {
            capture_value: 0.6,
            king_capture: 10.0,
            queen_promotion: 3.0,
            underpromotion: -1.0,
            castle: 1.5,
            pst_delta: 1.5,
            exposed: -0.2,
            hanging: -0.3,
            escape: 0.3,
            develop: 0.5,
            king_move: -0.7,
        }
    }
}

impl FeatureWeights {
    pub fn to_array(&self) -> [f64; NUM_FEATURES] {
        [
            self.capture_value,
            self.king_capture,
            self.queen_promotion,
            self.underpromotion,
            self.castle,
            self.pst_delta,
            self.exposed,
            self.hanging,
            self.escape,
            self.develop,
            self.king_move,
        ]
    }

    pub fn from_array(a: [f64; NUM_FEATURES]) -> Self {
        FeatureWeights {
            capture_value: a[0],
            king_capture: a[1],
            queen_promotion: a[2],
            underpromotion: a[3],
            castle: a[4],
            pst_delta: a[5],
            exposed: a[6],
            hanging: a[7],
            escape: a[8],
            develop: a[9],
            king_move: a[10],
        }
    }

    /// All coefficients zero (softmax becomes uniform).
    pub fn zero() -> Self {
        FeatureWeights::from_array([0.0; NUM_FEATURES])
    }
}

/// Which opponent model a [`crate::BeliefConfig`] builds.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum PriorKind {
    Uniform,
    #[default]
    Softmax,
}

/// Configuration of the built-in opponent models.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PriorConfig {
    pub kind: PriorKind,
    /// Softmax temperature (score / T).
    pub temperature: f64,
    /// Uniform floor: π = (1-ε)·softmax + ε/n.
    pub epsilon: f64,
    pub weights: FeatureWeights,
}

impl Default for PriorConfig {
    fn default() -> Self {
        PriorConfig {
            kind: PriorKind::Softmax,
            temperature: 1.0,
            epsilon: 0.04,
            weights: FeatureWeights::default(),
        }
    }
}

impl PriorConfig {
    /// The uniform model.
    pub fn uniform() -> Self {
        PriorConfig {
            kind: PriorKind::Uniform,
            ..PriorConfig::default()
        }
    }

    /// Builds the configured model.
    pub fn build(&self) -> Box<dyn MovePrior> {
        match self.kind {
            PriorKind::Uniform => Box::new(UniformPrior),
            PriorKind::Softmax => Box::new(SoftmaxPrior::new(*self)),
        }
    }
}

/// Softmax-over-features opponent model with a uniform floor.
#[derive(Clone, Debug)]
pub struct SoftmaxPrior {
    cfg: PriorConfig,
    coef: [f64; NUM_FEATURES],
}

/// Piece values in pawns (index = `PieceKind`); the king's value is only
/// used for the exposure features.
const VALUE: [f64; 6] = [1.0, 3.0, 3.2, 5.0, 9.0, 10.0];

/// Simplified piece-square tables (centipawns), written from White's side
/// with rank 8 first (index = (7 - rank) * 8 + file for White).
#[rustfmt::skip]
const PST: [[i16; 64]; 6] = [
    // pawn
    [  0,  0,  0,  0,  0,  0,  0,  0,
      50, 50, 50, 50, 50, 50, 50, 50,
      10, 10, 20, 30, 30, 20, 10, 10,
       5,  5, 10, 25, 25, 10,  5,  5,
       0,  0,  0, 20, 20,  0,  0,  0,
       5, -5,-10,  0,  0,-10, -5,  5,
       5, 10, 10,-20,-20, 10, 10,  5,
       0,  0,  0,  0,  0,  0,  0,  0],
    // knight
    [-50,-40,-30,-30,-30,-30,-40,-50,
     -40,-20,  0,  0,  0,  0,-20,-40,
     -30,  0, 10, 15, 15, 10,  0,-30,
     -30,  5, 15, 20, 20, 15,  5,-30,
     -30,  0, 15, 20, 20, 15,  0,-30,
     -30,  5, 10, 15, 15, 10,  5,-30,
     -40,-20,  0,  5,  5,  0,-20,-40,
     -50,-40,-30,-30,-30,-30,-40,-50],
    // bishop
    [-20,-10,-10,-10,-10,-10,-10,-20,
     -10,  0,  0,  0,  0,  0,  0,-10,
     -10,  0,  5, 10, 10,  5,  0,-10,
     -10,  5,  5, 10, 10,  5,  5,-10,
     -10,  0, 10, 10, 10, 10,  0,-10,
     -10, 10, 10, 10, 10, 10, 10,-10,
     -10,  5,  0,  0,  0,  0,  5,-10,
     -20,-10,-10,-10,-10,-10,-10,-20],
    // rook
    [  0,  0,  0,  0,  0,  0,  0,  0,
       5, 10, 10, 10, 10, 10, 10,  5,
      -5,  0,  0,  0,  0,  0,  0, -5,
      -5,  0,  0,  0,  0,  0,  0, -5,
      -5,  0,  0,  0,  0,  0,  0, -5,
      -5,  0,  0,  0,  0,  0,  0, -5,
      -5,  0,  0,  0,  0,  0,  0, -5,
       0,  0,  0,  5,  5,  0,  0,  0],
    // queen
    [-20,-10,-10, -5, -5,-10,-10,-20,
     -10,  0,  0,  0,  0,  0,  0,-10,
     -10,  0,  5,  5,  5,  5,  0,-10,
      -5,  0,  5,  5,  5,  5,  0, -5,
       0,  0,  5,  5,  5,  5,  0, -5,
     -10,  5,  5,  5,  5,  5,  0,-10,
     -10,  0,  5,  0,  0,  0,  0,-10,
     -20,-10,-10, -5, -5,-10,-10,-20],
    // king (middle game)
    [-30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -30,-40,-40,-50,-50,-40,-40,-30,
     -20,-30,-30,-40,-40,-30,-30,-20,
     -10,-20,-20,-20,-20,-20,-20,-10,
      20, 20,  0,  0,  0,  0, 20, 20,
      20, 30, 10,  0,  0, 10, 30, 20],
];

#[inline]
fn pst(kind: PieceKind, c: Color, sq: u8) -> f64 {
    let (f, r) = (file_of(sq) as usize, rank_of(sq) as usize);
    let idx = match c {
        Color::White => (7 - r) * 8 + f,
        Color::Black => r * 8 + f,
    };
    PST[kind.index()][idx] as f64
}

/// Squares `c` attacks in `pos` (could capture on if `c` were to move;
/// pawns diagonally, no e.p.).
pub fn attack_map(pos: &Position, c: Color) -> Bitboard {
    let t = sliders();
    let occ = pos.occupied();
    let mut a = pawn_attacks_set(c, pos.pieces(c, PieceKind::Pawn));
    for sq in squares_of(pos.pieces(c, PieceKind::Knight)) {
        a |= knight_attacks(sq);
    }
    for sq in squares_of(pos.pieces(c, PieceKind::King)) {
        a |= king_attacks(sq);
    }
    let q = pos.pieces(c, PieceKind::Queen);
    for sq in squares_of(pos.pieces(c, PieceKind::Bishop) | q) {
        a |= t.bishop(sq, occ);
    }
    for sq in squares_of(pos.pieces(c, PieceKind::Rook) | q) {
        a |= t.rook(sq, occ);
    }
    a
}

impl SoftmaxPrior {
    pub fn new(cfg: PriorConfig) -> Self {
        SoftmaxPrior {
            coef: cfg.weights.to_array(),
            cfg,
        }
    }

    pub fn config(&self) -> &PriorConfig {
        &self.cfg
    }

    /// Feature vectors of every move (for fitting the coefficients by
    /// maximum likelihood). `moves` must be legal moves of the side to move.
    pub fn features(pos: &Position, moves: &[Move]) -> Vec<[f64; NUM_FEATURES]> {
        let ctx = FeatureCtx::new(pos);
        moves.iter().map(|&m| ctx.features(pos, m)).collect()
    }
}

struct FeatureCtx {
    mover: Color,
    observer_attacks: Bitboard,
    mover_attacks: Bitboard,
    back_rank: Bitboard,
}

impl FeatureCtx {
    fn new(pos: &Position) -> Self {
        let mover = pos.side_to_move();
        FeatureCtx {
            mover,
            observer_attacks: attack_map(pos, !mover),
            mover_attacks: attack_map(pos, mover),
            back_rank: match mover {
                Color::White => 0xFF,
                Color::Black => 0xFF << 56,
            },
        }
    }

    #[inline]
    fn features(&self, pos: &Position, m: Move) -> [f64; NUM_FEATURES] {
        let mut f = [0.0; NUM_FEATURES];
        let Some(piece) = pos.piece_at(m.from) else {
            return f;
        };
        let moved = piece.kind;
        let target = pos.piece_at(m.to);
        match target {
            Some(t) if t.kind == PieceKind::King => f[1] = 1.0,
            Some(t) => f[0] = VALUE[t.kind.index()],
            None if moved == PieceKind::Pawn && file_of(m.from) != file_of(m.to) => f[0] = 1.0,
            None => {}
        }
        match m.promo {
            Some(PieceKind::Queen) => f[2] = 1.0,
            Some(_) => f[3] = 1.0,
            None => {}
        }
        let castle = moved == PieceKind::King && m.from.abs_diff(m.to) == 2;
        if castle {
            f[4] = 1.0;
        }
        let after = m.promo.unwrap_or(moved);
        f[5] = (pst(after, self.mover, m.to) - pst(moved, self.mover, m.from)) / 100.0;
        let to_b = bb(m.to);
        let v = VALUE[after.index()];
        if self.observer_attacks & to_b != 0 {
            f[6] = v;
            if self.mover_attacks & to_b == 0 {
                f[7] = v;
            }
        } else if self.observer_attacks & bb(m.from) != 0 {
            f[8] = VALUE[moved.index()];
        }
        if matches!(moved, PieceKind::Knight | PieceKind::Bishop)
            && self.back_rank & bb(m.from) != 0
        {
            f[9] = 1.0;
        }
        if moved == PieceKind::King && !castle {
            f[10] = 1.0;
        }
        f
    }
}

impl MovePrior for SoftmaxPrior {
    fn move_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        out.clear();
        let n = moves.len();
        if n == 0 {
            return;
        }
        let ctx = FeatureCtx::new(pos);
        let inv_t = 1.0 / self.cfg.temperature.max(1e-9);
        let mut max = f64::NEG_INFINITY;
        for &m in moves {
            let f = ctx.features(pos, m);
            let s = self.coef.iter().zip(&f).map(|(c, x)| c * x).sum::<f64>() * inv_t;
            if s > max {
                max = s;
            }
            out.push(s);
        }
        let mut z = 0.0;
        for s in out.iter_mut() {
            *s = (*s - max).exp();
            z += *s;
        }
        let eps = self.cfg.epsilon.clamp(0.0, 1.0);
        let floor = eps / n as f64;
        let scale = (1.0 - eps) / z;
        for s in out.iter_mut() {
            *s = *s * scale + floor;
        }
    }

    fn name(&self) -> String {
        format!(
            "softmax(T={}, eps={})",
            self.cfg.temperature, self.cfg.epsilon
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_sum_to_one() {
        let prior = SoftmaxPrior::new(PriorConfig::default());
        let fens = [
            fow_core::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 1",
        ];
        let mut out = Vec::new();
        for fen in fens {
            let p = Position::from_fen(fen).unwrap();
            let moves = p.legal_moves();
            prior.move_probs(&p, &moves, &mut out);
            assert_eq!(out.len(), moves.len());
            let s: f64 = out.iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
            assert!(out.iter().all(|&x| x >= 0.04 / moves.len() as f64 - 1e-15));
        }
    }

    #[test]
    fn captures_are_preferred() {
        // Black queen on h4 can take the e4 pawn? Use a simple hanging queen.
        let p = Position::from_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap();
        let prior = SoftmaxPrior::new(PriorConfig::default());
        let moves = p.legal_moves();
        let mut out = Vec::new();
        prior.move_probs(&p, &moves, &mut out);
        let i = moves.iter().position(|m| m.to_uci() == "d1d5").unwrap();
        let best = out.iter().cloned().fold(0.0, f64::max);
        assert_eq!(out[i], best);
        UniformPrior.move_probs(&p, &moves, &mut out);
        assert!((out[0] - 1.0 / moves.len() as f64).abs() < 1e-15);
    }
}
