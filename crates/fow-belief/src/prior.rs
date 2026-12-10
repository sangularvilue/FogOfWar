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
//! * [`RichPrior`] — the same model over [`NUM_RICH`] features: the 11 of
//!   [`SoftmaxPrior`] plus king-directed play (attacks on the observer's
//!   king and its zone), visibility to the observer, threats, piece kinds,
//!   pawn pushes and whether the move leaves the mover's own king
//!   capturable (see [`RichPrior::features`] and [`RICH_NAMES`]).

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks, pawn_attacks_set, sliders};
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

    /// Number of mixture components K (1 = a single model). With K > 1 the
    /// belief keeps mixture weights α (starting at
    /// [`MovePrior::initial_weights`]), weights a child by
    /// `Σ_k α_k π_k(m)` and after every opponent ply updates α with
    /// [`MovePrior::adapt_weights`] from each component's probability of
    /// the observation.
    fn num_components(&self) -> usize {
        1
    }

    /// Per-component probabilities, `out[k * n + j] = π_k(moves[j])`
    /// (`n = moves.len()`); for K = 1 the same as `move_probs`.
    fn component_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        self.move_probs(pos, moves, out)
    }

    /// Initial mixture weights (length K, summing to 1).
    fn initial_weights(&self) -> Vec<f64> {
        vec![1.0]
    }

    /// Posterior update of the mixture weights `alpha` given `mass[k]`,
    /// the probability of the observation under component k (summed over
    /// the parents' weights and their consistent moves). Default: no-op.
    fn adapt_weights(&self, _alpha: &mut [f64], _mass: &[f64]) {}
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
    /// [`RichPrior`] with [`PriorConfig::rich`].
    Rich,
    /// [`MixturePrior`] of [`PriorConfig::mixture`] (online-weighted).
    Mixture,
}

/// Configuration of the built-in opponent models.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PriorConfig {
    pub kind: PriorKind,
    /// Softmax temperature (score / T).
    pub temperature: f64,
    /// Uniform floor: π = (1-ε)·softmax + ε/n.
    pub epsilon: f64,
    /// Coefficients of [`PriorKind::Softmax`].
    pub weights: FeatureWeights,
    /// Coefficients of [`PriorKind::Rich`] ([`RICH_NAMES`] order).
    pub rich: RichWeights,
    /// Components of [`PriorKind::Mixture`].
    pub mixture: Option<&'static MixtureSpec>,
}

impl Default for PriorConfig {
    fn default() -> Self {
        PriorConfig {
            kind: PriorKind::Softmax,
            temperature: 1.0,
            epsilon: 0.04,
            weights: FeatureWeights::default(),
            rich: RichWeights::default(),
            mixture: None,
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
            PriorKind::Rich => Box::new(RichPrior::new(*self)),
            PriorKind::Mixture => Box::new(MixturePrior::new(
                self.mixture
                    .expect("PriorKind::Mixture needs PriorConfig::mixture"),
            )),
        }
    }

    /// An online-weighted mixture ([`MixturePrior`]).
    pub fn mixture(spec: &'static MixtureSpec) -> Self {
        PriorConfig {
            kind: PriorKind::Mixture,
            mixture: Some(spec),
            ..PriorConfig::default()
        }
    }

    /// A [`PriorKind::Rich`] model with coefficients `rich` (T = 1).
    pub fn rich(rich: [f64; NUM_RICH], epsilon: f64) -> Self {
        PriorConfig {
            kind: PriorKind::Rich,
            temperature: 1.0,
            epsilon,
            rich: RichWeights(rich),
            ..PriorConfig::default()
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

// ------------------------------------------------------------- rich prior

/// Number of per-move features of [`RichPrior`].
pub const NUM_RICH: usize = 33;

/// Feature names of [`RichPrior`], in coefficient order. The first
/// [`NUM_FEATURES`] are exactly [`SoftmaxPrior`]'s.
pub const RICH_NAMES: [&str; NUM_RICH] = [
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
    "check",
    "zone_after",
    "zone_delta",
    "toward_king",
    "near_king",
    "seen_to",
    "seen_from",
    "threat",
    "free_capture",
    "pawn_push",
    "pawn_rank",
    "knight_move",
    "bishop_move",
    "rook_move",
    "queen_move",
    "retreat",
    "trade",
    "double_push",
    "self_kc",
    "hidden_check",
    "hidden_zone",
    "hidden_toward",
];

/// Coefficients of [`RichPrior`] ([`RICH_NAMES`] order). The default is the
/// hand-set [`FeatureWeights`] on the first 11 features and 0 elsewhere.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RichWeights(pub [f64; NUM_RICH]);

impl Default for RichWeights {
    fn default() -> Self {
        let mut w = [0.0; NUM_RICH];
        w[..NUM_FEATURES].copy_from_slice(&FeatureWeights::default().to_array());
        RichWeights(w)
    }
}

/// Softmax-over-features opponent model on the [`NUM_RICH`] features of
/// [`RichPrior::features`], with a temperature and a uniform floor ε
/// (as [`SoftmaxPrior`]).
///
/// Feature definitions beyond [`FeatureWeights`]'s (mover = side to move,
/// observer = the other side, the observer's king `K`; "after" uses the
/// occupancy after the move, castling rook moves and e.p. victims aside):
///
/// | feature | definition |
/// |---|---|
/// | `check` | 1 if after the move some mover piece attacks `K` (direct or discovered) |
/// | `zone_after` | squares of `K`'s zone (`K` and its neighbours) the moved piece attacks after the move (non-king moves) |
/// | `zone_delta` | `zone_after` minus the same count from the origin before the move |
/// | `toward_king` | Chebyshev distance to `K` from the origin minus from the destination (non-king moves) |
/// | `near_king` | 1 if the destination is within distance 2 of `K` (non-king moves) |
/// | `seen_to`, `seen_from` | 1 if the destination / origin is visible to the observer in the parent |
/// | `threat` | value of the most valuable observer piece (king excluded) newly attacked by the moved piece |
/// | `free_capture` | captured value if the destination is not attacked by the observer |
/// | `pawn_push` | 1 for a non-capturing pawn move |
/// | `pawn_rank` | relative rank (0–7) of a pawn's destination / 7 |
/// | `knight_move` … `queen_move` | 1 if that piece kind moves |
/// | `retreat` | 1 for a knight, bishop, rook or queen moving towards its own back rank |
/// | `trade` | captured value minus moved value if the destination is attacked by the observer |
/// | `double_push` | 1 for a pawn double push |
/// | `self_kc` | 1 if after the move the observer attacks the mover's king |
/// | `hidden_check`, `hidden_zone`, `hidden_toward` | `check`, `zone_after`, `toward_king` when the destination is not visible to the observer |
#[derive(Clone, Debug)]
pub struct RichPrior {
    cfg: PriorConfig,
    coef: [f64; NUM_RICH],
}

impl RichPrior {
    pub fn new(cfg: PriorConfig) -> Self {
        RichPrior {
            coef: cfg.rich.0,
            cfg,
        }
    }

    pub fn config(&self) -> &PriorConfig {
        &self.cfg
    }

    /// Feature vectors of every move (for fitting). `moves` must be legal
    /// moves of the side to move.
    pub fn features(pos: &Position, moves: &[Move]) -> Vec<[f64; NUM_RICH]> {
        let ctx = RichCtx::new(pos);
        moves.iter().map(|&m| ctx.features(pos, m)).collect()
    }
}

/// Squares a piece of `kind` and colour `c` on `sq` attacks with occupancy
/// `occ`.
#[inline]
fn piece_attacks(kind: PieceKind, c: Color, sq: u8, occ: Bitboard) -> Bitboard {
    let t = sliders();
    match kind {
        PieceKind::Pawn => pawn_attacks(c, sq),
        PieceKind::Knight => knight_attacks(sq),
        PieceKind::Bishop => t.bishop(sq, occ),
        PieceKind::Rook => t.rook(sq, occ),
        PieceKind::Queen => t.queen(sq, occ),
        PieceKind::King => king_attacks(sq),
    }
}

#[inline]
fn chebyshev(a: u8, b: u8) -> f64 {
    let df = (file_of(a) as i32 - file_of(b) as i32).abs();
    let dr = (rank_of(a) as i32 - rank_of(b) as i32).abs();
    df.max(dr) as f64
}

/// Relative rank (0 = own back rank) of `sq` for colour `c`.
#[inline]
fn rel_rank(c: Color, sq: u8) -> i32 {
    match c {
        Color::White => rank_of(sq) as i32,
        Color::Black => 7 - rank_of(sq) as i32,
    }
}

/// Per-parent context of [`RichPrior`].
struct RichCtx {
    base: FeatureCtx,
    occ: Bitboard,
    /// The observer's king square and zone.
    king: Option<u8>,
    zone: Bitboard,
    /// The observer's visible squares in the parent.
    obs_vis: Bitboard,
    obs_occ: Bitboard,
    /// The mover's king square.
    own_king: Option<u8>,
    /// Mover's diagonal / orthogonal sliders.
    diag: Bitboard,
    ortho: Bitboard,
    /// Observer's pieces by kind.
    obs: [Bitboard; 6],
}

impl RichCtx {
    fn new(pos: &Position) -> Self {
        let base = FeatureCtx::new(pos);
        let mover = base.mover;
        let observer = !mover;
        let king = pos.king_square(observer);
        let q = pos.pieces(mover, PieceKind::Queen);
        let mut obs = [0; 6];
        for k in PieceKind::ALL {
            obs[k.index()] = pos.pieces(observer, k);
        }
        RichCtx {
            occ: pos.occupied(),
            zone: king.map_or(0, |k| king_attacks(k) | bb(k)),
            king,
            obs_vis: pos.visible(observer),
            obs_occ: pos.occupancy(observer),
            own_king: pos.king_square(mover),
            diag: pos.pieces(mover, PieceKind::Bishop) | q,
            ortho: pos.pieces(mover, PieceKind::Rook) | q,
            obs,
            base,
        }
    }

    #[inline]
    fn features(&self, pos: &Position, m: Move) -> [f64; NUM_RICH] {
        let mut f = [0.0; NUM_RICH];
        let b = self.base.features(pos, m);
        f[..NUM_FEATURES].copy_from_slice(&b);
        let Some(piece) = pos.piece_at(m.from) else {
            return f;
        };
        let mover = self.base.mover;
        let moved = piece.kind;
        let after = m.promo.unwrap_or(moved);
        let (from_b, to_b) = (bb(m.from), bb(m.to));
        let target = pos.piece_at(m.to);
        // Captured square (e.p.: the victim behind the destination).
        let ep = moved == PieceKind::Pawn && target.is_none() && file_of(m.from) != file_of(m.to);
        let captured: Bitboard = if ep {
            bb(match mover {
                Color::White => m.to - 8,
                Color::Black => m.to + 8,
            })
        } else if target.is_some() {
            to_b
        } else {
            0
        };
        let occ2 = ((self.occ & !from_b) | to_b) & !(captured & !to_b);
        let att_to = piece_attacks(after, mover, m.to, occ2);
        let is_king = moved == PieceKind::King;
        let t = sliders();
        if let Some(k) = self.king {
            let kb = bb(k);
            let disc = (t.bishop(k, occ2) & self.diag & !from_b)
                | (t.rook(k, occ2) & self.ortho & !from_b);
            if att_to & kb != 0 || disc != 0 {
                f[11] = 1.0;
            }
            if !is_king {
                let za = (att_to & self.zone).count_ones() as f64;
                let zb =
                    (piece_attacks(moved, mover, m.from, self.occ) & self.zone).count_ones() as f64;
                f[12] = za;
                f[13] = za - zb;
                let dt = chebyshev(m.to, k);
                f[14] = chebyshev(m.from, k) - dt;
                if dt <= 2.0 {
                    f[15] = 1.0;
                }
            }
        }
        if self.obs_vis & to_b != 0 {
            f[16] = 1.0;
        }
        if self.obs_vis & from_b != 0 {
            f[17] = 1.0;
        }
        // Newly attacked observer pieces (king excluded).
        let before = piece_attacks(moved, mover, m.from, self.occ);
        let newly =
            att_to & self.obs_occ & !self.obs[PieceKind::King.index()] & !captured & !before;
        if newly != 0 {
            for k in [
                PieceKind::Queen,
                PieceKind::Rook,
                PieceKind::Bishop,
                PieceKind::Knight,
                PieceKind::Pawn,
            ] {
                if newly & self.obs[k.index()] != 0 {
                    f[18] = VALUE[k.index()];
                    break;
                }
            }
        }
        let attacked = self.base.observer_attacks & to_b != 0;
        let cap_value = f[0];
        if cap_value > 0.0 && !attacked {
            f[19] = cap_value;
        }
        if moved == PieceKind::Pawn {
            if captured == 0 {
                f[20] = 1.0;
            }
            f[21] = rel_rank(mover, m.to) as f64 / 7.0;
            if m.from.abs_diff(m.to) == 16 {
                f[28] = 1.0;
            }
        }
        match moved {
            PieceKind::Knight => f[22] = 1.0,
            PieceKind::Bishop => f[23] = 1.0,
            PieceKind::Rook => f[24] = 1.0,
            PieceKind::Queen => f[25] = 1.0,
            _ => {}
        }
        if matches!(
            moved,
            PieceKind::Knight | PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen
        ) && rel_rank(mover, m.to) < rel_rank(mover, m.from)
        {
            f[26] = 1.0;
        }
        if cap_value > 0.0 && attacked {
            f[27] = cap_value - VALUE[moved.index()];
        }
        // Does the observer attack the mover's king after the move?
        let own_king = if is_king { Some(m.to) } else { self.own_king };
        if let Some(kk) = own_king {
            let alive = !captured;
            let o = &self.obs;
            let by = (pawn_attacks(mover, kk) & o[PieceKind::Pawn.index()])
                | (knight_attacks(kk) & o[PieceKind::Knight.index()])
                | (king_attacks(kk) & o[PieceKind::King.index()])
                | (t.bishop(kk, occ2)
                    & (o[PieceKind::Bishop.index()] | o[PieceKind::Queen.index()]))
                | (t.rook(kk, occ2) & (o[PieceKind::Rook.index()] | o[PieceKind::Queen.index()]));
            if by & alive != 0 {
                f[29] = 1.0;
            }
        }
        if f[16] == 0.0 {
            f[30] = f[11];
            f[31] = f[12];
            f[32] = f[14];
        }
        f
    }
}

/// `out` holds scores; turns them into (1-ε)·softmax + ε/n in place.
#[inline]
fn softmax_with_floor(out: &mut [f64], max: f64, epsilon: f64) {
    let n = out.len();
    let mut z = 0.0;
    for s in out.iter_mut() {
        *s = (*s - max).exp();
        z += *s;
    }
    let eps = epsilon.clamp(0.0, 1.0);
    let floor = eps / n as f64;
    let scale = (1.0 - eps) / z;
    for s in out.iter_mut() {
        *s = *s * scale + floor;
    }
}

impl MovePrior for RichPrior {
    fn move_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        out.clear();
        if moves.is_empty() {
            return;
        }
        let ctx = RichCtx::new(pos);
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
        softmax_with_floor(out, max, self.cfg.epsilon);
    }

    fn name(&self) -> String {
        format!("rich(T={}, eps={})", self.cfg.temperature, self.cfg.epsilon)
    }
}

// ---------------------------------------------------------- mixture prior

/// One component of a [`MixtureSpec`]: a [`RichPrior`] (T = 1).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixtureComponent {
    pub name: &'static str,
    pub rich: [f64; NUM_RICH],
    pub epsilon: f64,
    /// Initial (prior) mixture weight.
    pub weight: f64,
}

/// An online-weighted mixture of [`RichPrior`] components.
///
/// The belief starts from the components' initial weights α and, after
/// every opponent ply, multiplies α_k by `L_k^rate`, where `L_k` is the
/// probability of the received observation under component k given the
/// current belief (Σ over parents of weight × Σ over the parent's
/// consistent moves of π_k), then renormalises and lifts every weight to
/// at least `floor`. That is Bayes' rule over "which model is the
/// opponent" with the state distribution shared between components (an
/// interacting-multiple-model approximation); it depends on nothing but
/// the observer's own observations.
#[derive(Debug, PartialEq)]
pub struct MixtureSpec {
    pub components: &'static [MixtureComponent],
    /// Lower bound on every weight after an update (keeps switching
    /// possible); 0 = none.
    pub floor: f64,
    /// Exponent on each ply's likelihood (1 = Bayes; < 1 adapts slower).
    pub rate: f64,
}

/// Prior of [`PriorKind::Mixture`]: `move_probs` uses the initial weights;
/// the belief uses [`MovePrior::component_probs`] with its current
/// weights.
#[derive(Clone, Debug)]
pub struct MixturePrior {
    spec: &'static MixtureSpec,
}

impl MixturePrior {
    pub fn new(spec: &'static MixtureSpec) -> Self {
        assert!(!spec.components.is_empty(), "empty mixture");
        MixturePrior { spec }
    }

    pub fn spec(&self) -> &'static MixtureSpec {
        self.spec
    }

    /// Mixture probabilities with weights `alpha` (length K).
    pub fn probs_with(&self, pos: &Position, moves: &[Move], alpha: &[f64], out: &mut Vec<f64>) {
        let n = moves.len();
        let mut comp = Vec::with_capacity(n * alpha.len());
        self.component_probs(pos, moves, &mut comp);
        out.clear();
        out.resize(n, 0.0);
        for (k, a) in alpha.iter().enumerate() {
            for j in 0..n {
                out[j] += a * comp[k * n + j];
            }
        }
    }
}

impl MovePrior for MixturePrior {
    fn move_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        let a = self.initial_weights();
        self.probs_with(pos, moves, &a, out)
    }

    fn name(&self) -> String {
        let names: Vec<&str> = self.spec.components.iter().map(|c| c.name).collect();
        format!(
            "mixture({}; floor={}, rate={})",
            names.join(","),
            self.spec.floor,
            self.spec.rate
        )
    }

    fn num_components(&self) -> usize {
        self.spec.components.len()
    }

    fn component_probs(&self, pos: &Position, moves: &[Move], out: &mut Vec<f64>) {
        out.clear();
        let n = moves.len();
        if n == 0 {
            return;
        }
        let ctx = RichCtx::new(pos);
        let feats: Vec<[f64; NUM_RICH]> = moves.iter().map(|&m| ctx.features(pos, m)).collect();
        for c in self.spec.components {
            let start = out.len();
            let mut max = f64::NEG_INFINITY;
            for f in &feats {
                let s = c.rich.iter().zip(f).map(|(w, x)| w * x).sum::<f64>();
                max = max.max(s);
                out.push(s);
            }
            softmax_with_floor(&mut out[start..], max, c.epsilon);
        }
    }

    fn initial_weights(&self) -> Vec<f64> {
        let w: Vec<f64> = self
            .spec
            .components
            .iter()
            .map(|c| c.weight.max(0.0))
            .collect();
        let z: f64 = w.iter().sum();
        if z > 0.0 {
            w.iter().map(|x| x / z).collect()
        } else {
            vec![1.0 / w.len() as f64; w.len()]
        }
    }

    fn adapt_weights(&self, alpha: &mut [f64], mass: &[f64]) {
        let k = alpha.len();
        if k < 2 || mass.len() != k {
            return;
        }
        let top = mass.iter().cloned().fold(0.0, f64::max);
        if !(top > 0.0 && top.is_finite()) {
            return;
        }
        // Likelihood ratios relative to the best component (scale-free).
        for (a, &m) in alpha.iter_mut().zip(mass) {
            *a *= (m / top).max(0.0).powf(self.spec.rate);
        }
        let z: f64 = alpha.iter().sum();
        if !(z > 0.0 && z.is_finite()) {
            alpha.copy_from_slice(&self.initial_weights());
            return;
        }
        for a in alpha.iter_mut() {
            *a /= z;
        }
        let floor = self.spec.floor.clamp(0.0, 1.0 / k as f64);
        if floor > 0.0 {
            for a in alpha.iter_mut() {
                *a = a.max(floor);
            }
            let z: f64 = alpha.iter().sum();
            for a in alpha.iter_mut() {
                *a /= z;
            }
        }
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

    fn rich_of(fen: &str, uci: &str) -> [f64; NUM_RICH] {
        let p = Position::from_fen(fen).unwrap();
        let moves = p.legal_moves();
        let i = moves
            .iter()
            .position(|m| m.to_uci() == uci)
            .unwrap_or_else(|| panic!("{uci} not legal in {fen}"));
        RichPrior::features(&p, &moves)[i]
    }

    fn idx(name: &str) -> usize {
        RICH_NAMES.iter().position(|&n| n == name).unwrap()
    }

    #[test]
    fn rich_extends_softmax_features() {
        let fens = [
            fow_core::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 1",
            "8/2P5/8/3k4/8/8/5p2/4K3 w - - 0 1",
        ];
        let mut out = Vec::new();
        for fen in fens {
            let p = Position::from_fen(fen).unwrap();
            let moves = p.legal_moves();
            let a = SoftmaxPrior::features(&p, &moves);
            let b = RichPrior::features(&p, &moves);
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x[..], y[..NUM_FEATURES]);
            }
            // Default rich weights = the hand-set softmax prior.
            let rich = RichPrior::new(PriorConfig {
                kind: PriorKind::Rich,
                ..PriorConfig::default()
            });
            let soft = SoftmaxPrior::new(PriorConfig::default());
            let mut o2 = Vec::new();
            rich.move_probs(&p, &moves, &mut out);
            soft.move_probs(&p, &moves, &mut o2);
            let s: f64 = out.iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
            // Extra features are non-zero, but their weights are 0.
            for (x, y) in out.iter().zip(&o2) {
                assert!((x - y).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn rich_king_features() {
        // White rook to e1 attacks the black king on e8 (direct check).
        let f = rich_of("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8");
        assert_eq!(f[idx("check")], 1.0);
        let f = rich_of("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a2");
        assert_eq!(f[idx("check")], 0.0);
        assert_eq!(f[idx("rook_move")], 1.0);
        // Discovered check: the knight leaves the e-file in front of the rook.
        let f = rich_of("4k3/8/8/8/4N3/8/8/4RK2 w - - 0 1", "e4c3");
        assert_eq!(f[idx("check")], 1.0);
        assert_eq!(f[idx("knight_move")], 1.0);
        assert!(f[idx("toward_king")] < 0.0);
        // Approaching the king zone.
        let f = rich_of("4k3/8/8/8/4N3/8/8/4RK2 w - - 0 1", "e4f6");
        assert_eq!(f[idx("check")], 1.0); // f6 knight attacks e8
        assert!(f[idx("zone_after")] >= 1.0);
        assert_eq!(f[idx("near_king")], 1.0);
        // The king steps next to the enemy queen: self capture risk.
        let f = rich_of("4k3/8/8/8/8/3q4/8/4K3 w - - 0 1", "e1e2");
        assert_eq!(f[idx("self_kc")], 1.0);
        let f = rich_of("4k3/8/8/8/8/3q4/8/4K3 w - - 0 1", "e1f2");
        assert_eq!(f[idx("self_kc")], 0.0);
        assert_eq!(f[idx("king_move")], 1.0);
        // Capturing the attacker removes the risk; pawn features.
        let f = rich_of("4k3/8/8/8/8/3q4/4P3/4K3 w - - 0 1", "e2d3");
        assert_eq!(f[idx("self_kc")], 0.0);
        assert_eq!(f[idx("free_capture")], 9.0);
        let f = rich_of("4k3/8/8/8/8/3q4/4P3/4K3 w - - 0 1", "e2e4");
        assert_eq!(f[idx("double_push")], 1.0);
        assert_eq!(f[idx("pawn_push")], 1.0);
        assert!((f[idx("pawn_rank")] - 3.0 / 7.0).abs() < 1e-12);
        // Pinned piece moving away exposes the king.
        let f = rich_of("4k3/8/8/8/4r3/8/4B3/4K3 w - - 0 1", "e2d3");
        assert_eq!(f[idx("self_kc")], 1.0);
        // Threat: the bishop newly attacks the rook.
        let f = rich_of("4k3/8/2r5/8/8/8/8/1B2K3 w - - 0 1", "b1e4");
        assert_eq!(f[idx("threat")], 5.0);
        let f = rich_of("4k3/8/2r5/8/8/8/8/1B2K3 w - - 0 1", "b1c2");
        assert_eq!(f[idx("threat")], 0.0);
        // Hidden vs seen checks.
        let f = rich_of("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8");
        assert_eq!(f[idx("hidden_check")], 1.0);
        assert_eq!(f[idx("hidden_toward")], f[idx("toward_king")]);
        let f = rich_of("4k3/8/8/8/8/8/8/3RK3 w - - 0 1", "d1d8");
        assert_eq!(f[idx("check")], 1.0);
        assert_eq!(f[idx("seen_to")], 1.0);
        assert_eq!(f[idx("hidden_check")], 0.0);
        assert_eq!(f[idx("hidden_zone")], 0.0);
        // Visibility to the observer: black's rook sees down the h-file.
        let f = rich_of("4k2r/8/8/8/8/8/8/4K2N w - - 0 1", "h1g3");
        assert_eq!(f[idx("seen_to")], 0.0);
        assert_eq!(f[idx("seen_from")], 1.0);
    }
}
