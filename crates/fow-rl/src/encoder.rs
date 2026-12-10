//! Per-seat input encoders of the [`crate::VecEnv`] (chosen at
//! construction through [`ObsEncoding`]).
//!
//! The stepping logic only ever calls [`SeatEncoder::reset`],
//! [`SeatEncoder::observe`] (every observation of that seat's own stream,
//! in order, the one right after its own move included) and
//! [`SeatEncoder::decided`] (the seat acted). What a decision's input looks
//! like is up to the encoder:
//!
//! * [`InputKind::Tensor`]: a fixed-size `u8` tensor per decision
//!   ([`PlanesEncoder`]: the `fow-data` feature planes, v1 or v2);
//! * [`InputKind::Raw`]: the seat's new [`Observation`]s since its previous
//!   decision ([`RawEncoder`]), returned as a struct-of-arrays
//!   [`RawBatch`] — the format-neutral stream a sequence model consumes.
//!
//! Further encoders (e.g. tokens for a sequence model) plug in with
//! [`ObsEncoding::Custom`] without touching the env. Every encoder must be a
//! pure function of the observation stream it is fed (`tests/anticheat.rs`).

use std::sync::Arc;

use fow_core::{Color, Move, Observation, Outcome, PieceKind};
use fow_data::datagen::outcome_code;
use fow_data::{FeatureConfig, FeatureEncoder};

/// What one decision's input is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputKind {
    /// A fixed-size `u8` tensor of `bytes` bytes.
    Tensor { bytes: usize },
    /// The seat's observations since its previous decision ([`RawBatch`]).
    Raw,
}

/// A per-seat input encoder, fed only that seat's own observations.
pub trait SeatEncoder: Send {
    /// Short description, e.g. `"planes:v2:belief_states=20000"`, `"raw"`.
    fn describe(&self) -> String;
    fn kind(&self) -> InputKind;
    /// A new episode as `color`.
    fn reset(&mut self, color: Color);
    /// The next observation of the seat's own stream.
    fn observe(&mut self, obs: &Observation);
    /// The seat has acted on its current decision.
    fn decided(&mut self) {}
    /// [`InputKind::Tensor`] encoders: the current decision's input
    /// (`out.len() == bytes`). Pure: may be called repeatedly.
    fn write_tensor(&self, _scratch: &mut Vec<f32>, _out: &mut [u8]) {}
    /// [`InputKind::Raw`] encoders: the observations since the seat's
    /// previous decision, oldest first.
    fn new_observations(&self) -> &[Observation] {
        &[]
    }
}

/// The `fow-data` [`FeatureEncoder`] planes, quantised as in the imitation
/// data (`round(255·v)`), `num_planes × 64` bytes per decision.
pub struct PlanesEncoder {
    enc: FeatureEncoder,
}

impl PlanesEncoder {
    pub fn new(color: Color, features: &FeatureConfig) -> PlanesEncoder {
        PlanesEncoder {
            enc: FeatureEncoder::with_config(color, features),
        }
    }
}

impl SeatEncoder for PlanesEncoder {
    fn describe(&self) -> String {
        format!("planes:{}", self.enc.config().describe())
    }
    fn kind(&self) -> InputKind {
        InputKind::Tensor {
            bytes: self.enc.num_planes() * 64,
        }
    }
    fn reset(&mut self, color: Color) {
        self.enc.reset(color);
    }
    fn observe(&mut self, obs: &Observation) {
        self.enc.observe(obs);
    }
    fn write_tensor(&self, scratch: &mut Vec<f32>, out: &mut [u8]) {
        self.enc.write_planes_u8(scratch, out);
    }
}

/// The raw stream: every observation since the seat's previous decision
/// (at a learner decision after its own move: the observation right after
/// that move, then the one after the opponent's reply; at the first
/// decision of an episode: the start observation, plus the one after
/// White's first move when the seat is Black).
#[derive(Default)]
pub struct RawEncoder {
    since: Vec<Observation>,
}

impl SeatEncoder for RawEncoder {
    fn describe(&self) -> String {
        "raw".to_string()
    }
    fn kind(&self) -> InputKind {
        InputKind::Raw
    }
    fn reset(&mut self, _color: Color) {
        self.since.clear();
    }
    fn observe(&mut self, obs: &Observation) {
        self.since.push(obs.clone());
    }
    fn decided(&mut self) {
        self.since.clear();
    }
    fn new_observations(&self) -> &[Observation] {
        &self.since
    }
}

/// Builds a custom encoder for a colour.
pub type EncoderFactory = Arc<dyn Fn(Color) -> Box<dyn SeatEncoder> + Send + Sync>;

/// The per-seat input of a [`crate::VecEnv`] (both seats use the same).
#[derive(Clone)]
pub enum ObsEncoding {
    /// [`PlanesEncoder`] with this feature set (v2 default, v1 selectable).
    Planes(FeatureConfig),
    /// [`RawEncoder`]: observation streams as a [`RawBatch`].
    Raw,
    /// Any other encoder (e.g. a token encoder for a sequence model).
    Custom { name: String, make: EncoderFactory },
}

impl Default for ObsEncoding {
    fn default() -> Self {
        ObsEncoding::Planes(FeatureConfig::default())
    }
}

impl std::fmt::Debug for ObsEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.describe())
    }
}

impl ObsEncoding {
    pub fn build(&self, color: Color) -> Box<dyn SeatEncoder> {
        match self {
            ObsEncoding::Planes(f) => Box::new(PlanesEncoder::new(color, f)),
            ObsEncoding::Raw => Box::new(RawEncoder::default()),
            ObsEncoding::Custom { make, .. } => make(color),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            ObsEncoding::Planes(f) => format!("planes:{}", f.describe()),
            ObsEncoding::Raw => "raw".to_string(),
            ObsEncoding::Custom { name, .. } => format!("custom:{name}"),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            ObsEncoding::Planes(f) => f.validate(),
            _ => Ok(()),
        }
    }

    pub fn kind(&self) -> InputKind {
        match self {
            ObsEncoding::Planes(f) => InputKind::Tensor {
                bytes: f.num_planes() * 64,
            },
            ObsEncoding::Raw => InputKind::Raw,
            ObsEncoding::Custom { make, .. } => make(Color::White).kind(),
        }
    }

    /// The feature set, for [`ObsEncoding::Planes`].
    pub fn features(&self) -> Option<FeatureConfig> {
        match self {
            ObsEncoding::Planes(f) => Some(*f),
            _ => None,
        }
    }
}

/// "No square / no move / no promotion" in [`RawBatch`] `u8` fields.
pub const RAW_NONE: u8 = 255;

/// Observations as a struct of arrays, grouped in rows (one row per
/// decision: `offsets[r]..offsets[r + 1]`). Squares are absolute
/// (`a1 = 0 … h8 = 63`), bitboards as in [`Observation`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct RawBatch {
    /// `rows + 1` offsets into the per-observation arrays.
    pub offsets: Vec<i64>,
    pub observer: Vec<u8>,
    pub side_to_move: Vec<u8>,
    pub ply: Vec<u64>,
    pub visible: Vec<u64>,
    /// 6 per observation: own P, N, B, R, Q, K.
    pub own: Vec<u64>,
    /// 6 per observation: enemy P..K on visible squares.
    pub enemy_visible: Vec<u64>,
    /// 2 per observation: [kingside, queenside] right still held (0/1).
    pub own_castling: Vec<u8>,
    /// 2 per observation: castling legal now if the observer were to move.
    pub castle_legal: Vec<u8>,
    /// En-passant destination square, or [`RAW_NONE`].
    pub ep_square: Vec<u8>,
    /// 3 per observation: `last_own_move` from, to, promotion kind
    /// (`PieceKind` index 1–4 for N, B, R, Q), each [`RAW_NONE`] if absent.
    pub last_own_move: Vec<u8>,
    /// 0 none, else [`outcome_code`] (1/2 White/Black won, 3–6 draws).
    pub outcome: Vec<u8>,
}

impl RawBatch {
    pub fn new() -> RawBatch {
        RawBatch {
            offsets: vec![0],
            ..RawBatch::default()
        }
    }

    /// Number of observations.
    pub fn len(&self) -> usize {
        self.ply.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ply.is_empty()
    }

    /// Number of rows (decisions).
    pub fn rows(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn push(&mut self, o: &Observation) {
        self.observer.push(o.observer.index() as u8);
        self.side_to_move.push(o.side_to_move.index() as u8);
        self.ply.push(o.ply as u64);
        self.visible.push(o.visible);
        self.own.extend_from_slice(&o.own);
        self.enemy_visible.extend_from_slice(&o.enemy_visible);
        self.own_castling.extend(o.own_castling.iter().map(|&b| b as u8));
        self.castle_legal.extend(o.castle_legal.iter().map(|&b| b as u8));
        self.ep_square.push(o.ep_square.unwrap_or(RAW_NONE));
        match o.last_own_move {
            Some(m) => self.last_own_move.extend_from_slice(&[
                m.from,
                m.to,
                m.promo.map_or(RAW_NONE, |k| k.index() as u8),
            ]),
            None => self.last_own_move.extend_from_slice(&[RAW_NONE; 3]),
        }
        self.outcome.push(o.outcome.map_or(0, outcome_code));
    }

    /// Closes the current row.
    pub fn end_row(&mut self) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.offsets.push(self.len() as i64);
    }

    /// Appends one row holding `obs`.
    pub fn push_row(&mut self, obs: &[Observation]) {
        for o in obs {
            self.push(o);
        }
        self.end_row();
    }

    /// Observation `i` decoded back (inverse of [`RawBatch::push`]).
    pub fn observation(&self, i: usize) -> Observation {
        let color = |x: u8| if x == 0 { Color::White } else { Color::Black };
        let sq = |x: u8| (x != RAW_NONE).then_some(x);
        let lm = &self.last_own_move[3 * i..3 * i + 3];
        let outcome = match self.outcome[i] {
            0 => None,
            1 => Some(Outcome::Win { winner: Color::White }),
            2 => Some(Outcome::Win { winner: Color::Black }),
            c => Some(Outcome::Draw(match c {
                3 => fow_core::DrawReason::FiftyMove,
                4 => fow_core::DrawReason::Repetition,
                5 => fow_core::DrawReason::NoLegalMoves,
                _ => fow_core::DrawReason::MaxPlies,
            })),
        };
        let mut own = [0u64; 6];
        own.copy_from_slice(&self.own[6 * i..6 * i + 6]);
        let mut enemy = [0u64; 6];
        enemy.copy_from_slice(&self.enemy_visible[6 * i..6 * i + 6]);
        Observation {
            observer: color(self.observer[i]),
            side_to_move: color(self.side_to_move[i]),
            ply: self.ply[i] as u32,
            visible: self.visible[i],
            own,
            enemy_visible: enemy,
            own_castling: [self.own_castling[2 * i] != 0, self.own_castling[2 * i + 1] != 0],
            castle_legal: [self.castle_legal[2 * i] != 0, self.castle_legal[2 * i + 1] != 0],
            ep_square: sq(self.ep_square[i]),
            last_own_move: sq(lm[0]).map(|from| Move {
                from,
                to: lm[1],
                promo: sq(lm[2]).map(|k| PieceKind::from_index(k as usize)),
            }),
            outcome,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::rng::Rng;
    use fow_core::Game;

    #[test]
    fn raw_batch_round_trips_observations() {
        let mut rng = Rng::new(3);
        let mut b = RawBatch::new();
        let mut want = Vec::new();
        for _ in 0..20 {
            let mut g = Game::new().with_max_plies(200);
            while !g.is_over() {
                let ms = g.legal_moves();
                g.push(ms[rng.below(ms.len())]).unwrap();
                for c in Color::ALL {
                    let o = g.observation(c);
                    b.push(&o);
                    want.push(o);
                }
                b.end_row();
            }
        }
        assert_eq!(b.len(), want.len());
        assert_eq!(b.rows() * 2, want.len());
        assert!(want.iter().any(|o| o.last_own_move.is_some_and(|m| m.promo.is_some())));
        assert!(want.iter().any(|o| o.ep_square.is_some()));
        assert!(want.iter().any(|o| o.outcome.is_some()));
        for (i, o) in want.iter().enumerate() {
            assert_eq!(&b.observation(i), o, "observation {i}");
        }
    }
}
