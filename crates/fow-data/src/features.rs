//! NN input features computed from one player's observation stream
//! ([`FeatureEncoder`]; versions 1 and 2, default [`FEATURES_VERSION`] = 2).
//!
//! **Information isolation.** The encoder is fed nothing but the player's own
//! [`Observation`]s, in order (the start observation and one after every
//! ply). Its output is a pure function of that stream, so the same Rust code
//! produces bit-identical planes at data-generation time (`datagen`) and at
//! play time (Python `fogchess.FeatureEncoder` → `NNAgent`). The true hidden
//! board appears only in the training *labels* written by `datagen`.
//!
//! Layout: `num_planes() × 64` floats in `[0, 1]`, plane-major, index
//! `plane * 64 + sq'` with `sq' = orient(sq, observer)` — the orientation of
//! [`fow_core::encode`] (rank 0 = the observer's back rank, files never
//! mirrored). The v1 planes ([`plane`] has the indices, `docs/FEATURES.md`
//! the rationale) — v2 = these 32 planes followed by the 9 belief planes of
//! [`crate::belief_planes`] (planes 32–40):
//!
//! | planes | content |
//! |---|---|
//! | 0–15 | current observation, exactly [`fow_core::encode::observation_planes`] |
//! | 16–21 | remembered enemy P,N,B,R,Q,K on currently **fogged** squares, value `DECAY^age` |
//! | 22 | visible mask of the observation right after our own last move (0 before our first move) |
//! | 23 | squares where we lost a piece on the most recent opponent ply |
//! | 24–28 | constant: enemy P,N,B,R,Q of the initial set not yet captured by us, `max(initial − captured, 0) / initial` |
//! | 29 | constant: `min(ply / 300, 1)` |
//! | 30 | constant: upper bound on enemy pawns that may have promoted, `/ 8` |
//! | 31 | staleness of fogged squares: `DECAY^age` since the square was last visible (0 if never) |
//! | 32–40 | **v2 only**: belief marginals P(enemy P..K / empty on sq), belief log-size, belief status ([`crate::belief_planes`]) |
//!
//! `age` is measured in opponent moves: `(ply_now − ply_then + 1) / 2`
//! (integer division), i.e. how many times the opponent has moved since.
//! From the standard initial position the whole board counts as seen at
//! ply 0 (rules knowledge, as in [`ObsMemory`]).
//!
//! The upper bound on enemy pieces of kind `k ≠ pawn` is
//! `planes[24+k] · initial_k + planes[30] · 8`; for pawns it is
//! `planes[24] · 8`.
//!
//! **Versions.** [`FeatureConfig`] selects the version (and, for v2, the
//! belief cap); [`FeatureEncoder::new`] builds the default (v2 with
//! [`DEFAULT_BELIEF_STATES`]), [`FeatureEncoder::v1`] the 32-plane set.
//! The first 32 planes of v2 are exactly v1, so a v1 network can be trained
//! on v2 data by slicing.
//!
//! **Extension hook.** Extra planes are added with
//! [`FeatureEncoder::with_extra`] and an [`ExtraPlanes`] provider (the v2
//! belief planes are the built-in one: [`BeliefPlanes`]). They are appended
//! after the planes of the version; the provider sees the same observation
//! stream and nothing else. A feature set with extra planes has its own
//! version id (see [`FeatureEncoder::version_id`]).

use fow_belief::Belief;
use fow_core::bitboard::squares_of;
use fow_core::encode::{observation_planes, orient};
use fow_core::{Bitboard, Color, Observation, PieceKind, NUM_PLANES};
use fow_engine::memory::ObsMemory;

pub use crate::belief_planes::{
    BeliefPlanes, BELIEF_PLANE_NAMES, DEFAULT_BELIEF_STATES, NUM_BELIEF_PLANES,
};

/// Latest feature-set version, the default of [`FeatureEncoder::new`] and
/// [`FeatureConfig::default`]. Bump on any change of the planes (and keep
/// the old versions selectable).
pub const FEATURES_VERSION: u32 = 2;
/// Every version this build computes.
pub const SUPPORTED_VERSIONS: [u32; 2] = [1, 2];
/// Number of v1 planes (also the first planes of v2).
pub const NUM_V1_PLANES: usize = 32;
/// Number of v2 planes: v1 + [`NUM_BELIEF_PLANES`].
pub const NUM_V2_PLANES: usize = NUM_V1_PLANES + NUM_BELIEF_PLANES;
/// Number of planes of the latest version ([`FEATURES_VERSION`]).
pub const NUM_FEATURE_PLANES: usize = NUM_V2_PLANES;
/// Per-opponent-move decay of remembered pieces and of square staleness.
pub const DECAY: f64 = 0.9;
/// Normaliser of the ply plane.
pub const PLY_NORM: f32 = 300.0;

/// Plane indices of the feature sets.
pub mod plane {
    /// 0..16: [`fow_core::encode::observation_planes`].
    pub const OBSERVATION: usize = 0;
    /// 16..22: remembered fogged enemy P,N,B,R,Q,K.
    pub const MEMORY: usize = 16;
    /// Visible mask right after our own last move.
    pub const POST_MOVE_VISIBLE: usize = 22;
    /// Squares where we lost a piece on the last opponent ply.
    pub const LOST: usize = 23;
    /// 24..29: enemy P,N,B,R,Q of the initial set not captured yet.
    pub const MATERIAL: usize = 24;
    /// Ply / 300.
    pub const PLY: usize = 29;
    /// Enemy promotion bound / 8.
    pub const PROMOTED: usize = 30;
    /// Staleness of fogged squares.
    pub const STALENESS: usize = 31;
    /// v2: 32..39 belief marginals P(enemy P,N,B,R,Q,K), P(empty).
    pub const BELIEF: usize = 32;
    /// v2: belief log-size.
    pub const BELIEF_LOG_SIZE: usize = 39;
    /// v2: belief status (1 exact, 0.5 sampled, 0 approximate).
    pub const BELIEF_STATUS: usize = 40;
}

/// Short names of the v1 planes (for logs, docs and metadata).
pub const V1_PLANE_NAMES: [&str; NUM_V1_PLANES] = [
    "own_pawn",
    "own_knight",
    "own_bishop",
    "own_rook",
    "own_queen",
    "own_king",
    "enemy_visible_pawn",
    "enemy_visible_knight",
    "enemy_visible_bishop",
    "enemy_visible_rook",
    "enemy_visible_queen",
    "enemy_visible_king",
    "visible",
    "own_castle_kingside",
    "own_castle_queenside",
    "ones",
    "remembered_pawn",
    "remembered_knight",
    "remembered_bishop",
    "remembered_rook",
    "remembered_queen",
    "remembered_king",
    "visible_after_own_move",
    "lost_last_opponent_ply",
    "enemy_pawns_not_captured",
    "enemy_knights_not_captured",
    "enemy_bishops_not_captured",
    "enemy_rooks_not_captured",
    "enemy_queens_not_captured",
    "ply",
    "enemy_promotion_bound",
    "fog_staleness",
];

/// Short names of the planes of the latest version (v2: v1 + belief).
pub const PLANE_NAMES: [&str; NUM_FEATURE_PLANES] = {
    let mut out = [""; NUM_FEATURE_PLANES];
    let mut i = 0;
    while i < NUM_V1_PLANES {
        out[i] = V1_PLANE_NAMES[i];
        i += 1;
    }
    let mut j = 0;
    while j < NUM_BELIEF_PLANES {
        out[NUM_V1_PLANES + j] = BELIEF_PLANE_NAMES[j];
        j += 1;
    }
    out
};

/// Number of planes of feature-set `version` (None if unsupported).
pub fn num_planes_of(version: u32) -> Option<usize> {
    match version {
        1 => Some(NUM_V1_PLANES),
        2 => Some(NUM_V2_PLANES),
        _ => None,
    }
}

/// Plane names of feature-set `version` (None if unsupported).
pub fn plane_names_of(version: u32) -> Option<&'static [&'static str]> {
    match version {
        1 => Some(&V1_PLANE_NAMES),
        2 => Some(&PLANE_NAMES),
        _ => None,
    }
}

/// Which feature set an encoder computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatureConfig {
    /// Feature-set version ([`SUPPORTED_VERSIONS`]).
    pub version: u32,
    /// v2: cap of the feature belief ([`BeliefPlanes`]); ignored by v1.
    /// Part of the feature definition: serve a network with the cap it was
    /// trained with (checkpoints record it).
    pub belief_states: usize,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        FeatureConfig {
            version: FEATURES_VERSION,
            belief_states: DEFAULT_BELIEF_STATES,
        }
    }
}

impl FeatureConfig {
    /// The 32-plane v1 set.
    pub fn v1() -> FeatureConfig {
        FeatureConfig {
            version: 1,
            belief_states: DEFAULT_BELIEF_STATES,
        }
    }

    /// The 41-plane v2 set with belief cap `belief_states`.
    pub fn v2(belief_states: usize) -> FeatureConfig {
        FeatureConfig {
            version: 2,
            belief_states,
        }
    }

    /// `version` (None = latest) and `belief_states` (None = default),
    /// validated.
    pub fn new(version: Option<u32>, belief_states: Option<usize>) -> Result<FeatureConfig, String> {
        let c = FeatureConfig {
            version: version.unwrap_or(FEATURES_VERSION),
            belief_states: belief_states.unwrap_or(DEFAULT_BELIEF_STATES),
        };
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !SUPPORTED_VERSIONS.contains(&self.version) {
            return Err(format!(
                "unsupported feature version {} (supported: {SUPPORTED_VERSIONS:?})",
                self.version
            ));
        }
        if self.version >= 2 && self.belief_states < 2 {
            return Err(format!("belief_states must be at least 2, got {}", self.belief_states));
        }
        Ok(())
    }

    /// Planes of this set (without user extras).
    pub fn num_planes(&self) -> usize {
        num_planes_of(self.version).expect("supported version")
    }

    /// The belief cap if the set has belief planes.
    pub fn belief_cap(&self) -> Option<usize> {
        (self.version >= 2).then_some(self.belief_states)
    }

    /// `"v1"` or `"v2:belief_states=N"`.
    pub fn describe(&self) -> String {
        match self.belief_cap() {
            None => format!("v{}", self.version),
            Some(n) => format!("v{}:belief_states={n}", self.version),
        }
    }
}

const INITIAL_COUNT: [u32; 5] = [8, 2, 2, 2, 1];
const MAX_AGE: usize = 255;

/// `DECAY^k` for `k = 0..=255`, computed with IEEE f64 multiplications in
/// a const context (identical on every platform).
const DECAY_TABLE: [f32; MAX_AGE + 1] = {
    let mut t = [0f32; MAX_AGE + 1];
    let mut x = 1.0f64;
    let mut i = 0;
    while i <= MAX_AGE {
        t[i] = x as f32;
        x *= DECAY;
        i += 1;
    }
    t
};

/// `DECAY^age`, `age` in opponent moves.
#[inline]
pub fn decay(age: u32) -> f32 {
    DECAY_TABLE[(age as usize).min(MAX_AGE)]
}

/// Opponent moves between plies `then` and `now`: `ceil((now − then) / 2)`.
#[inline]
pub fn turns_since(now: u32, then: u32) -> u32 {
    now.saturating_sub(then).div_ceil(2)
}

/// Quantises a feature value for storage: `round(v · 255)` (half away from
/// zero, i.e. `floor(v · 255 + 0.5)`), `v` clamped to `[0, 1]`. Training and
/// play both feed `q / 255` to the network.
#[inline]
pub fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Extra planes appended after the v1 planes (the extension hook; the v2
/// belief planes, [`BeliefPlanes`], are its built-in provider).
///
/// A provider receives exactly the observation stream the encoder receives
/// and must be a pure function of it (DESIGN.md §5), e.g. a belief tracker
/// writing per-square marginals `P(enemy kind k on sq)`.
pub trait ExtraPlanes: Send {
    /// Identifier included in [`FeatureEncoder::version_id`], e.g.
    /// `"belief-marginals-1"`.
    fn id(&self) -> String;
    /// Number of planes written by [`ExtraPlanes::write_planes`].
    fn num_planes(&self) -> usize;
    /// New game as `color`.
    fn reset(&mut self, color: Color);
    /// Next observation of the stream.
    fn observe(&mut self, obs: &Observation);
    /// Writes `num_planes() * 64` values in `[0, 1]`, index
    /// `plane * 64 + orient(sq, color)`.
    fn write_planes(&self, out: &mut [f32]);
}

/// Stateful feature encoder for one player (see the module docs).
pub struct FeatureEncoder {
    color: Color,
    mem: ObsMemory,
    /// Visible squares right after our own last move.
    post_move_visible: Bitboard,
    /// Squares where we lost a piece on the last opponent ply.
    lost_last: Bitboard,
    /// Ply at which each square was last visible (`u32::MAX` = never).
    last_visible: [u32; 64],
    config: FeatureConfig,
    /// v2: the built-in belief planes (planes 32–40).
    belief: Option<BeliefPlanes>,
    /// Planes added with [`FeatureEncoder::with_extra`], after the
    /// version's planes.
    extra: Option<Box<dyn ExtraPlanes>>,
}

const NEVER: u32 = u32::MAX;

impl FeatureEncoder {
    /// An encoder of the latest version ([`FeatureConfig::default`]: v2 with
    /// [`DEFAULT_BELIEF_STATES`]) for `color`.
    pub fn new(color: Color) -> FeatureEncoder {
        FeatureEncoder::with_config(color, &FeatureConfig::default())
    }

    /// A v1 (32-plane) encoder for `color`.
    pub fn v1(color: Color) -> FeatureEncoder {
        FeatureEncoder::with_config(color, &FeatureConfig::v1())
    }

    /// An encoder of the feature set `config`.
    ///
    /// Panics if `config` is invalid ([`FeatureConfig::validate`]).
    pub fn with_config(color: Color, config: &FeatureConfig) -> FeatureEncoder {
        if let Err(e) = config.validate() {
            panic!("FeatureEncoder: {e}");
        }
        let belief = config.belief_cap().map(|n| {
            let mut b = BeliefPlanes::new(n);
            b.reset(color);
            b
        });
        FeatureEncoder {
            color,
            mem: ObsMemory::new(color),
            post_move_visible: 0,
            lost_last: 0,
            last_visible: [NEVER; 64],
            config: *config,
            belief,
            extra: None,
        }
    }

    /// Appends the planes of `extra` after the planes of the version.
    pub fn with_extra(mut self, mut extra: Box<dyn ExtraPlanes>) -> FeatureEncoder {
        extra.reset(self.color);
        self.extra = Some(extra);
        self
    }

    /// Forgets everything; a new game as `color`.
    pub fn reset(&mut self, color: Color) {
        self.color = color;
        self.mem.reset(color);
        self.post_move_visible = 0;
        self.lost_last = 0;
        self.last_visible = [NEVER; 64];
        if let Some(b) = self.belief.as_mut() {
            b.reset(color);
        }
        if let Some(e) = self.extra.as_mut() {
            e.reset(color);
        }
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// The feature set computed.
    pub fn config(&self) -> FeatureConfig {
        self.config
    }

    /// Feature-set version (1 or 2).
    pub fn version(&self) -> u32 {
        self.config.version
    }

    /// Total number of planes (version + extra).
    pub fn num_planes(&self) -> usize {
        self.config.num_planes() + self.extra.as_ref().map_or(0, |e| e.num_planes())
    }

    /// `"v1"` / `"v2"`, or `"v<n>+<extra id>"` with an extra-plane provider.
    pub fn version_id(&self) -> String {
        let v = self.config.version;
        match &self.extra {
            None => format!("v{v}"),
            Some(e) => format!("v{v}+{}", e.id()),
        }
    }

    /// v2: the feature belief (None for v1).
    pub fn belief(&self) -> Option<&Belief> {
        self.belief.as_ref().map(|b| b.belief())
    }

    /// The observation-history tracker behind planes 16–30.
    pub fn memory(&self) -> &ObsMemory {
        &self.mem
    }

    /// The latest observation.
    pub fn current(&self) -> Option<&Observation> {
        self.mem.current()
    }

    /// Processes the next observation of the stream (every observation, in
    /// order: the start one and one after every ply).
    ///
    /// Panics if `obs` belongs to the other player (a caller bug that would
    /// leak information).
    pub fn observe(&mut self, obs: &Observation) {
        assert_eq!(
            obs.observer, self.color,
            "FeatureEncoder for {} fed an observation of {}",
            self.color, obs.observer
        );
        let first = self.mem.current().is_none();
        let prev_ply = self.mem.current().map(|o| o.ply);
        self.mem.update(obs);
        if first && self.mem.standard_start() {
            // From the standard start the whole board is known at ply 0.
            self.last_visible = [obs.ply; 64];
        }
        for sq in squares_of(obs.visible) {
            self.last_visible[sq as usize] = obs.ply;
        }
        if obs.last_own_move.is_some() {
            self.post_move_visible = obs.visible;
        } else if prev_ply.is_some_and(|p| obs.ply > p) {
            // An opponent ply: what did we lose on it?
            self.lost_last = self
                .mem
                .lost()
                .iter()
                .rev()
                .take_while(|c| c.ply == obs.ply)
                .fold(0, |a, c| a | (1u64 << c.square));
        }
        if let Some(b) = self.belief.as_mut() {
            b.observe(obs);
        }
        if let Some(e) = self.extra.as_mut() {
            e.observe(obs);
        }
    }

    /// Writes the planes into `out` (length `num_planes() * 64`). All zero
    /// before the first observation.
    pub fn write_planes(&self, out: &mut [f32]) {
        assert_eq!(
            out.len(),
            self.num_planes() * 64,
            "FeatureEncoder::write_planes: wrong buffer length"
        );
        let Some(obs) = self.mem.current() else {
            out.fill(0.0);
            return;
        };
        let (base, rest) = out.split_at_mut(NUM_V1_PLANES * 64);
        observation_planes(obs, &mut base[..NUM_PLANES * 64]);
        base[NUM_PLANES * 64..].fill(0.0);
        let c = self.color;
        let now = obs.ply;
        let idx = |p: usize, sq: u8| p * 64 + orient(sq, c) as usize;

        for (sq, s) in self.mem.remembered_hidden() {
            base[idx(plane::MEMORY + s.kind.index(), sq)] = decay(turns_since(now, s.ply));
        }
        for sq in squares_of(self.post_move_visible) {
            base[idx(plane::POST_MOVE_VISIBLE, sq)] = 1.0;
        }
        for sq in squares_of(self.lost_last) {
            base[idx(plane::LOST, sq)] = 1.0;
        }
        let mut fill = |p: usize, v: f32| base[p * 64..(p + 1) * 64].fill(v);
        for (i, &init) in INITIAL_COUNT.iter().enumerate() {
            let left = init.saturating_sub(self.mem.captured_count(PieceKind::from_index(i)));
            fill(plane::MATERIAL + i, left as f32 / init as f32);
        }
        fill(plane::PLY, (now as f32 / PLY_NORM).min(1.0));
        fill(
            plane::PROMOTED,
            (self.mem.enemy_max_promoted() as f32 / 8.0).min(1.0),
        );
        for sq in squares_of(!obs.visible) {
            let seen = self.last_visible[sq as usize];
            if seen != NEVER {
                base[idx(plane::STALENESS, sq)] = decay(turns_since(now, seen));
            }
        }
        let (belief, extra) = rest.split_at_mut((self.config.num_planes() - NUM_V1_PLANES) * 64);
        if let Some(b) = self.belief.as_ref() {
            b.write_planes(belief);
        }
        if let Some(e) = self.extra.as_ref() {
            e.write_planes(extra);
        }
    }

    /// The planes as a fresh vector (`num_planes() * 64` floats).
    pub fn planes(&self) -> Vec<f32> {
        let mut v = vec![0.0; self.num_planes() * 64];
        self.write_planes(&mut v);
        v
    }

    /// The planes quantised for storage ([`quantize`]); the network sees
    /// `q / 255` both in training and at play time.
    pub fn write_planes_u8(&self, scratch: &mut Vec<f32>, out: &mut [u8]) {
        scratch.resize(self.num_planes() * 64, 0.0);
        self.write_planes(scratch);
        assert_eq!(out.len(), scratch.len(), "write_planes_u8: wrong buffer length");
        for (o, &v) in out.iter_mut().zip(scratch.iter()) {
            *o = quantize(v);
        }
    }
}

impl std::fmt::Debug for FeatureEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureEncoder")
            .field("version", &self.version_id())
            .field("config", &self.config.describe())
            .field("color", &self.color)
            .field("ply", &self.mem.ply())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::bitboard::bb;
    use fow_core::encode::observation_planes_vec;
    use fow_core::rng::Rng;
    use fow_core::types::squares::*;
    use fow_core::{Game, Move};

    fn at(p: &[f32], plane: usize, sq: u8, c: Color) -> f32 {
        p[plane * 64 + orient(sq, c) as usize]
    }

    fn play(moves: &[&str], who: Color) -> (Game, FeatureEncoder) {
        let mut g = Game::new();
        let mut e = FeatureEncoder::new(who);
        e.observe(&g.observation(who));
        for m in moves {
            g.push(Move::from_uci(m).unwrap()).unwrap();
            e.observe(&g.observation(who));
        }
        (g, e)
    }

    #[test]
    fn table_and_ages() {
        assert_eq!(decay(0), 1.0);
        assert!((decay(1) - 0.9).abs() < 1e-7);
        assert!((decay(10) - 0.9f32.powi(10)).abs() < 1e-6);
        assert_eq!(decay(10_000), DECAY_TABLE[MAX_AGE]);
        assert_eq!(turns_since(10, 10), 0);
        assert_eq!(turns_since(10, 9), 1);
        assert_eq!(turns_since(10, 8), 1);
        assert_eq!(turns_since(10, 7), 2);
        assert_eq!(quantize(1.0), 255);
        assert_eq!(quantize(0.0), 0);
        assert_eq!(quantize(0.5), 128);
        assert_eq!(PLANE_NAMES.len(), NUM_FEATURE_PLANES);
    }

    #[test]
    fn start_position_planes() {
        for c in Color::ALL {
            let (g, e) = play(&[], c);
            let p = e.planes();
            assert_eq!(p.len(), NUM_FEATURE_PLANES * 64);
            assert_eq!(&p[..NUM_PLANES * 64], &observation_planes_vec(&g.observation(c))[..]);
            // The enemy setup is remembered (rules knowledge, age 0); e.g. the
            // enemy king on its home square, on the far rank from our view.
            let ek = match c {
                Color::White => E8,
                Color::Black => E1,
            };
            assert_eq!(at(&p, plane::MEMORY + 5, ek, c), 1.0);
            assert_eq!(p[(plane::MEMORY + 5) * 64 + 7 * 8 + 4], 1.0);
            assert_eq!(p[plane::MEMORY * 64..(plane::MEMORY + 6) * 64].iter().sum::<f32>(), 16.0);
            // Nothing lost, no own move yet, full material, ply 0.
            assert!(p[plane::POST_MOVE_VISIBLE * 64..(plane::LOST + 1) * 64]
                .iter()
                .all(|&x| x == 0.0));
            for k in 0..5 {
                assert!(p[(plane::MATERIAL + k) * 64..(plane::MATERIAL + k + 1) * 64]
                    .iter()
                    .all(|&x| x == 1.0));
            }
            assert_eq!(p[plane::PLY * 64], 0.0);
            assert_eq!(p[plane::PROMOTED * 64], 0.0);
            // The whole board is known at ply 0: fogged squares have staleness 1.
            let fog = !g.observation(c).visible;
            for sq in 0..64u8 {
                let s = at(&p, plane::STALENESS, sq, c);
                assert_eq!(s, if fog & bb(sq) != 0 { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn memory_decay_post_move_and_losses() {
        // 1.e4 d5 2.exd5 Qxd5: White captured a pawn, then lost its pawn on d5.
        let (g, e) = play(&["e2e4", "d7d5", "e4d5", "d8d5"], Color::White);
        let obs = g.observation(Color::White);
        let p = e.planes();
        assert_eq!(at(&p, plane::LOST, D5, Color::White), 1.0);
        assert_eq!(p[plane::LOST * 64..(plane::LOST + 1) * 64].iter().sum::<f32>(), 1.0);
        // One enemy pawn captured: 7/8 pawns left; other kinds intact.
        assert_eq!(p[plane::MATERIAL * 64], 7.0 / 8.0);
        assert_eq!(p[(plane::MATERIAL + 4) * 64], 1.0);
        assert_eq!(p[plane::PLY * 64], 4.0 / PLY_NORM);
        // The post-move mask is the visibility right after 2.exd5.
        let mut h = Game::new();
        for m in ["e2e4", "d7d5", "e4d5"] {
            h.push(Move::from_uci(m).unwrap()).unwrap();
        }
        let after_own = h.observation(Color::White).visible;
        for sq in 0..64u8 {
            let want = if after_own & bb(sq) != 0 { 1.0 } else { 0.0 };
            assert_eq!(at(&p, plane::POST_MOVE_VISIBLE, sq, Color::White), want);
        }
        // Remembered pieces only on fogged squares, with decayed values.
        for (sq, s) in e.memory().remembered_hidden() {
            assert_eq!(obs.visible & bb(sq), 0);
            let v = at(&p, plane::MEMORY + s.kind.index(), sq, Color::White);
            assert_eq!(v, decay(turns_since(4, s.ply)));
        }
        // Visible squares carry no memory and no staleness.
        for sq in squares_of(obs.visible) {
            for k in 0..6 {
                assert_eq!(at(&p, plane::MEMORY + k, sq, Color::White), 0.0);
            }
            assert_eq!(at(&p, plane::STALENESS, sq, Color::White), 0.0);
        }
        // The loss plane persists through our own move and is replaced on
        // the next opponent ply.
        let (_, e) = play(&["e2e4", "d7d5", "e4d5", "d8d5", "b1c3"], Color::White);
        assert_eq!(at(&e.planes(), plane::LOST, D5, Color::White), 1.0);
        let (_, e) = play(&["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"], Color::White);
        assert!(e.planes()[plane::LOST * 64..(plane::LOST + 1) * 64].iter().all(|&x| x == 0.0));
    }

    /// Random games, both players: planes in [0, 1], planes 0-15 equal the
    /// observation planes, and (v2) planes 0-31 equal the v1 planes.
    fn random_games(games: usize, max_plies: u32, config: &FeatureConfig, seed: u64) {
        let mut rng = Rng::new(seed);
        for _ in 0..games {
            let mut g = Game::new().with_max_plies(max_plies);
            let mut enc = [
                FeatureEncoder::with_config(Color::White, config),
                FeatureEncoder::with_config(Color::Black, config),
            ];
            let mut v1 = [FeatureEncoder::v1(Color::White), FeatureEncoder::v1(Color::Black)];
            for c in Color::ALL {
                enc[c.index()].observe(&g.observation(c));
                v1[c.index()].observe(&g.observation(c));
            }
            while !g.is_over() {
                let ms = g.legal_moves();
                g.push(ms[rng.below(ms.len())]).unwrap();
                for c in Color::ALL {
                    let o = g.observation(c);
                    enc[c.index()].observe(&o);
                    v1[c.index()].observe(&o);
                    if !o.is_my_turn() || o.outcome.is_some() {
                        continue;
                    }
                    let p = enc[c.index()].planes();
                    assert_eq!(p.len(), config.num_planes() * 64);
                    assert!(p.iter().all(|&x| (0.0..=1.0).contains(&x)));
                    assert_eq!(&p[..NUM_PLANES * 64], &observation_planes_vec(&o)[..]);
                    assert_eq!(&p[..NUM_V1_PLANES * 64], &v1[c.index()].planes()[..]);
                    if config.version >= 2 {
                        check_belief_planes(&p, &o);
                    }
                }
            }
            let mut e = FeatureEncoder::with_config(Color::White, config);
            e.reset(Color::Black);
            assert!(e.planes().iter().all(|&x| x == 0.0));
        }
    }

    /// Consistency of the v2 belief planes with the observation.
    fn check_belief_planes(p: &[f32], o: &Observation) {
        let c = o.observer;
        let own = o.own.iter().fold(0u64, |a, b| a | b);
        for sq in 0..64u8 {
            let b: Vec<f32> = (0..7).map(|k| at(p, plane::BELIEF + k, sq, c)).collect();
            let total: f32 = b.iter().sum();
            if own & bb(sq) != 0 {
                assert!(total.abs() < 1e-6, "own square {sq}: {b:?}");
            } else {
                assert!((total - 1.0).abs() < 1e-4, "square {sq}: {b:?}");
            }
            if o.visible & bb(sq) != 0 && own & bb(sq) == 0 {
                // Visible: the belief knows the square exactly.
                for k in 0..6 {
                    let want = if o.enemy_visible[k] & bb(sq) != 0 { 1.0 } else { 0.0 };
                    assert!((b[k] - want).abs() < 1e-5, "visible {sq} kind {k}: {b:?}");
                }
            }
        }
        for pl in [plane::BELIEF_LOG_SIZE, plane::BELIEF_STATUS] {
            assert!(p[pl * 64..(pl + 1) * 64].iter().all(|&x| x == p[pl * 64]));
        }
        assert!([0.0, 0.5, 1.0].contains(&p[plane::BELIEF_STATUS * 64]));
    }

    #[test]
    fn values_in_unit_range_and_reset() {
        random_games(20, 400, &FeatureConfig::v1(), 5);
    }

    #[test]
    fn v2_extends_v1_with_consistent_belief_planes() {
        random_games(4, 160, &FeatureConfig::v2(2_000), 6);
    }

    #[test]
    fn versions_and_names() {
        assert_eq!(FEATURES_VERSION, 2);
        assert_eq!(NUM_V2_PLANES, 41);
        assert_eq!(PLANE_NAMES.len(), NUM_FEATURE_PLANES);
        assert_eq!(&PLANE_NAMES[..NUM_V1_PLANES], &V1_PLANE_NAMES[..]);
        assert_eq!(PLANE_NAMES[plane::BELIEF], "belief_pawn");
        assert_eq!(PLANE_NAMES[plane::BELIEF_STATUS], "belief_status");
        assert_eq!(plane_names_of(1).unwrap().len(), 32);
        assert_eq!(num_planes_of(2), Some(41));
        assert_eq!(num_planes_of(3), None);
        assert!(FeatureConfig::new(Some(3), None).is_err());
        assert!(FeatureConfig::new(Some(2), Some(1)).is_err());
        let d = FeatureConfig::default();
        assert_eq!((d.version, d.belief_states), (2, DEFAULT_BELIEF_STATES));
        assert_eq!(FeatureConfig::v2(500).describe(), "v2:belief_states=500");
        assert_eq!(FeatureConfig::v1().describe(), "v1");
        let e = FeatureEncoder::new(Color::Black);
        assert_eq!((e.version(), e.num_planes(), e.version_id()), (2, 41, "v2".to_string()));
        assert!(e.belief().is_some());
        let e = FeatureEncoder::v1(Color::Black);
        assert_eq!((e.version(), e.num_planes(), e.version_id()), (1, 32, "v1".to_string()));
        assert!(e.belief().is_none());
    }

    #[test]
    fn belief_planes_after_an_opening() {
        // 1.e4 h6: White cannot see Black's reply; the belief is exact (the
        // black replies that look the same to White) and certain about every
        // visible square.
        let (g, e) = play(&["e2e4", "h7h6"], Color::White);
        let p = e.planes();
        let b = e.belief().unwrap();
        assert!(b.len() > 1 && b.len() <= 20, "{}", b.len());
        assert_eq!(p[plane::BELIEF_STATUS * 64], 1.0);
        let want = ((b.len() as f64).ln() / 1e6f64.ln()) as f32;
        assert!((p[plane::BELIEF_LOG_SIZE * 64] - want).abs() < 1e-6);
        // The black king has not moved in any line: P(king on e8) = 1.
        assert!((at(&p, plane::BELIEF + 5, E8, Color::White) - 1.0).abs() < 1e-6);
        // The e4 pawn's square: own piece, all belief planes 0.
        for k in 0..7 {
            assert_eq!(at(&p, plane::BELIEF + k, E4, Color::White), 0.0);
        }
        check_belief_planes(&p, &g.observation(Color::White));
        // Expected number of black pawns is 8 (none can have been captured).
        let pawns: f32 = (0..64u8).map(|sq| at(&p, plane::BELIEF, sq, Color::White)).sum();
        assert!((pawns - 8.0).abs() < 1e-4, "{pawns}");
    }

    #[test]
    #[should_panic(expected = "fed an observation")]
    fn foreign_observation_panics() {
        let g = Game::new();
        FeatureEncoder::new(Color::White).observe(&g.observation(Color::Black));
    }

    struct Constant;
    impl ExtraPlanes for Constant {
        fn id(&self) -> String {
            "const-2".into()
        }
        fn num_planes(&self) -> usize {
            2
        }
        fn reset(&mut self, _: Color) {}
        fn observe(&mut self, _: &Observation) {}
        fn write_planes(&self, out: &mut [f32]) {
            out.fill(0.25);
        }
    }

    #[test]
    fn extra_planes_hook() {
        let g = Game::new();
        let mut e = FeatureEncoder::v1(Color::White).with_extra(Box::new(Constant));
        assert_eq!(e.num_planes(), NUM_V1_PLANES + 2);
        assert_eq!(e.version_id(), "v1+const-2");
        e.observe(&g.observation(Color::White));
        let p = e.planes();
        assert!(p[NUM_V1_PLANES * 64..].iter().all(|&x| x == 0.25));
        let mut q = vec![0u8; p.len()];
        e.write_planes_u8(&mut Vec::new(), &mut q);
        assert_eq!(q[NUM_V1_PLANES * 64], 64);
        // On top of v2: after the belief planes.
        let mut e = FeatureEncoder::new(Color::White).with_extra(Box::new(Constant));
        assert_eq!(e.num_planes(), NUM_V2_PLANES + 2);
        assert_eq!(e.version_id(), "v2+const-2");
        e.observe(&g.observation(Color::White));
        let p = e.planes();
        assert!(p[NUM_V2_PLANES * 64..].iter().all(|&x| x == 0.25));
        assert_eq!(p[plane::BELIEF_STATUS * 64], 1.0);
        assert_eq!(p[plane::BELIEF_LOG_SIZE * 64], 0.0);
    }
}
