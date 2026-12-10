//! NN input features computed from one player's observation stream
//! ([`FeatureEncoder`], version [`FEATURES_VERSION`]).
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
//! the rationale):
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
//! **Extension hook (v2).** Extra planes — e.g. per-square marginals of the
//! enemy piece kinds from a belief tracker — are added with
//! [`FeatureEncoder::with_extra`] and an [`ExtraPlanes`] provider. They are
//! appended after the v1 planes; the provider sees the same observation
//! stream and nothing else. A feature set with extra planes must use a new
//! version id (see [`FeatureEncoder::version_id`]).

use fow_core::bitboard::squares_of;
use fow_core::encode::{observation_planes, orient};
use fow_core::{Bitboard, Color, Observation, PieceKind, NUM_PLANES};
use fow_engine::memory::ObsMemory;

/// Version of the v1 feature set. Bump on any change of the planes.
pub const FEATURES_VERSION: u32 = 1;
/// Number of v1 planes.
pub const NUM_FEATURE_PLANES: usize = 32;
/// Per-opponent-move decay of remembered pieces and of square staleness.
pub const DECAY: f64 = 0.9;
/// Normaliser of the ply plane.
pub const PLY_NORM: f32 = 300.0;

/// Plane indices of the v1 feature set.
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
}

/// Short names of the v1 planes (for logs, docs and metadata).
pub const PLANE_NAMES: [&str; NUM_FEATURE_PLANES] = [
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

/// Optional extra planes appended after the v1 planes (the v2 hook).
///
/// A provider receives exactly the observation stream the encoder receives
/// and must be a pure function of it (DESIGN.md §5). Intended use: a belief
/// tracker writing per-square marginals `P(enemy kind k on sq)` for the six
/// kinds (6 planes), or its entropy / size.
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
    extra: Option<Box<dyn ExtraPlanes>>,
}

const NEVER: u32 = u32::MAX;

impl FeatureEncoder {
    /// A v1 encoder for `color`.
    pub fn new(color: Color) -> FeatureEncoder {
        FeatureEncoder {
            color,
            mem: ObsMemory::new(color),
            post_move_visible: 0,
            lost_last: 0,
            last_visible: [NEVER; 64],
            extra: None,
        }
    }

    /// Appends the planes of `extra` after the v1 planes.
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
        if let Some(e) = self.extra.as_mut() {
            e.reset(color);
        }
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// Total number of planes (v1 + extra).
    pub fn num_planes(&self) -> usize {
        NUM_FEATURE_PLANES + self.extra.as_ref().map_or(0, |e| e.num_planes())
    }

    /// `"v1"`, or `"v1+<extra id>"` with an extra-plane provider.
    pub fn version_id(&self) -> String {
        match &self.extra {
            None => format!("v{FEATURES_VERSION}"),
            Some(e) => format!("v{FEATURES_VERSION}+{}", e.id()),
        }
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
        let (base, extra) = out.split_at_mut(NUM_FEATURE_PLANES * 64);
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

    #[test]
    fn values_in_unit_range_and_reset() {
        let mut rng = Rng::new(5);
        for _ in 0..20 {
            let mut g = Game::new().with_max_plies(400);
            let mut enc = [FeatureEncoder::new(Color::White), FeatureEncoder::new(Color::Black)];
            for c in Color::ALL {
                enc[c.index()].observe(&g.observation(c));
            }
            while !g.is_over() {
                let ms = g.legal_moves();
                g.push(ms[rng.below(ms.len())]).unwrap();
                for c in Color::ALL {
                    let o = g.observation(c);
                    enc[c.index()].observe(&o);
                    let p = enc[c.index()].planes();
                    assert!(p.iter().all(|&x| (0.0..=1.0).contains(&x)));
                    assert_eq!(&p[..NUM_PLANES * 64], &observation_planes_vec(&o)[..]);
                }
            }
            let mut e = FeatureEncoder::new(Color::White);
            e.reset(Color::Black);
            assert!(e.planes().iter().all(|&x| x == 0.0));
        }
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
        let mut e = FeatureEncoder::new(Color::White).with_extra(Box::new(Constant));
        assert_eq!(e.num_planes(), NUM_FEATURE_PLANES + 2);
        assert_eq!(e.version_id(), "v1+const-2");
        e.observe(&g.observation(Color::White));
        let p = e.planes();
        assert!(p[NUM_FEATURE_PLANES * 64..].iter().all(|&x| x == 0.25));
        let mut q = vec![0u8; p.len()];
        e.write_planes_u8(&mut Vec::new(), &mut q);
        assert_eq!(q[NUM_FEATURE_PLANES * 64], 64);
    }
}
