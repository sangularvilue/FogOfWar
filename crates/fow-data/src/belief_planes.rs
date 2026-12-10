//! The v2 belief planes: [`BeliefPlanes`], an [`ExtraPlanes`] provider that
//! runs a [`fow_belief::Belief`] on the player's **own** observation stream
//! and writes its per-square marginals.
//!
//! | plane (within the provider) | v2 plane | content |
//! |---|---|---|
//! | 0–5 | 32–37 | P(enemy pawn, knight, bishop, rook, queen, king on the square) |
//! | 6 | 38 | P(square empty) (no piece of either colour) |
//! | 7 | 39 | constant: `min(ln |P| / ln 10⁶, 1)` (log-size of the belief) |
//! | 8 | 40 | constant: belief status, 1 exact, 0.5 sampled (cap hit), 0 approximate (rebuilt) |
//!
//! All planes are in observer orientation (`plane * 64 + orient(sq)`). On
//! visible squares the marginals are 0/1; on own pieces' squares all seven
//! are 0.
//!
//! **Information isolation.** The belief is fed nothing but the
//! observations the encoder receives; its random choices (resampling when
//! the cap is hit, recovery) use a constant seed, so the planes are a pure
//! function of the observation stream and of `max_states` — identical at
//! data-generation and at play time. The tracker assumes the standard
//! initial position (from another start it degrades to the "approximate"
//! status via constraint sampling).

use std::cell::OnceCell;

use fow_belief::{Belief, BeliefConfig, BeliefStatus};
use fow_core::encode::orient;
use fow_core::{Color, Observation};

use crate::features::ExtraPlanes;

/// Number of planes written by [`BeliefPlanes`].
pub const NUM_BELIEF_PLANES: usize = 9;

/// Names of the belief planes (v2 planes 32–40).
pub const BELIEF_PLANE_NAMES: [&str; NUM_BELIEF_PLANES] = [
    "belief_pawn",
    "belief_knight",
    "belief_bishop",
    "belief_rook",
    "belief_queen",
    "belief_king",
    "belief_empty",
    "belief_log_size",
    "belief_status",
];

/// Default belief cap of the v2 features (states kept before unbiased
/// resampling to half). Chosen for data-generation throughput: a few ms per
/// opponent ply in typical engine games.
pub const DEFAULT_BELIEF_STATES: usize = 20_000;

/// Constant seed of the feature belief (resampling / recovery): the planes
/// must depend on the observation stream only, not on a game seed.
pub const BELIEF_SEED: u64 = 0xFEA7_0002_B311_EF00;

/// `ln(10⁶)`: normaliser of the log-size plane (independent of the cap).
const LOG_SIZE_NORM: f64 = 13.815_510_557_964_274;

/// Identifier of this provider in [`crate::FeatureEncoder::version_id`] style
/// metadata.
pub const BELIEF_PLANES_ID: &str = "belief-1";

/// The belief configuration of the v2 features with cap `max_states`:
/// constant seed, the fitted opponent prior of the E4/E5 engines
/// (`fow_agents::presets::fitted`), no replays (straight to constraint
/// sampling when a sampled belief loses every state).
pub fn feature_belief_config(max_states: usize) -> BeliefConfig {
    BeliefConfig {
        max_states: max_states.max(2),
        seed: BELIEF_SEED,
        prior: fow_agents::presets::fitted(),
        replay_attempts: 0,
        max_total_replays: 0,
        ..BeliefConfig::default()
    }
}

/// Belief-marginal planes from the player's own observation stream (see the
/// module docs).
pub struct BeliefPlanes {
    color: Color,
    cfg: BeliefConfig,
    belief: Belief,
    /// Planes of the current belief, computed on the first `write_planes`
    /// after an observation (decision points only).
    cache: OnceCell<Vec<f32>>,
}

impl BeliefPlanes {
    /// A provider whose belief keeps at most `max_states` positions.
    pub fn new(max_states: usize) -> BeliefPlanes {
        let cfg = feature_belief_config(max_states);
        BeliefPlanes {
            color: Color::White,
            belief: Belief::new(Color::White, cfg.clone()),
            cfg,
            cache: OnceCell::new(),
        }
    }

    /// The belief cap.
    pub fn max_states(&self) -> usize {
        self.cfg.max_states
    }

    /// The tracker (for diagnostics; e.g. its size and status).
    pub fn belief(&self) -> &Belief {
        &self.belief
    }

    fn compute(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; NUM_BELIEF_PLANES * 64];
        let m = self.belief.marginals();
        let c = self.color;
        for sq in 0..64u8 {
            let i = orient(sq, c) as usize;
            for k in 0..6 {
                out[k * 64 + i] = (m.piece[k][sq as usize] as f32).clamp(0.0, 1.0);
            }
            out[6 * 64 + i] = (m.empty[sq as usize] as f32).clamp(0.0, 1.0);
        }
        let n = self.belief.len().max(1) as f64;
        let log_size = (n.ln() / LOG_SIZE_NORM).clamp(0.0, 1.0) as f32;
        out[7 * 64..8 * 64].fill(log_size);
        let status = match self.belief.status() {
            BeliefStatus::Exact => 1.0,
            BeliefStatus::Sampled => 0.5,
            BeliefStatus::Approximate => 0.0,
        };
        out[8 * 64..9 * 64].fill(status);
        out
    }
}

impl ExtraPlanes for BeliefPlanes {
    fn id(&self) -> String {
        BELIEF_PLANES_ID.to_string()
    }

    fn num_planes(&self) -> usize {
        NUM_BELIEF_PLANES
    }

    fn reset(&mut self, color: Color) {
        self.color = color;
        self.belief = Belief::new(color, self.cfg.clone());
        self.cache = OnceCell::new();
    }

    fn observe(&mut self, obs: &Observation) {
        // The final observation is not tracked: no decision follows it.
        if obs.outcome.is_none() {
            self.belief.update(obs);
        }
        self.cache = OnceCell::new();
    }

    fn write_planes(&self, out: &mut [f32]) {
        out.copy_from_slice(self.cache.get_or_init(|| self.compute()));
    }
}

impl std::fmt::Debug for BeliefPlanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BeliefPlanes")
            .field("max_states", &self.cfg.max_states)
            .field("belief", &self.belief)
            .finish()
    }
}
