//! # fow-data — NN features and imitation-learning data (DESIGN.md §6 Phase III)
//!
//! * [`features`]: [`FeatureEncoder`] — stateful, versioned NN input planes
//!   computed from one player's own observation stream (v1: 32 planes; v2,
//!   the default: v1 + 9 belief planes from [`belief_planes`];
//!   `docs/FEATURES.md`). The same code runs at data-generation time and at
//!   play time (the Python bindings expose it as `fogchess.FeatureEncoder`),
//!   so there is no train/serve skew.
//! * [`belief_planes`]: [`BeliefPlanes`] — the v2 provider: a
//!   `fow_belief::Belief` on the player's own observations, its per-square
//!   marginals, log-size and status.
//! * [`tokens`]: [`Tokenizer`] — token format v1 for sequence models: one
//!   player's raw observation stream as square-change tokens plus one step
//!   token per ply (no engine-derived inputs), its exact inverse
//!   [`Detokenizer`], and [`replay_game`] (both players' token streams and
//!   the training labels of a game rebuilt from its move list).
//! * [`datagen`]: multi-threaded, deterministic engine-vs-engine game
//!   generation recording every decision of both players (features,
//!   teacher policy over the legal actions, action, outcome, hidden-board
//!   label).
//!
//! Information isolation: network inputs come only from a player's own
//! observations; the referee's true board appears only as a training label
//! (`Records::hidden_label`).

pub mod belief_planes;
pub mod datagen;
pub mod features;
pub mod tokens;

pub use belief_planes::{BeliefPlanes, DEFAULT_BELIEF_STATES, NUM_BELIEF_PLANES};
pub use datagen::{
    default_agent_factory, generate, generate_with, AgentFactory, DatagenConfig, DatagenStats,
    EncoderFactory, Records,
};
pub use features::{
    num_planes_of, plane_names_of, ExtraPlanes, FeatureConfig, FeatureEncoder, FEATURES_VERSION,
    NUM_FEATURE_PLANES, NUM_V1_PLANES, NUM_V2_PLANES, PLANE_NAMES, SUPPORTED_VERSIONS,
    V1_PLANE_NAMES,
};
pub use tokens::{
    replay_game, ReplayedGame, Detokenizer, Token, Tokenizer, NUM_CONTENTS, TOKEN_FIELDS,
    TOKEN_FORMAT_VERSION,
};
