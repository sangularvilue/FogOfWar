//! # fow-data — NN features and imitation-learning data (DESIGN.md §6 Phase III)
//!
//! * [`features`]: [`FeatureEncoder`] — stateful, versioned NN input planes
//!   computed from one player's own observation stream (v1: 32 planes;
//!   `docs/FEATURES.md`). The same code runs at data-generation time and at
//!   play time (the Python bindings expose it as `fogchess.FeatureEncoder`),
//!   so there is no train/serve skew.
//! * [`datagen`]: multi-threaded, deterministic engine-vs-engine game
//!   generation recording every decision of both players (features,
//!   teacher policy over the legal actions, action, outcome, hidden-board
//!   label).
//!
//! Information isolation: network inputs come only from a player's own
//! observations; the referee's true board appears only as a training label
//! (`Records::hidden_label`).

pub mod datagen;
pub mod features;

pub use datagen::{
    default_agent_factory, generate, generate_with, AgentFactory, DatagenConfig, DatagenStats,
    EncoderFactory, Records,
};
pub use features::{
    ExtraPlanes, FeatureEncoder, FEATURES_VERSION, NUM_FEATURE_PLANES, PLANE_NAMES,
};
