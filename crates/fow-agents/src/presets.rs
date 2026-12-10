//! Opponent-model presets for the belief.
//!
//! [`fitted`] holds the maximum-likelihood weights produced by
//! `cargo run --release -p fow-agents --example fit_prior` (conditional
//! logit with a uniform floor, L2-regularised, fitted on the opponent
//! decisions of engine-vs-engine games; see the example and the crate
//! README for the data and the held-out results).

use fow_belief::{FeatureWeights, PriorConfig, PriorKind};

/// `prior=fitted`: the softmax prior with fitted coefficients.
pub fn fitted() -> PriorConfig {
    PriorConfig {
        kind: PriorKind::Softmax,
        temperature: 1.0,
        epsilon: FITTED_EPSILON,
        weights: FeatureWeights::from_array(FITTED_WEIGHTS),
    }
}

/// Fitted coefficients in [`fow_belief::FEATURE_NAMES`] order
/// (temperature 1: the scale is absorbed in the coefficients).
///
/// Fit (`fit_prior`, seed 2026, L2 = 1e-3): 528 engine games (guardian,
/// greedy, search, random pairings), 19 232 train / 4 821 held-out
/// decisions. Held-out move log-loss: uniform 3.111, hand-set 2.472,
/// hand-set + fitted T/ε 2.345, fitted 2.020 nats. Belief check (80 fresh
/// games): mean ln p(true state) +0.81 nats over uniform (hand-set +0.55).
pub const FITTED_WEIGHTS: [f64; fow_belief::NUM_FEATURES] = [
    3.7836,  // capture_value
    5.3544,  // king_capture
    3.1441,  // queen_promotion
    -0.0895, // underpromotion
    2.7382,  // castle
    3.2299,  // pst_delta
    -0.0985, // exposed
    0.1834,  // hanging
    0.1237,  // escape
    1.3377,  // develop
    -0.6932, // king_move
];

/// Fitted uniform floor ε.
pub const FITTED_EPSILON: f64 = 0.12009;
