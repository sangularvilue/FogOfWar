//! Opponent-model presets for the belief.
//!
//! [`fitted`] holds the maximum-likelihood weights produced by
//! `cargo run --release -p fow-agents --example fit_prior` (conditional
//! logit with a uniform floor, L2-regularised, fitted on the opponent
//! decisions of engine-vs-engine games; see the example and the crate
//! README for the data and the held-out results).

use fow_belief::{FeatureWeights, MixtureComponent, MixtureSpec, PriorConfig, PriorKind};

/// `prior=fitted`: the softmax prior with fitted coefficients.
pub fn fitted() -> PriorConfig {
    PriorConfig {
        kind: PriorKind::Softmax,
        temperature: 1.0,
        epsilon: FITTED_EPSILON,
        weights: FeatureWeights::from_array(FITTED_WEIGHTS),
        ..PriorConfig::default()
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

/// `prior=refit`: [`fitted`]'s 11 features refit on newer data.
pub fn refit() -> PriorConfig {
    PriorConfig {
        kind: PriorKind::Softmax,
        temperature: 1.0,
        epsilon: REFIT_EPSILON,
        weights: FeatureWeights::from_array(REFIT_WEIGHTS),
        ..PriorConfig::default()
    }
}

/// `prior=rich`: fow-belief's [`fow_belief::RichPrior`] with fitted
/// coefficients.
pub fn rich() -> PriorConfig {
    PriorConfig::rich(RICH_WEIGHTS, RICH_EPSILON)
}

/// Refit coefficients of the 11 [`fow_belief::FEATURE_NAMES`] features.
pub const REFIT_WEIGHTS: [f64; fow_belief::NUM_FEATURES] = [
    1.508700, 4.378600, 1.305300, -0.116400, 2.108100, 3.408000, -0.381000, -0.596300, 0.267000,
    0.969200, -0.673700,
];

/// Uniform floor of [`refit`].
pub const REFIT_EPSILON: f64 = 0.10747;

/// Fitted coefficients of [`rich`] in [`fow_belief::RICH_NAMES`] order.
pub const RICH_WEIGHTS: [f64; fow_belief::NUM_RICH] = [
    1.128987, 4.492555, 1.324877, -0.165751, 1.614841, 3.045545, -0.302456, -1.141720, 0.130406,
    1.491409, -1.080088, 0.396929, 0.317790, -0.024608, -0.265014, -0.252485, 0.498306, 0.654042,
    0.096511, 0.348334, -1.000404, 1.324087, -1.267540, -0.870741, -0.695057, -1.120561, 0.062855,
    0.068321, -0.150217, -1.774475, 0.274390, -0.095248, 0.264626,
];

/// Uniform floor of [`rich`].
pub const RICH_EPSILON: f64 = 0.064625;

/// `prior=adapt`: an online-weighted mixture ([`fow_belief::MixturePrior`])
/// of the pooled [`rich`] model and models fitted on one mover family each.
/// The belief reweights the components after every opponent ply by how
/// well each explains our own observations.
pub fn adapt() -> PriorConfig {
    PriorConfig::mixture(&ADAPT)
}

/// The mixture of [`adapt`].
pub static ADAPT: MixtureSpec = MixtureSpec {
    components: &ADAPT_COMPONENTS,
    floor: ADAPT_FLOOR,
    rate: ADAPT_RATE,
};

/// Lower bound on each [`adapt`] weight after an update.
pub const ADAPT_FLOOR: f64 = 0.01;
/// Exponent on each ply's likelihood in [`adapt`].
pub const ADAPT_RATE: f64 = 1.0;

// ADAPT_COMPONENTS (generated)
/// Components of [`adapt`]: name, coefficients ([`fow_belief::RICH_NAMES`] order), ε, initial weight.
pub static ADAPT_COMPONENTS: [MixtureComponent; 7] = [
    MixtureComponent {
        name: "pooled",
        rich: [
            1.128987, 4.492555, 1.324877, -0.165751, 1.614841, 3.045545, -0.302456, -1.141720,
            0.130406, 1.491409, -1.080088, 0.396929, 0.317790, -0.024608, -0.265014, -0.252485,
            0.498306, 0.654042, 0.096511, 0.348334, -1.000404, 1.324087, -1.267540, -0.870741,
            -0.695057, -1.120561, 0.062855, 0.068321, -0.150217, -1.774475, 0.274390, -0.095248,
            0.264626,
        ],
        epsilon: 0.064625,
        weight: 0.3000,
    },
    MixtureComponent {
        name: "engines",
        rich: [
            1.102488, 4.610516, 1.691821, -0.074260, 2.277036, 4.261223, -0.373504, -1.154895,
            0.128544, 2.660018, -1.123070, 0.674372, 0.450390, -0.039761, -0.280743, -0.341709,
            0.704280, 0.658665, 0.099287, 0.312633, -0.698372, 0.789193, -1.268712, -0.891250,
            -0.544024, -1.123317, -0.146794, 0.017398, -0.273963, -2.290596, 0.345778, -0.137913,
            0.333090,
        ],
        epsilon: 0.046488,
        weight: 0.2000,
    },
    MixtureComponent {
        name: "search",
        rich: [
            1.054757, 4.957059, 1.842013, 0.026425, 2.558105, 4.253273, -0.351319, -1.469560,
            0.138441, 2.836709, -0.882545, 0.860675, 0.344788, 0.036455, -0.223556, -0.399595,
            0.522273, 0.911859, 0.124210, 0.653474, -0.428084, 0.691099, -1.030650, -0.675092,
            -0.330360, -1.042189, -0.092615, 0.016538, -0.581168, -1.800296, 0.236907, -0.105018,
            0.275921,
        ],
        epsilon: 0.042270,
        weight: 0.1000,
    },
    MixtureComponent {
        name: "issearch",
        rich: [
            0.963758, 4.630770, 2.429609, -0.239402, 2.789325, 3.876250, -0.368427, -1.450003,
            0.174048, 2.903252, -0.903891, 0.640997, 0.446898, -0.057811, -0.189213, -0.503920,
            0.440306, 0.747839, 0.147411, 0.803548, -0.566028, 1.182265, -0.950322, -0.605399,
            -0.423580, -1.255104, -0.172795, 0.003422, -0.521035, -1.746767, 0.169285, -0.122814,
            0.195714,
        ],
        epsilon: 0.034672,
        weight: 0.1000,
    },
    MixtureComponent {
        name: "bayes",
        rich: [
            1.284202, 3.313722, 0.995524, -0.100067, 1.540041, 4.415686, -0.410520, -0.952362,
            0.110280, 2.628646, -1.230954, 0.443327, 0.754050, -0.174032, -0.374909, -0.353800,
            0.917607, 0.253078, 0.049263, -0.236208, -0.766223, 0.910049, -1.493086, -0.915638,
            -0.576378, -0.803959, -0.119799, -0.024299, 0.108890, -3.296880, 0.717344, -0.271157,
            0.370323,
        ],
        epsilon: 0.063624,
        weight: 0.1000,
    },
    MixtureComponent {
        name: "nn-ppo",
        rich: [
            1.105844, 7.218511, 1.440478, -0.402590, 2.882832, 5.180783, -0.388852, -1.292098,
            0.102177, 2.104851, -1.610879, 1.124331, 0.462962, -0.219396, -0.334885, -0.050583,
            0.836079, 0.983377, 0.151728, 0.449033, -1.292182, 0.371652, -1.806290, -2.018705,
            -1.308894, -2.054484, -0.543871, 0.199416, 0.105642, -0.680576, -0.176648, -0.010997,
            0.617963,
        ],
        epsilon: 0.015132,
        weight: 0.1000,
    },
    MixtureComponent {
        name: "human",
        rich: [
            1.082008, 4.327730, 1.036712, -0.236634, 1.179168, 2.050948, -0.214695, -1.072880,
            0.126153, 1.041050, -1.054178, 0.141498, 0.141311, -0.007914, -0.223873, -0.149431,
            0.239290, 0.552877, 0.090020, 0.371120, -1.260408, 1.675531, -1.123217, -0.930968,
            -0.912730, -1.237341, 0.211602, 0.101327, -0.027952, -1.015885, 0.054901, -0.022240,
            0.173782,
        ],
        epsilon: 0.036157,
        weight: 0.1000,
    },
];
// end ADAPT_COMPONENTS
