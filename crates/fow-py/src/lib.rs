//! Python bindings for fogchess: the `fogchess._fogchess` extension module
//! (built with maturin; see `pyproject.toml` and `python/README.md`).
//!
//! Information isolation (DESIGN.md): playing agents get [`PyObservation`]s
//! only. The true board is reachable only through the referee
//! [`PyGame`] (`fogchess.Game`), whose board-revealing methods are labelled
//! REFEREE ONLY; the Python environments never hand a `Game` to an agent.
//!
//! Exposed to Python:
//!
//! | name | |
//! |---|---|
//! | `Game` | referee: true position, legality, outcome, observations, training labels |
//! | `Observation` | immutable per-player view; planes, legal moves/actions/mask, pickling |
//! | `Outcome` | winner / reason / result of a finished game |
//! | `IllegalMoveError` | subclass of `ValueError` |
//! | `stack_planes`, `stack_masks`, `encode_batch` | batched encoders |
//! | `Engine` | a Rust engine (fow-engine) behind the `Opponent` protocol; observations only |
//! | `FeatureEncoder` | fow-data NN features from one player's observation stream |
//! | `generate_games` | parallel engine-vs-engine imitation data (GIL released) |
//! | `engine_names`, `engine_help`, `engine_info` | the engines `Engine` / `generate_games` accept |
//! | `Belief` | fow-belief tracker over one player's own observation stream; per-square marginals |
//! | `Tokenizer`, `decode_tokens`, `replay_games` | fow-data raw observation-stream tokens (sequence models) and game replay for their training data |
//! | `VecEnv` | fow-rl batched RL environment: N learner games vs engine / external opponents (GIL released) |
//! | `feature_plane_names`, `num_feature_planes` | plane names / count of a feature-set version |
//! | `NUM_PLANES`, `NUM_ACTIONS`, `NUM_FEATURE_PLANES`, `FEATURES_VERSION`, `FEATURE_VERSIONS`, `FEATURE_PLANE_NAMES`, `DEFAULT_BELIEF_STATES`, `WHITE`, `BLACK`, `START_FEN` | constants (feature constants: the latest version, v2) |
//!
//! Agents are constructed in exactly one place, [`agents::build_agent`].
//!
//! The crate is also an `rlib`; Rust-side bindings (the batched
//! `VecEnv`) live in this same extension module and share the
//! `Observation`/`Game` classes ([`PyObservation::inner`],
//! [`PyGame::inner`]).

pub mod agents;
mod batch;
mod belief;
pub mod codec;
mod datagen;
mod features;
mod game;
mod observation;
mod outcome;
mod tokens;
mod rl;
pub mod tensors;
mod util;

pub use agents::{build_agent, registry, PyEngine};
pub use belief::PyBelief;
pub use features::PyFeatureEncoder;

pub use game::PyGame;
pub use observation::{ascii_board, PyObservation};
pub use outcome::PyOutcome;
pub use tokens::PyTokenizer;
pub use rl::PyVecEnv;
pub use util::IllegalMoveError;

use pyo3::prelude::*;

#[pymodule]
fn _fogchess(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyGame>()?;
    m.add_class::<PyObservation>()?;
    m.add_class::<PyOutcome>()?;
    m.add("IllegalMoveError", py.get_type::<IllegalMoveError>())?;
    m.add_function(wrap_pyfunction!(batch::stack_planes, m)?)?;
    m.add_function(wrap_pyfunction!(batch::stack_masks, m)?)?;
    m.add_function(wrap_pyfunction!(batch::encode_batch, m)?)?;
    m.add_class::<PyEngine>()?;
    m.add_class::<PyFeatureEncoder>()?;
    m.add_function(wrap_pyfunction!(datagen::generate_games, m)?)?;
    m.add_function(wrap_pyfunction!(agents::engine_names, m)?)?;
    m.add_function(wrap_pyfunction!(agents::engine_help, m)?)?;
    m.add_function(wrap_pyfunction!(agents::engine_info, m)?)?;
    m.add_class::<PyBelief>()?;
    m.add_class::<PyVecEnv>()?;
    m.add_function(wrap_pyfunction!(features::feature_plane_names, m)?)?;
    m.add_function(wrap_pyfunction!(features::num_feature_planes, m)?)?;
    m.add("NUM_FEATURE_PLANES", fow_data::NUM_FEATURE_PLANES)?;
    m.add("FEATURES_VERSION", fow_data::FEATURES_VERSION)?;
    m.add("FEATURE_VERSIONS", fow_data::SUPPORTED_VERSIONS.to_vec())?;
    m.add("FEATURE_PLANE_NAMES", fow_data::PLANE_NAMES.to_vec())?;
    m.add("DEFAULT_BELIEF_STATES", fow_data::DEFAULT_BELIEF_STATES)?;
    m.add_class::<PyTokenizer>()?;
    m.add_function(wrap_pyfunction!(tokens::decode_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(tokens::replay_games, m)?)?;
    m.add("TOKEN_FORMAT_VERSION", fow_data::TOKEN_FORMAT_VERSION)?;
    m.add("TOKEN_FIELDS", fow_data::TOKEN_FIELDS)?;
    m.add("TOKEN_FIELD_NAMES", fow_data::tokens::field::NAMES.to_vec())?;
    m.add("TOKEN_CONTENT_NAMES", fow_data::tokens::content::NAMES.to_vec())?;
    m.add("NUM_TOKEN_CONTENTS", fow_data::NUM_CONTENTS)?;
    m.add("NUM_PLANES", fow_core::NUM_PLANES)?;
    m.add("NUM_ACTIONS", fow_core::NUM_ACTIONS)?;
    m.add("WHITE", fow_core::Color::White.index())?;
    m.add("BLACK", fow_core::Color::Black.index())?;
    m.add("START_FEN", fow_core::START_FEN)?;
    m.add("OBS_BYTES_LEN", codec::OBS_BYTES_LEN)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
