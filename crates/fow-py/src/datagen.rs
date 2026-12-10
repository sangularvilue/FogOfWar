//! `generate_games`: parallel engine-vs-engine imitation data (fow-data
//! `datagen`) as NumPy arrays. The GIL is released while generating.

use fow_data::datagen::{agent_names, generate, unique_specs, DatagenConfig, Records};
use fow_engine::Limits;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::agents::build_agent;
use crate::features::feature_config;

fn put<'py, T: numpy::Element>(d: &Bound<'py, PyDict>, key: &str, v: Vec<T>) -> PyResult<()> {
    d.set_item(key, PyArray1::from_vec(d.py(), v))
}

fn records_dict<'py>(py: Python<'py>, r: Records) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = r.len();
    let c = r.num_planes;
    d.set_item(
        "planes",
        PyArray1::from_vec(py, r.planes).reshape([n, c, 8, 8])?,
    )?;
    put(&d, "action", r.action)?;
    put(&d, "legal_offsets", r.legal_offsets)?;
    put(&d, "legal_actions", r.legal_actions)?;
    put(&d, "legal_probs", r.legal_probs)?;
    put(&d, "outcome", r.outcome)?;
    d.set_item(
        "hidden_label",
        PyArray1::from_vec(py, r.hidden_label).reshape([n, 8, 8])?,
    )?;
    put(&d, "hidden_mask", r.hidden_mask)?;
    put(&d, "ply", r.ply)?;
    put(&d, "game", r.game)?;
    put(&d, "color", r.color)?;
    put(&d, "teacher", r.teacher)?;
    put(&d, "value", r.value)?;
    put(&d, "random_move", r.random_move)?;
    put(&d, "game_index", r.game_index)?;
    put(&d, "game_white", r.game_white)?;
    put(&d, "game_black", r.game_black)?;
    put(&d, "game_result", r.game_result)?;
    put(&d, "game_reason", r.game_reason)?;
    put(&d, "game_plies", r.game_plies)?;
    Ok(d)
}

/// `generate_games(white_specs, black_specs, games, seed=0, threads=0,
/// max_plies=300, opening_random_plies=0, opening_random_prob=1.0,
/// temperature=1.0, game_offset=0, nodes=None, depth=None,
/// features_version=None, belief_states=None) -> dict`
///
/// Plays `games` engine-vs-engine games on `threads` threads (0 = all
/// cores; each thread runs its games and their belief trackers on one core)
/// and records every decision of both players. `features_version` /
/// `belief_states` select the recorded `FeatureEncoder` planes (default:
/// v2 with `DEFAULT_BELIEF_STATES`). Per game, White's
/// and Black's specs are drawn uniformly from the two lists. Each of the
/// first `opening_random_plies` plies is a uniformly random legal move with
/// probability `opening_random_prob`; other moves are drawn from the
/// teacher's policy (`temperature` 1 = as is, 0 = arg-max, else `p^(1/T)`).
/// Game `i` is a pure function of `(seed, game_offset + i)` and the
/// settings: the result does not depend on `threads`, and consecutive
/// `game_offset` ranges concatenate to one longer run.
///
/// Per-decision arrays (N records): `planes` uint8 (N, C, 8, 8) =
/// round(255 · FeatureEncoder planes); `legal_offsets` int64 (N+1,),
/// `legal_actions` int16, `legal_probs` float32 (CSR: the legal actions of
/// record i, sorted, are `legal_actions[legal_offsets[i]:legal_offsets[i+1]]`
/// with the teacher's probabilities); `action` int16; `outcome` int8 (+1/0/−1
/// for the mover); `hidden_label` uint8 (N, 8, 8) TRUE board in observer
/// orientation (0 empty/own, 1–6 enemy P..K) — a LABEL, never an input;
/// `hidden_mask` uint64 (bit `rank*8+file` set iff not visible); `ply`
/// uint16; `game` int64; `color` uint8; `teacher` uint8 (index into
/// `specs`); `value` float32 (teacher's value estimate, NaN if none);
/// `random_move` uint8.
/// Per-game arrays (G games): `game_index` int64, `game_white`/`game_black`
/// uint8 (indices into `specs`), `game_result` int8 (White's view),
/// `game_reason` uint8 (1/2 White/Black captured the king, 3 fifty-move,
/// 4 repetition, 5 no legal moves, 6 max plies), `game_plies` uint16.
/// Metadata: `specs`, `agent_names` (lists of str), `features_version`,
/// `num_planes`, `belief_states` (int or None), `feature_id` (str),
/// `threads` (int), `seconds` (float).
#[pyfunction]
#[pyo3(signature = (
    white_specs,
    black_specs,
    games,
    seed = 0,
    threads = 0,
    max_plies = 300,
    opening_random_plies = 0,
    opening_random_prob = 1.0,
    temperature = 1.0,
    game_offset = 0,
    nodes = None,
    depth = None,
    features_version = None,
    belief_states = None
))]
#[allow(clippy::too_many_arguments)]
pub fn generate_games<'py>(
    py: Python<'py>,
    white_specs: Vec<String>,
    black_specs: Vec<String>,
    games: usize,
    seed: u64,
    threads: usize,
    max_plies: u32,
    opening_random_plies: u32,
    opening_random_prob: f64,
    temperature: f32,
    game_offset: u64,
    nodes: Option<u64>,
    depth: Option<u32>,
    features_version: Option<u32>,
    belief_states: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let features = feature_config(features_version, belief_states)?;
    let cfg = DatagenConfig {
        white_specs,
        black_specs,
        games,
        game_offset,
        seed,
        threads,
        max_plies,
        opening_random_plies,
        opening_random_prob,
        temperature,
        limits: Limits {
            nodes,
            depth,
            time_ms: None,
        },
        features,
    };
    let (records, stats) = py
        .detach(|| generate(&cfg, &build_agent))
        .map_err(PyValueError::new_err)?;
    let specs = unique_specs(&cfg);
    let names = agent_names(&specs, &build_agent).map_err(PyValueError::new_err)?;
    let num_planes = records.num_planes;
    let d = records_dict(py, records)?;
    d.set_item("specs", specs)?;
    d.set_item("agent_names", names)?;
    d.set_item("features_version", features.version)?;
    d.set_item("num_planes", num_planes)?;
    d.set_item("belief_states", features.belief_cap())?;
    d.set_item("feature_id", features.describe())?;
    d.set_item("threads", stats.threads)?;
    d.set_item("seconds", stats.seconds)?;
    Ok(d)
}
