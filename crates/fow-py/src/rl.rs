//! `VecEnv`: the batched RL environment of `fow-rl` (N learner-vs-opponent
//! games stepped in parallel on a private rayon pool, GIL released).
//!
//! Outputs are NumPy arrays built from Rust buffers without copying. The
//! learner's network inputs (`planes`, `action_mask`) come from an encoder
//! fed only the learner's own observations; external opponents get theirs
//! from their own encoder. The true board leaves the env only through
//! `belief_targets()` (labels for an auxiliary belief loss).

use std::sync::{Mutex, MutexGuard};

use fow_core::{Color, NUM_ACTIONS};
use fow_engine::Limits;
use fow_rl::{EpisodeRecord, InputKind, LearnerColor, ObsEncoding, OpponentKind, RawBatch, VecEnv, VecEnvConfig};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::agents::build_agent;
use crate::features::feature_config;
use crate::observation::PyObservation;

fn build(spec: &str) -> Result<Box<dyn fow_engine::Agent>, String> {
    build_agent(spec)
}

/// `opponents`: a str, a list of str / `(str, weight)`, or a dict
/// `{str: weight}`.
fn opponents_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, f64)>> {
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(vec![(s.extract::<String>()?, 1.0)]);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut v = Vec::new();
        for (k, w) in d.iter() {
            v.push((k.extract::<String>()?, w.extract::<f64>()?));
        }
        return Ok(v);
    }
    let mut v = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        if let Ok(s) = item.extract::<String>() {
            v.push((s, 1.0));
        } else if let Ok((s, w)) = item.extract::<(String, f64)>() {
            v.push((s, w));
        } else {
            return Err(PyTypeError::new_err(
                "opponents: expected a str, a list of str or (str, weight) pairs, or a dict {str: weight}",
            ));
        }
    }
    Ok(v)
}

fn learner_color_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LearnerColor> {
    let Some(o) = obj else {
        return Ok(LearnerColor::Alternate);
    };
    if o.is_none() {
        return Ok(LearnerColor::Alternate);
    }
    if let Ok(c) = o.extract::<i64>() {
        return match c {
            0 => Ok(LearnerColor::White),
            1 => Ok(LearnerColor::Black),
            _ => Err(PyValueError::new_err(format!("learner_color must be 0 or 1, got {c}"))),
        };
    }
    LearnerColor::parse(&o.extract::<String>()?).map_err(PyValueError::new_err)
}

/// Integer actions from a NumPy array (any int dtype) or a sequence.
fn actions_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let to_usize = |x: i64| usize::try_from(x).map_err(|_| PyValueError::new_err(format!("negative action {x}")));
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return a.as_slice()?.iter().map(|&x| to_usize(x)).collect();
    }
    obj.extract::<Vec<i64>>()?.into_iter().map(to_usize).collect()
}

fn color_u8(c: Color) -> u8 {
    c.index() as u8
}

fn arr<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

fn episodes_dict<'py>(py: Python<'py>, ep: &[EpisodeRecord]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("env", arr(py, ep.iter().map(|e| e.env as i64).collect()))?;
    d.set_item("episode", arr(py, ep.iter().map(|e| e.episode as i64).collect()))?;
    d.set_item("color", arr(py, ep.iter().map(|e| color_u8(e.learner_color)).collect()))?;
    d.set_item("opponent", arr(py, ep.iter().map(|e| e.opponent as i64).collect()))?;
    d.set_item("result", arr(py, ep.iter().map(|e| e.result).collect()))?;
    d.set_item("reason", arr(py, ep.iter().map(|e| e.reason).collect()))?;
    d.set_item("plies", arr(py, ep.iter().map(|e| e.plies as i64).collect()))?;
    d.set_item("learner_moves", arr(py, ep.iter().map(|e| e.learner_moves as i64).collect()))?;
    Ok(d)
}

/// `{"offsets", "observer", "side_to_move", "ply", "visible", "own",
/// "enemy_visible", "own_castling", "castle_legal", "ep_square",
/// "last_own_move", "outcome"}` NumPy arrays of a raw batch.
fn raw_dict(py: Python<'_>, b: RawBatch) -> PyResult<Bound<'_, PyDict>> {
    let k = b.len();
    let d = PyDict::new(py);
    d.set_item("offsets", arr(py, b.offsets))?;
    d.set_item("observer", arr(py, b.observer))?;
    d.set_item("side_to_move", arr(py, b.side_to_move))?;
    d.set_item("ply", arr(py, b.ply))?;
    d.set_item("visible", arr(py, b.visible))?;
    d.set_item("own", arr(py, b.own).reshape([k, 6])?)?;
    d.set_item("enemy_visible", arr(py, b.enemy_visible).reshape([k, 6])?)?;
    d.set_item("own_castling", arr(py, b.own_castling).reshape([k, 2])?)?;
    d.set_item("castle_legal", arr(py, b.castle_legal).reshape([k, 2])?)?;
    d.set_item("ep_square", arr(py, b.ep_square))?;
    d.set_item("last_own_move", arr(py, b.last_own_move).reshape([k, 3])?)?;
    d.set_item("outcome", arr(py, b.outcome))?;
    Ok(d)
}

fn encoding_arg(encoding: &str, features: fow_data::FeatureConfig) -> PyResult<ObsEncoding> {
    match encoding {
        "planes" | "features" => Ok(ObsEncoding::Planes(features)),
        "raw" => Ok(ObsEncoding::Raw),
        o => Err(PyValueError::new_err(format!("encoding must be \"planes\" or \"raw\", got {o:?}"))),
    }
}

/// Everything `results()` returns, gathered without the GIL.
struct Results {
    n: usize,
    c: usize,
    planes: Vec<u8>,
    raw: Option<RawBatch>,
    masks: Vec<bool>,
    reward: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
    episodes: Vec<EpisodeRecord>,
    colors: Vec<u8>,
    opponents: Vec<i64>,
    plies: Vec<i64>,
}

fn gather(env: &mut VecEnv) -> Result<Results, String> {
    let n = env.num_envs();
    let c = env.num_planes();
    let mut planes = vec![0u8; n * env.tensor_bytes()];
    let mut masks = vec![false; n * NUM_ACTIONS];
    env.write_learner_inputs(&mut planes, &mut masks)?;
    let raw = match env.input_kind() {
        InputKind::Raw => Some(env.learner_raw()?),
        InputKind::Tensor { .. } => None,
    };
    let (reward, terminated, truncated, episodes) = env.results();
    Ok(Results {
        n,
        c,
        planes,
        raw,
        masks,
        reward,
        terminated,
        truncated,
        episodes,
        colors: env.learner_colors().into_iter().map(color_u8).collect(),
        opponents: env.opponents().into_iter().map(|x| x as i64).collect(),
        plies: env.plies().into_iter().map(|x| x as i64).collect(),
    })
}

fn results_dict(py: Python<'_>, r: Results) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    match r.raw {
        Some(b) => d.set_item("raw", raw_dict(py, b)?)?,
        None => d.set_item("planes", arr(py, r.planes).reshape([r.n, r.c, 8, 8])?)?,
    }
    d.set_item("action_mask", arr(py, r.masks).reshape([r.n, NUM_ACTIONS])?)?;
    d.set_item("reward", arr(py, r.reward))?;
    d.set_item("terminated", arr(py, r.terminated))?;
    d.set_item("truncated", arr(py, r.truncated))?;
    d.set_item("learner_color", arr(py, r.colors))?;
    d.set_item("opponent", arr(py, r.opponents))?;
    d.set_item("ply", arr(py, r.plies))?;
    d.set_item("episodes", episodes_dict(py, &r.episodes)?)?;
    Ok(d)
}

/// `VecEnv(num_envs, opponents, seed=0, threads=1, max_plies=300,
/// learner_color="alternate", features_version=None, belief_states=None,
/// nodes=None, depth=None, encoding="planes")`: N learner-vs-opponent games
/// stepped in parallel (Rust, `fow-rl`; the GIL is released while
/// stepping).
///
/// * `opponents`: the weighted mix every new episode draws its opponent
///   from — a str, a list of str / `(str, weight)` pairs or a dict
///   `{str: weight}`. Each name is an engine spec (`"guardian"`,
///   `"bayes:states=30000"`, any `engine_names()` engine) played inside the
///   env, or `"external"` / `"external:<label>"`: an opponent whose moves
///   you supply (self-play, league snapshots). `set_opponents` changes the
///   mix for episodes that start later.
/// * `learner_color`: `"alternate"` (default: White in episode k of env i
///   iff i + k is even), `0` / `"white"`, `1` / `"black"`, `"random"`.
/// * `threads`: size of the env's private rayon pool (0 = all cores);
///   results never depend on it. `seed`: episode k of env i is a pure
///   function of (seed, i, k, mix, actions).
/// * `encoding`: each seat's input, from an encoder fed only that seat's
///   observations: `"planes"` (default) — `FeatureEncoder` planes,
///   `features_version` / `belief_states` (default v2 with
///   `DEFAULT_BELIEF_STATES`); or `"raw"` — the seat's new `Observation`s
///   since its previous decision (the one right after its own move
///   included) as a struct of arrays, for sequence models (see below).
/// * `nodes` / `depth`: limits for engine opponents.
///
/// Protocol: `reset()`, `step(actions)` and `step_external(env, actions)`
/// return the results dict once every env waits for the learner, else
/// `None` — then `external_requests()` lists the external opponents to
/// move (their own planes / masks) and `step_external` answers them:
///
/// ```python
/// out = env.reset()
/// while out is None:
///     req = env.external_requests()
///     out = env.step_external(req["env"], my_opponent_policy(req))
/// ```
///
/// Results dict (N envs): `planes` uint8 (N, C, 8, 8) (the learner's
/// FeatureEncoder planes, `round(255 v)`), `action_mask` bool (N, 4672),
/// `reward` float32 (learner, +1/0/-1 when its episode ended during the
/// step, else 0), `terminated` / `truncated` bool (truncated = draw by
/// `max_plies`), `learner_color` uint8, `opponent` int64 (current opponent
/// ids, see `opponent_names`), `ply` int64, and `episodes`: arrays over the
/// episodes finished during the step (`env`, `episode`, `color`,
/// `opponent`, `result`, `reason`, `plies`, `learner_moves`). Finished
/// envs restart automatically: after `terminated`/`truncated`, `planes`
/// is the first decision of the next episode.
///
/// With `encoding="raw"` the dicts hold `raw` instead of `planes`: a dict
/// of arrays over K observations, row r (env r, or request r) being
/// `offsets[r]:offsets[r+1]` (int64 (rows+1,)), oldest first: `observer`,
/// `side_to_move` uint8, `ply` uint64, `visible` uint64, `own` /
/// `enemy_visible` uint64 (K, 6) (P, N, B, R, Q, K bitboards, absolute
/// squares a1 = bit 0), `own_castling` / `castle_legal` uint8 (K, 2)
/// (kingside, queenside), `ep_square` uint8 (255 = none), `last_own_move`
/// uint8 (K, 3) (from, to, promotion piece 1–4 = N, B, R, Q; 255 = none),
/// `outcome` uint8 (0 = none, else the `reason` code). The final
/// observation of an episode is not part of any decision's stream.
#[pyclass(name = "VecEnv", module = "fogchess._fogchess", frozen)]
pub struct PyVecEnv {
    inner: Mutex<VecEnv>,
}

impl PyVecEnv {
    fn lock(&self) -> MutexGuard<'_, VecEnv> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Results if every env waits for the learner, else None (no GIL).
    fn maybe_results(&self, py: Python<'_>) -> PyResult<Option<Results>> {
        py.detach(|| {
            let mut env = self.lock();
            if env.ready() {
                gather(&mut env).map(Some)
            } else {
                Ok(None)
            }
        })
        .map_err(PyValueError::new_err)
    }

    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.maybe_results(py)? {
            Some(r) => Ok(Some(results_dict(py, r)?)),
            None => Ok(None),
        }
    }
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        opponents,
        seed = 0,
        threads = 1,
        max_plies = 300,
        learner_color = None,
        features_version = None,
        belief_states = None,
        nodes = None,
        depth = None,
        encoding = "planes"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        py: Python<'_>,
        num_envs: usize,
        opponents: &Bound<'_, PyAny>,
        seed: u64,
        threads: usize,
        max_plies: u32,
        learner_color: Option<&Bound<'_, PyAny>>,
        features_version: Option<u32>,
        belief_states: Option<usize>,
        nodes: Option<u64>,
        depth: Option<u32>,
        encoding: &str,
    ) -> PyResult<Self> {
        let cfg = VecEnvConfig {
            num_envs,
            seed,
            threads,
            max_plies,
            learner_color: learner_color_arg(learner_color)?,
            encoding: encoding_arg(encoding, feature_config(features_version, belief_states)?)?,
            limits: Limits {
                nodes,
                depth,
                time_ms: None,
            },
        };
        let opps = opponents_arg(opponents)?;
        let env = py
            .detach(|| VecEnv::with_factory(cfg, &opps, build))
            .map_err(PyValueError::new_err)?;
        Ok(PyVecEnv {
            inner: Mutex::new(env),
        })
    }

    /// Restarts every env at episode 0 (`seed`: new base seed, default the
    /// current one). Returns the results dict, or None if external
    /// opponents move first (see the class docs).
    #[pyo3(signature = (seed = None))]
    fn reset<'py>(&self, py: Python<'py>, seed: Option<u64>) -> PyResult<Option<Bound<'py, PyDict>>> {
        py.detach(|| self.lock().reset(seed)).map_err(PyValueError::new_err)?;
        self.finish(py)
    }

    /// One learner action per env (int array (N,), legal for that env's
    /// mask). Engine opponents reply inside the call (GIL released). Returns
    /// the results dict, or None if some envs now wait for an external
    /// opponent. Invalid actions raise ValueError before anything moves.
    fn step<'py>(&self, py: Python<'py>, actions: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let acts = actions_arg(actions)?;
        py.detach(|| self.lock().step(&acts)).map_err(PyValueError::new_err)?;
        self.finish(py)
    }

    /// The external opponents to move, or None: `env` int64 (M,),
    /// `opponent` int64 (M,) (ids into `opponent_names`), `color` uint8,
    /// and THEIR OWN `planes` uint8 (M, C, 8, 8) / `action_mask` bool
    /// (M, 4672), from encoders fed only their observations.
    fn external_requests<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let r = py
            .detach(|| {
                let mut env = self.lock();
                let ids = env.pending_external();
                if ids.is_empty() {
                    return Ok(None);
                }
                let c = env.num_planes();
                let mut planes = vec![0u8; ids.len() * env.tensor_bytes()];
                let mut masks = vec![false; ids.len() * NUM_ACTIONS];
                env.write_external_inputs(&ids, &mut planes, &mut masks)?;
                let raw = match env.input_kind() {
                    InputKind::Raw => Some(env.external_raw(&ids)?),
                    InputKind::Tensor { .. } => None,
                };
                let opp = env.opponents();
                let colors = env.learner_colors();
                let o: Vec<i64> = ids.iter().map(|&i| opp[i] as i64).collect();
                let col: Vec<u8> = ids.iter().map(|&i| color_u8(!colors[i])).collect();
                Ok::<_, String>(Some((ids, c, planes, raw, masks, o, col)))
            })
            .map_err(PyValueError::new_err)?;
        let Some((ids, c, planes, raw, masks, o, col)) = r else {
            return Ok(None);
        };
        let m = ids.len();
        let d = PyDict::new(py);
        d.set_item("env", arr(py, ids.into_iter().map(|i| i as i64).collect()))?;
        d.set_item("opponent", arr(py, o))?;
        d.set_item("color", arr(py, col))?;
        match raw {
            Some(b) => d.set_item("raw", raw_dict(py, b)?)?,
            None => d.set_item("planes", arr(py, planes).reshape([m, c, 8, 8])?)?,
        }
        d.set_item("action_mask", arr(py, masks).reshape([m, NUM_ACTIONS])?)?;
        Ok(Some(d))
    }

    /// Moves of external opponents: `actions[j]` for env `env[j]` (each
    /// must be waiting for its external opponent). Returns the results dict
    /// once every env waits for the learner, else None.
    fn step_external<'py>(
        &self,
        py: Python<'py>,
        env: &Bound<'py, PyAny>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let envs = actions_arg(env)?;
        let acts = actions_arg(actions)?;
        py.detach(|| self.lock().step_external(&envs, &acts))
            .map_err(PyValueError::new_err)?;
        self.finish(py)
    }

    /// The results dict of the last learner step again (every env must wait
    /// for the learner).
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.finish(py)?
            .ok_or_else(|| PyValueError::new_err("some envs wait for an external opponent"))
    }

    /// **LABELS, never inputs**: the true board at each env's current
    /// learner decision, for an auxiliary belief loss. Returns `(label,
    /// hidden)`: `label` uint8 (N, 8, 8) in the learner's orientation (0
    /// empty or own piece, 1–6 enemy P, N, B, R, Q, K) and `hidden` bool
    /// (N, 8, 8), True on squares the learner cannot see (the squares the
    /// loss uses). Same format as `generate_games`' `hidden_label` /
    /// unpacked `hidden_mask`.
    #[allow(clippy::type_complexity)]
    fn belief_targets<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (n, labels, hidden) = py
            .detach(|| {
                let env = self.lock();
                if !env.ready() {
                    return Err("some envs wait for an external opponent".to_string());
                }
                let n = env.num_envs();
                let mut labels = vec![0u8; n * 64];
                let mut bits = vec![0u64; n];
                env.write_belief_targets(&mut labels, &mut bits)?;
                let hidden: Vec<bool> = bits.iter().flat_map(|&b| (0..64).map(move |s| b >> s & 1 == 1)).collect();
                Ok((n, labels, hidden))
            })
            .map_err(PyValueError::new_err)?;
        Ok((
            arr(py, labels).reshape([n, 8, 8])?.into_any(),
            arr(py, hidden).reshape([n, 8, 8])?.into_any(),
        ))
    }

    /// Replaces the opponent mix for episodes that start from now on (same
    /// forms as the constructor). Returns the opponent ids of the entries.
    fn set_opponents(&self, opponents: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let opps = opponents_arg(opponents)?;
        self.lock().set_opponents(&opps).map_err(PyValueError::new_err)
    }

    /// Every opponent name registered so far (index = opponent id).
    #[getter]
    fn opponent_names(&self) -> Vec<String> {
        self.lock().opponent_names()
    }

    /// The current mix: `[(name, weight), ...]`.
    #[getter]
    fn mix(&self) -> Vec<(String, f64)> {
        let env = self.lock();
        let names = env.opponent_names();
        env.mix().iter().map(|&(i, w)| (names[i].clone(), w)).collect()
    }

    /// Ids of the external opponents among `opponent_names`.
    #[getter]
    fn external_ids(&self) -> Vec<usize> {
        let env = self.lock();
        env.opponent_kinds()
            .iter()
            .enumerate()
            .filter(|(_, k)| matches!(k, OpponentKind::External(_)))
            .map(|(i, _)| i)
            .collect()
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.lock().num_envs()
    }

    /// Planes per seat (32 for v1, 41 for v2; 0 with `encoding="raw"`).
    #[getter]
    fn num_planes(&self) -> usize {
        self.lock().num_planes()
    }

    #[getter]
    fn threads(&self) -> usize {
        self.lock().threads()
    }

    #[getter]
    fn max_plies(&self) -> u32 {
        self.lock().config().max_plies
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.lock().config().seed
    }

    /// `{"version", "num_planes", "belief_states"}` of both seats' planes
    /// (what a checkpoint records); None with `encoding="raw"`.
    #[getter]
    fn features<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let env = self.lock();
        let Some(f) = env.config().encoding.features() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("version", f.version)?;
        d.set_item("num_planes", f.num_planes())?;
        d.set_item("belief_states", f.belief_cap())?;
        Ok(Some(d))
    }

    /// `"planes:v2:belief_states=20000"`, `"planes:v1"` or `"raw"`.
    #[getter]
    fn encoding(&self) -> String {
        self.lock().config().encoding.describe()
    }

    /// Per env: number of the current episode (int64 (N,)).
    #[getter]
    fn episodes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v = self.lock().episodes().into_iter().map(|x| x as i64).collect();
        arr(py, v)
    }

    /// `{"learner_moves", "engine_moves", "external_moves", "episodes"}`
    /// since construction.
    fn counters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = self.lock().counters();
        let d = PyDict::new(py);
        d.set_item("learner_moves", c.learner_moves)?;
        d.set_item("engine_moves", c.engine_moves)?;
        d.set_item("external_moves", c.external_moves)?;
        d.set_item("episodes", c.episodes)?;
        Ok(d)
    }

    /// The learner's own current observation in env `i`.
    fn learner_observation(&self, i: usize) -> PyResult<PyObservation> {
        let env = self.lock();
        if i >= env.num_envs() {
            return Err(PyIndexError::new_err(format!("no env {i}")));
        }
        Ok(PyObservation::new(env.learner_observation(i).clone()))
    }

    /// The external opponent's own current observation in env `i` (None if
    /// the episode's opponent is an engine).
    fn external_observation(&self, i: usize) -> PyResult<Option<PyObservation>> {
        let env = self.lock();
        if i >= env.num_envs() {
            return Err(PyIndexError::new_err(format!("no env {i}")));
        }
        Ok(env.external_observation(i).cloned().map(PyObservation::new))
    }

    fn __len__(&self) -> usize {
        self.lock().num_envs()
    }

    fn __repr__(&self) -> String {
        let env = self.lock();
        format!(
            "VecEnv(num_envs={}, threads={}, encoding={}, mix={:?})",
            env.num_envs(),
            env.threads(),
            env.config().encoding.describe(),
            env.mix()
                .iter()
                .map(|&(i, w)| (env.opponent_names()[i].clone(), w))
                .collect::<Vec<_>>()
        )
    }
}
