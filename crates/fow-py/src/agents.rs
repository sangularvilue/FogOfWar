//! `Engine`: a Rust engine (fow-engine `Agent`) behind the Python
//! `Opponent` protocol. Like every playing agent it receives only
//! `Observation` objects — passing anything else (in particular the referee
//! `Game`) raises `TypeError`.
//!
//! [`build_agent`] is the single place where the bindings turn a spec string
//! into an agent (used by `Engine` and by `generate_games`). It, and the
//! engine lists (`engine_names`, `engine_help`, `engine_info` — used e.g. by
//! the GUI `fogchess.play` to fill its opponent menu), all read the one
//! registry returned by [`registry`]: **to make new engines (E4/E5)
//! available to Python, return the wider registry there**
//! (`fow_agents::engines()`); nothing else needs to change.

use std::sync::{Mutex, MutexGuard};

use fow_core::encode::move_to_action;
use fow_core::{Color, Observation, NUM_ACTIONS};
use fow_engine::{Agent, AgentInfo, EngineEntry, Limits};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::observation::PyObservation;
use crate::util::{color_arg, color_name};

/// THE engine registry of the bindings: every engine `Engine`,
/// `generate_games`, `engine_names`, `engine_help` and `engine_info` know.
/// Cheating oracles in it are never built (`make_agent_in` refuses them)
/// and never listed.
pub fn registry() -> &'static [EngineEntry] {
    fow_engine::ENGINES
}

/// Builds an honest agent from a spec (`"guardian"`, `"greedy:temp=0.3"`).
/// THE agent constructor of the bindings: `Engine`, `generate_games` and
/// `engine_names` all go through this module.
pub fn build_agent(spec: &str) -> Result<Box<dyn Agent>, String> {
    fow_engine::make_agent_in(registry(), spec)
}

/// Names of the engines [`build_agent`] knows.
pub fn known_engines() -> Vec<String> {
    fow_engine::agent_names_in(registry())
        .into_iter()
        .map(String::from)
        .collect()
}

/// Help text for the spec syntax and every engine's parameters.
pub fn engines_help() -> String {
    fow_engine::agent_specs_help_in(registry())
}

/// `engine_names() -> list[str]`: engine names accepted by `Engine` and
/// `generate_games`.
#[pyfunction]
pub fn engine_names() -> Vec<String> {
    known_engines()
}

/// `engine_help() -> str`: spec syntax and every engine's parameters.
#[pyfunction]
pub fn engine_help() -> String {
    engines_help()
}

/// `engine_info() -> list[dict]`: one dict per engine of `engine_names()`
/// (same order): `{"name", "id", "summary", "params": [{"key", "default",
/// "help"}, ...]}` — the structured form of `engine_help()`. Oracles are
/// not listed.
#[pyfunction]
pub fn engine_info(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let out = PyList::empty(py);
    for name in known_engines() {
        let d = PyDict::new(py);
        d.set_item("name", &name)?;
        let params = PyList::empty(py);
        match registry().iter().find(|e| e.name == name) {
            Some(e) => {
                d.set_item("id", e.id)?;
                d.set_item("summary", e.summary)?;
                for (key, default, help) in (e.help)() {
                    let p = PyDict::new(py);
                    p.set_item("key", key)?;
                    p.set_item("default", default)?;
                    p.set_item("help", help)?;
                    params.append(p)?;
                }
            }
            None => {
                d.set_item("id", "")?;
                d.set_item("summary", "")?;
            }
        }
        d.set_item("params", params)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Extracts an `Observation` argument; anything else is a `TypeError`.
pub(crate) fn observation_arg(obj: &Bound<'_, PyAny>, who: &str) -> PyResult<Observation> {
    match obj.cast::<PyObservation>() {
        Ok(o) => Ok(o.get().inner().clone()),
        Err(_) => {
            let t = obj
                .get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| "?".to_string());
            Err(PyTypeError::new_err(format!(
                "{who} accepts only fogchess.Observation objects, got {t} \
                 (agents must never receive the referee Game)"
            )))
        }
    }
}

pub(crate) fn info_dict<'py>(py: Python<'py>, info: &AgentInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("value", info.value)?;
    d.set_item("belief_size", info.belief_size)?;
    d.set_item("notes", &info.notes)?;
    Ok(d)
}

struct EngineState {
    agent: Box<dyn Agent>,
    color: Option<Color>,
    last: Option<Observation>,
}

impl EngineState {
    /// Makes `obs` the agent's latest observation: starts a game if none was
    /// started (as `obs.observer`, with `seed`), refuses the other player's
    /// observations, and forwards `obs` unless it already is the latest one.
    fn sync(&mut self, obs: &Observation, seed: u64) -> PyResult<()> {
        match self.color {
            None => {
                self.agent.new_game(obs.observer, seed);
                self.color = Some(obs.observer);
            }
            Some(c) if c != obs.observer => {
                return Err(PyValueError::new_err(format!(
                    "this Engine plays {} but was given {}'s observation",
                    color_name(c),
                    color_name(obs.observer)
                )));
            }
            Some(_) => {}
        }
        if self.last.as_ref() != Some(obs) {
            self.agent.observe(obs);
            self.last = Some(obs.clone());
        }
        Ok(())
    }
}

fn check_decision(obs: &Observation) -> PyResult<()> {
    if obs.outcome.is_some() {
        return Err(PyValueError::new_err("the game is over"));
    }
    if !obs.is_my_turn() {
        return Err(PyValueError::new_err("it is not this player's turn"));
    }
    Ok(())
}

/// `Engine(spec, seed=0, nodes=None, depth=None, time_ms=None)`: a Rust engine
/// implementing the `Opponent` protocol (`reset(color, seed)`,
/// `observe(obs)`, `act(obs) -> action`).
///
/// * `spec`: e.g. `"guardian"`, `"greedy:temp=0.3"` (`engine_help()`).
/// * `seed`: default seed of `reset` (when it gets `seed=None`) and of a
///   game started implicitly by the first `observe`.
/// * `nodes` / `depth`: search limits for searching engines (heuristic
///   engines ignore them).
/// * `time_ms`: wall-clock limit per move for searching engines that
///   support it (NOT reproducible; for interactive play, not evaluation).
///
/// Feed it every observation of its own colour (`observe`); `act(obs)` and
/// `policy(obs)` first forward `obs` if it is not the latest observation.
/// Only `Observation` objects are accepted.
#[pyclass(name = "Engine", module = "fogchess._fogchess", frozen)]
pub struct PyEngine {
    spec: String,
    name: String,
    seed: u64,
    limits: Limits,
    state: Mutex<EngineState>,
}

impl PyEngine {
    fn lock(&self) -> MutexGuard<'_, EngineState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (spec, seed = 0, nodes = None, depth = None, time_ms = None))]
    fn py_new(
        spec: &str,
        seed: u64,
        nodes: Option<u64>,
        depth: Option<u32>,
        time_ms: Option<u64>,
    ) -> PyResult<Self> {
        let agent = build_agent(spec).map_err(PyValueError::new_err)?;
        Ok(PyEngine {
            spec: spec.to_string(),
            name: agent.name(),
            seed,
            limits: Limits {
                nodes,
                depth,
                time_ms,
            },
            state: Mutex::new(EngineState {
                agent,
                color: None,
                last: None,
            }),
        })
    }

    /// Starts a new game as `color` (0 white, 1 black). `seed=None` uses the
    /// constructor's seed.
    #[pyo3(signature = (color, seed = None))]
    fn reset(&self, color: i64, seed: Option<u64>) -> PyResult<()> {
        let c = color_arg(color)?;
        let mut st = self.lock();
        st.agent.new_game(c, seed.unwrap_or(self.seed));
        st.color = Some(c);
        st.last = None;
        Ok(())
    }

    /// Receives the next observation of the engine's own stream.
    fn observe(&self, obs: &Bound<'_, PyAny>) -> PyResult<()> {
        let o = observation_arg(obs, "Engine.observe")?;
        self.lock().sync(&o, self.seed)
    }

    /// The engine's move for `obs` (its latest observation; must be its turn)
    /// as an action index, sampled from its policy with its own seeded RNG.
    /// The GIL is released while the engine thinks.
    fn act(&self, py: Python<'_>, obs: &Bound<'_, PyAny>) -> PyResult<usize> {
        let o = observation_arg(obs, "Engine.act")?;
        check_decision(&o)?;
        let limits = self.limits;
        py.detach(|| {
            let mut st = self.lock();
            st.sync(&o, self.seed)?;
            let m = st.agent.choose_move(&limits);
            if !o.legal_moves().contains(&m) {
                return Err(PyRuntimeError::new_err(format!(
                    "{} chose the illegal move {m}",
                    self.name
                )));
            }
            Ok(move_to_action(m, o.observer))
        })
    }

    /// The engine's policy for `obs` as a dense float32 array `(4672,)` over
    /// the action encoding (zero outside the legal actions; sums to 1).
    fn policy<'py>(
        &self,
        py: Python<'py>,
        obs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let o = observation_arg(obs, "Engine.policy")?;
        check_decision(&o)?;
        let limits = self.limits;
        let pol = py.detach(|| {
            let mut st = self.lock();
            st.sync(&o, self.seed)?;
            Ok::<_, PyErr>(st.agent.policy(&limits))
        })?;
        let arr = PyArray1::<f32>::zeros(py, NUM_ACTIONS, false);
        {
            let mut rw = arr.readwrite();
            let buf = rw.as_slice_mut()?;
            for (m, p) in pol {
                buf[move_to_action(m, o.observer)] += p;
            }
        }
        Ok(arr)
    }

    /// The engine's policy for `obs` as `[(uci, probability), ...]` in
    /// canonical move order.
    fn policy_moves(&self, py: Python<'_>, obs: &Bound<'_, PyAny>) -> PyResult<Vec<(String, f32)>> {
        let o = observation_arg(obs, "Engine.policy_moves")?;
        check_decision(&o)?;
        let limits = self.limits;
        let pol = py.detach(|| {
            let mut st = self.lock();
            st.sync(&o, self.seed)?;
            Ok::<_, PyErr>(st.agent.policy(&limits))
        })?;
        Ok(pol.into_iter().map(|(m, p)| (m.to_uci(), p)).collect())
    }

    /// Diagnostics of the last decision: `{"value": float | None,
    /// "belief_size": int | None, "notes": str}` or None.
    fn last_info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.lock().agent.last_info() {
            Some(i) => Ok(Some(info_dict(py, &i)?)),
            None => Ok(None),
        }
    }

    /// Full engine name including every parameter (accepted back as a spec).
    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    /// The spec string the engine was built from.
    #[getter]
    fn spec(&self) -> String {
        self.spec.clone()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// The search limits passed at construction: `{"nodes", "depth",
    /// "time_ms"}` (each int or None).
    #[getter]
    fn limits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("nodes", self.limits.nodes)?;
        d.set_item("depth", self.limits.depth)?;
        d.set_item("time_ms", self.limits.time_ms)?;
        Ok(d)
    }

    /// Colour of the current game (None before the first reset/observe).
    #[getter]
    fn color(&self) -> Option<usize> {
        self.lock().color.map(|c| c.index())
    }

    fn __repr__(&self) -> String {
        format!("Engine({:?}, seed={})", self.name, self.seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_agent_knows_every_engine_and_refuses_oracles() {
        let names = known_engines();
        assert!(names.len() >= 4);
        for n in &names {
            let a = build_agent(n).unwrap();
            assert_eq!(build_agent(&a.name()).unwrap().name(), a.name());
            assert!(engines_help().contains(n.as_str()));
        }
        assert!(build_agent("oracle-greedy").is_err());
        assert!(build_agent("nosuch").is_err());
    }

    #[test]
    fn engine_lists_follow_the_one_registry() {
        let names = known_engines();
        for n in &names {
            let e = registry().iter().find(|e| e.name == n.as_str()).unwrap();
            assert!(!e.is_oracle());
        }
        let honest = registry().iter().filter(|e| !e.is_oracle()).count();
        assert_eq!(names.len(), honest);
    }

    #[test]
    fn datagen_uses_build_agent() {
        let cfg = fow_data::DatagenConfig {
            white_specs: vec!["guardian".into()],
            black_specs: vec!["random".into()],
            games: 2,
            threads: 2,
            max_plies: 60,
            ..Default::default()
        };
        let (r, s) = fow_data::generate(&cfg, &build_agent).unwrap();
        assert_eq!(r.num_games(), 2);
        assert_eq!(s.decisions, r.len());
    }
}
