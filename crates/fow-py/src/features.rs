//! `FeatureEncoder`: the NN input features of `fow-data` (v1: 32 planes;
//! v2, the default: 41 planes incl. belief marginals), computed from one
//! player's own observation stream by the same Rust code that writes the
//! training data.

use std::sync::{Mutex, MutexGuard};

use fow_belief::BeliefStatus;
use fow_core::Color;
use fow_data::{FeatureConfig, FeatureEncoder};
use numpy::{PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::agents::observation_arg;
use crate::util::{color_arg, color_name};

/// Validated feature set from the Python arguments (None = defaults).
pub(crate) fn feature_config(version: Option<u32>, belief_states: Option<usize>) -> PyResult<FeatureConfig> {
    FeatureConfig::new(version, belief_states).map_err(PyValueError::new_err)
}

/// `feature_plane_names(version=None) -> list[str]`: plane names of a
/// feature-set version (default: the latest, `FEATURES_VERSION`).
#[pyfunction]
#[pyo3(signature = (version = None))]
pub fn feature_plane_names(version: Option<u32>) -> PyResult<Vec<&'static str>> {
    let v = version.unwrap_or(fow_data::FEATURES_VERSION);
    fow_data::plane_names_of(v)
        .map(|n| n.to_vec())
        .ok_or_else(|| PyValueError::new_err(format!("unsupported feature version {v}")))
}

/// `num_feature_planes(version=None) -> int`.
#[pyfunction]
#[pyo3(signature = (version = None))]
pub fn num_feature_planes(version: Option<u32>) -> PyResult<usize> {
    let v = version.unwrap_or(fow_data::FEATURES_VERSION);
    fow_data::num_planes_of(v).ok_or_else(|| PyValueError::new_err(format!("unsupported feature version {v}")))
}

struct State {
    enc: FeatureEncoder,
    /// A colour was set by the constructor, `reset` or the first observation.
    started: bool,
}

/// `FeatureEncoder(color=None, version=None, belief_states=None)`: stateful
/// NN features for one player.
///
/// * `version`: feature set, 1 (32 planes) or 2 (41 planes: v1 + belief
///   marginals); default `FEATURES_VERSION` (2).
/// * `belief_states`: v2 only — cap of the feature belief (default
///   `DEFAULT_BELIEF_STATES`); part of the feature definition, so serve a
///   network with the value it was trained with.
///
/// Call `reset(color)` at the start of a game (or pass the colour to the
/// constructor; otherwise the first observation sets it), then
/// `observe(obs)` with **every** observation of that player, in order.
/// `planes()` gives float32 `(num_planes, 8, 8)` in the observer's
/// orientation (as `Observation.planes()`); `planes_u8()` the stored
/// training form `round(v * 255)`. Feed `planes_u8() / 255` to a network
/// trained on `generate_games` data to match training inputs exactly.
/// `observe` / `planes` release the GIL (v2 updates a belief tracker).
#[pyclass(name = "FeatureEncoder", module = "fogchess._fogchess", frozen)]
pub struct PyFeatureEncoder {
    state: Mutex<State>,
}

impl PyFeatureEncoder {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn array<'py, T: numpy::Element>(
    py: Python<'py>,
    n: usize,
    fill: impl FnOnce(&mut [T]),
) -> PyResult<Bound<'py, PyArray3<T>>> {
    let arr = PyArray3::<T>::zeros(py, [n, 8, 8], false);
    {
        let mut rw = arr.readwrite();
        fill(rw.as_slice_mut()?);
    }
    Ok(arr)
}

#[pymethods]
impl PyFeatureEncoder {
    #[new]
    #[pyo3(signature = (color = None, version = None, belief_states = None))]
    fn py_new(color: Option<i64>, version: Option<u32>, belief_states: Option<usize>) -> PyResult<Self> {
        let cfg = feature_config(version, belief_states)?;
        let (c, started) = match color {
            Some(c) => (color_arg(c)?, true),
            None => (Color::White, false),
        };
        Ok(PyFeatureEncoder {
            state: Mutex::new(State {
                enc: FeatureEncoder::with_config(c, &cfg),
                started,
            }),
        })
    }

    /// Forgets everything; a new game as `color`.
    fn reset(&self, color: i64) -> PyResult<()> {
        let c = color_arg(color)?;
        let mut st = self.lock();
        st.enc.reset(c);
        st.started = true;
        Ok(())
    }

    /// Processes the next observation (must be this player's own). The GIL
    /// is released.
    fn observe(&self, py: Python<'_>, obs: &Bound<'_, PyAny>) -> PyResult<()> {
        let o = observation_arg(obs, "FeatureEncoder.observe")?;
        let mut st = self.lock();
        if !st.started {
            st.enc.reset(o.observer);
            st.started = true;
        }
        if o.observer != st.enc.color() {
            return Err(PyValueError::new_err(format!(
                "FeatureEncoder for {} given {}'s observation",
                color_name(st.enc.color()),
                color_name(o.observer)
            )));
        }
        // `&mut` (Send) rather than the guard: the encoder is not Sync.
        let enc = &mut st.enc;
        py.detach(move || enc.observe(&o));
        Ok(())
    }

    /// Float32 `(num_planes, 8, 8)` feature planes (all zero before the
    /// first observation).
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let mut st = self.lock();
        let enc = &mut st.enc;
        let v = py.detach(move || enc.planes());
        array(py, v.len() / 64, |out| out.copy_from_slice(&v))
    }

    /// Uint8 `(num_planes, 8, 8)`: `round(planes() * 255)`, exactly the
    /// form stored by `generate_games`.
    fn planes_u8<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let mut st = self.lock();
        let enc = &mut st.enc;
        let v = py.detach(move || {
            let mut scratch = Vec::new();
            let mut q = vec![0u8; enc.num_planes() * 64];
            enc.write_planes_u8(&mut scratch, &mut q);
            q
        });
        array(py, v.len() / 64, |out| out.copy_from_slice(&v))
    }

    #[getter]
    fn num_planes(&self) -> usize {
        self.lock().enc.num_planes()
    }

    /// Feature-set version of this encoder (1 or 2).
    #[getter]
    fn version(&self) -> u32 {
        self.lock().enc.version()
    }

    /// `"v1"` / `"v2"`.
    #[getter]
    fn version_id(&self) -> String {
        self.lock().enc.version_id()
    }

    /// v2: the feature-belief cap (None for v1).
    #[getter]
    fn belief_states(&self) -> Option<usize> {
        self.lock().enc.config().belief_cap()
    }

    /// Names of the planes, in order.
    #[getter]
    fn plane_names(&self) -> Vec<&'static str> {
        let v = self.lock().enc.version();
        fow_data::plane_names_of(v).map(|n| n.to_vec()).unwrap_or_default()
    }

    /// `{"version": int, "num_planes": int, "belief_states": int | None}`:
    /// what a checkpoint records to rebuild this encoder.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.lock();
        let c = st.enc.config();
        let d = PyDict::new(py);
        d.set_item("version", c.version)?;
        d.set_item("num_planes", st.enc.num_planes())?;
        d.set_item("belief_states", c.belief_cap())?;
        Ok(d)
    }

    /// v2: `{"len", "status", "entropy"}` of the feature belief (diagnostics;
    /// None for v1).
    fn belief_info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let st = self.lock();
        let Some(b) = st.enc.belief() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("len", b.len())?;
        d.set_item(
            "status",
            match b.status() {
                BeliefStatus::Exact => "exact",
                BeliefStatus::Sampled => "sampled",
                BeliefStatus::Approximate => "approximate",
            },
        )?;
        d.set_item("entropy", b.entropy())?;
        Ok(Some(d))
    }

    /// Colour of the player (None until set).
    #[getter]
    fn color(&self) -> Option<usize> {
        let st = self.lock();
        st.started.then(|| st.enc.color().index())
    }

    /// Ply of the latest observation (None before any).
    #[getter]
    fn ply(&self) -> Option<u32> {
        self.lock().enc.current().map(|o| o.ply)
    }

    fn __repr__(&self) -> String {
        let st = self.lock();
        format!(
            "FeatureEncoder({}, color={}, ply={})",
            st.enc.config().describe(),
            if st.started { color_name(st.enc.color()) } else { "unset" },
            st.enc.current().map_or("-".to_string(), |o| o.ply.to_string())
        )
    }
}
