//! `FeatureEncoder`: the NN input features of `fow-data` (v1, 32 planes),
//! computed from one player's own observation stream by the same Rust code
//! that writes the training data.

use std::sync::{Mutex, MutexGuard};

use fow_core::Color;
use fow_data::FeatureEncoder;
use numpy::{PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::agents::observation_arg;
use crate::util::{color_arg, color_name};

struct State {
    enc: FeatureEncoder,
    /// A colour was set by the constructor, `reset` or the first observation.
    started: bool,
}

/// `FeatureEncoder(color=None)`: stateful NN features for one player.
///
/// Call `reset(color)` at the start of a game (or pass the colour to the
/// constructor; otherwise the first observation sets it), then
/// `observe(obs)` with **every** observation of that player, in order.
/// `planes()` gives float32 `(NUM_FEATURE_PLANES, 8, 8)` in the observer's
/// orientation (as `Observation.planes()`); `planes_u8()` the stored
/// training form `round(v * 255)`. Feed `planes_u8() / 255` to a network
/// trained on `generate_games` data to match training inputs exactly.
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
    #[pyo3(signature = (color = None))]
    fn py_new(color: Option<i64>) -> PyResult<Self> {
        let (c, started) = match color {
            Some(c) => (color_arg(c)?, true),
            None => (Color::White, false),
        };
        Ok(PyFeatureEncoder {
            state: Mutex::new(State {
                enc: FeatureEncoder::new(c),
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

    /// Processes the next observation (must be this player's own).
    fn observe(&self, obs: &Bound<'_, PyAny>) -> PyResult<()> {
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
        st.enc.observe(&o);
        Ok(())
    }

    /// Float32 `(num_planes, 8, 8)` feature planes (all zero before the
    /// first observation).
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let st = self.lock();
        array(py, st.enc.num_planes(), |out| st.enc.write_planes(out))
    }

    /// Uint8 `(num_planes, 8, 8)`: `round(planes() * 255)`, exactly the
    /// form stored by `generate_games`.
    fn planes_u8<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let st = self.lock();
        let mut scratch = Vec::new();
        array(py, st.enc.num_planes(), |out| {
            st.enc.write_planes_u8(&mut scratch, out)
        })
    }

    #[getter]
    fn num_planes(&self) -> usize {
        self.lock().enc.num_planes()
    }

    /// Feature-set version (`FEATURES_VERSION`).
    #[getter]
    fn version(&self) -> u32 {
        fow_data::FEATURES_VERSION
    }

    /// `"v1"`, or `"v1+<extra>"` with extra planes.
    #[getter]
    fn version_id(&self) -> String {
        self.lock().enc.version_id()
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
            st.enc.version_id(),
            if st.started { color_name(st.enc.color()) } else { "unset" },
            st.enc.current().map_or("-".to_string(), |o| o.ply.to_string())
        )
    }
}
