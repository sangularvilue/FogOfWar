//! Batched encoders: one call encodes many observations (the GIL is
//! released while encoding large batches).

use fow_core::{legal_action_mask, observation_planes, Observation, NUM_ACTIONS, NUM_PLANES};
use numpy::{PyArray2, PyArray4, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::observation::PyObservation;

/// Batches at least this large are encoded with the GIL released.
const DETACH_THRESHOLD: usize = 32;

fn collect(observations: &Bound<'_, PyAny>) -> PyResult<Vec<Observation>> {
    let mut v = Vec::with_capacity(observations.len().unwrap_or(0));
    for item in observations.try_iter()? {
        let item = item?;
        let obs = item.cast::<PyObservation>()?;
        v.push(obs.get().inner().clone());
    }
    Ok(v)
}

fn maybe_detach<T: Send>(py: Python<'_>, n: usize, f: impl FnOnce() -> T + Send) -> T {
    if n >= DETACH_THRESHOLD {
        py.detach(f)
    } else {
        f()
    }
}

fn planes_into(obs: &[Observation], out: &mut [f32]) {
    const N: usize = NUM_PLANES * 64;
    for (o, chunk) in obs.iter().zip(out.chunks_exact_mut(N)) {
        observation_planes(o, chunk);
    }
}

fn masks_into(obs: &[Observation], out: &mut [bool]) {
    for (o, chunk) in obs.iter().zip(out.chunks_exact_mut(NUM_ACTIONS)) {
        legal_action_mask(o, chunk);
    }
}

fn check_out_shape(actual: &[usize], expected: &[usize]) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "out has shape {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn planes_array<'py>(
    py: Python<'py>,
    obs: &[Observation],
    out: Option<Bound<'py, PyArray4<f32>>>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let shape = [obs.len(), NUM_PLANES, 8, 8];
    let arr = match out {
        Some(a) => {
            check_out_shape(a.shape(), &shape)?;
            a
        }
        None => PyArray4::<f32>::zeros(py, shape, false),
    };
    {
        let mut rw = arr.try_readwrite()?;
        let buf = rw.as_slice_mut()?;
        maybe_detach(py, obs.len(), || planes_into(obs, buf));
    }
    Ok(arr)
}

fn masks_array<'py>(
    py: Python<'py>,
    obs: &[Observation],
    out: Option<Bound<'py, PyArray2<bool>>>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let shape = [obs.len(), NUM_ACTIONS];
    let arr = match out {
        Some(a) => {
            check_out_shape(a.shape(), &shape)?;
            a
        }
        None => PyArray2::<bool>::zeros(py, shape, false),
    };
    {
        let mut rw = arr.try_readwrite()?;
        let buf = rw.as_slice_mut()?;
        maybe_detach(py, obs.len(), || masks_into(obs, buf));
    }
    Ok(arr)
}

/// `stack_planes(observations, out=None) -> float32 array (N, 16, 8, 8)`:
/// the `planes()` of every observation in an iterable, stacked. `out`, if
/// given, must be a writable C-contiguous float32 array of exactly that
/// shape; it is overwritten and returned (reusing a buffer avoids the cost
/// of allocating fresh memory every batch).
#[pyfunction]
#[pyo3(signature = (observations, out = None))]
pub fn stack_planes<'py>(
    py: Python<'py>,
    observations: &Bound<'py, PyAny>,
    out: Option<Bound<'py, PyArray4<f32>>>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    planes_array(py, &collect(observations)?, out)
}

/// `stack_masks(observations, out=None) -> bool array (N, 4672)`: the
/// `legal_action_mask()` of every observation in an iterable, stacked.
/// `out`: optional writable C-contiguous bool array of exactly that shape.
#[pyfunction]
#[pyo3(signature = (observations, out = None))]
pub fn stack_masks<'py>(
    py: Python<'py>,
    observations: &Bound<'py, PyAny>,
    out: Option<Bound<'py, PyArray2<bool>>>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    masks_array(py, &collect(observations)?, out)
}

/// `encode_batch(observations, planes_out=None, masks_out=None) ->
/// (planes (N,16,8,8), masks (N,4672))`: both encodings in one call.
#[pyfunction]
#[pyo3(signature = (observations, planes_out = None, masks_out = None))]
#[allow(clippy::type_complexity)]
pub fn encode_batch<'py>(
    py: Python<'py>,
    observations: &Bound<'py, PyAny>,
    planes_out: Option<Bound<'py, PyArray4<f32>>>,
    masks_out: Option<Bound<'py, PyArray2<bool>>>,
) -> PyResult<(Bound<'py, PyArray4<f32>>, Bound<'py, PyArray2<bool>>)> {
    let obs = collect(observations)?;
    Ok((
        planes_array(py, &obs, planes_out)?,
        masks_array(py, &obs, masks_out)?,
    ))
}
