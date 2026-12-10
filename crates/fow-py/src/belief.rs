//! `Belief`: the fow-belief tracker of the positions consistent with ONE
//! player's own observation stream, with per-square enemy-piece marginals.
//!
//! Like every playing agent it receives only `Observation` objects — and
//! only its own colour's: anything else raises `TypeError` / `ValueError`
//! (it never sees the referee `Game`). Used by the GUI's optional "show my
//! belief" assist, which feeds it the human player's observations only.

use std::sync::{Mutex, MutexGuard};

use fow_belief::{Belief, BeliefConfig, BeliefStatus};
use fow_core::encode::orient;
use fow_core::Color;
use numpy::PyArray3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::agents::observation_arg;
use crate::observation::new_f32_array3;
use crate::util::{color_arg, color_name};

/// Planes of `Belief.marginals()`: enemy P, N, B, R, Q, K, then empty.
pub const MARGINAL_PLANES: usize = 7;

/// `Belief(color, max_states=100000, seed=0)`: the set of positions
/// consistent with `color`'s own observations (exact while it fits under
/// `max_states`, an unbiased weighted sample beyond), weighted by a
/// softmax opponent-move model.
///
/// Feed it every observation of `color`'s stream in order (`update`); the
/// start observation may be fed or not, feeding the current one again is a
/// no-op.
#[pyclass(name = "Belief", module = "fogchess._fogchess", frozen)]
pub struct PyBelief {
    color: Color,
    inner: Mutex<Belief>,
}

impl PyBelief {
    fn lock(&self) -> MutexGuard<'_, Belief> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn status_name(s: BeliefStatus) -> &'static str {
    match s {
        BeliefStatus::Exact => "exact",
        BeliefStatus::Sampled => "sampled",
        BeliefStatus::Approximate => "approximate",
    }
}

#[pymethods]
impl PyBelief {
    #[new]
    #[pyo3(signature = (color, max_states = 100_000, seed = 0))]
    fn py_new(color: i64, max_states: usize, seed: u64) -> PyResult<Self> {
        let c = color_arg(color)?;
        if max_states < 2 {
            return Err(PyValueError::new_err("max_states must be at least 2"));
        }
        let cfg = BeliefConfig {
            max_states,
            seed,
            ..BeliefConfig::default()
        };
        Ok(PyBelief {
            color: c,
            inner: Mutex::new(Belief::new(c, cfg)),
        })
    }

    /// Feeds the next observation of this player's own stream (only
    /// `Observation`s of `color` are accepted). The GIL is released.
    fn update(&self, py: Python<'_>, obs: &Bound<'_, PyAny>) -> PyResult<()> {
        let o = observation_arg(obs, "Belief.update")?;
        if o.observer != self.color {
            return Err(PyValueError::new_err(format!(
                "this Belief tracks {}'s view but was given {}'s observation",
                color_name(self.color),
                color_name(o.observer)
            )));
        }
        py.detach(|| self.lock().update(&o));
        Ok(())
    }

    /// Float32 `(7, 8, 8)` in the observer's orientation (`[plane, rank,
    /// file]`, rank 0 = the observer's back rank): planes 0–5 =
    /// P(enemy pawn/knight/bishop/rook/queen/king on the square), plane 6 =
    /// P(square empty). On visible squares the values are 0/1.
    fn marginals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let m = py.detach(|| self.lock().marginals());
        let c = self.color;
        new_f32_array3(py, [MARGINAL_PLANES, 8, 8], |out| {
            for sq in 0..64u8 {
                let i = orient(sq, c) as usize;
                for k in 0..6 {
                    out[k * 64 + i] = m.piece[k][sq as usize] as f32;
                }
                out[6 * 64 + i] = m.empty[sq as usize] as f32;
            }
        })
    }

    /// Number of positions currently held.
    fn __len__(&self) -> usize {
        self.lock().len()
    }

    /// The tracked player (0 white, 1 black).
    #[getter]
    fn color(&self) -> usize {
        self.color.index()
    }

    /// Ply of the latest observation fed.
    #[getter]
    fn ply(&self) -> u32 {
        self.lock().ply()
    }

    /// `"exact"` (P is the whole information set), `"sampled"` (an
    /// unbiased sample of it: the cap was hit) or `"approximate"` (rebuilt
    /// from the current observation after the sample lost every state).
    #[getter]
    fn status(&self) -> &'static str {
        status_name(self.lock().status())
    }

    /// Shannon entropy of the position weights, in nats.
    fn entropy(&self) -> f64 {
        self.lock().entropy()
    }

    fn __repr__(&self) -> String {
        let b = self.lock();
        format!(
            "Belief(color={}, ply={}, len={}, status={})",
            color_name(self.color),
            b.ply(),
            b.len(),
            status_name(b.status())
        )
    }
}

#[cfg(test)]
mod tests {
    use fow_core::{Game, Move};

    use super::*;

    #[test]
    fn marginals_cover_every_square() {
        let mut game = Game::new();
        let mut b = Belief::new(Color::White, BeliefConfig::default());
        b.update(&game.observation(Color::White));
        for uci in ["e2e4", "h7h6"] {
            game.push(Move::from_uci(uci).unwrap()).unwrap();
            b.update(&game.observation(Color::White));
        }
        let m = b.marginals();
        let own = game
            .observation(Color::White)
            .own
            .iter()
            .fold(0u64, |a, b| a | b);
        for sq in 0..64usize {
            let enemy: f64 = (0..6).map(|k| m.piece[k][sq]).sum();
            let own_p = if own >> sq & 1 == 1 { 1.0 } else { 0.0 };
            assert!(
                (enemy + m.empty[sq] + own_p - 1.0).abs() < 1e-9,
                "square {sq}"
            );
        }
    }
}
