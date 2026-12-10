//! `Outcome`: how a finished game ended.

use fow_core::{Color, DrawReason, Outcome};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::util::color_arg;

/// Reason strings, as exposed to Python.
pub const KING_CAPTURED: &str = "king_captured";
pub const FIFTY_MOVE: &str = "fifty_move";
pub const REPETITION: &str = "repetition";
pub const NO_LEGAL_MOVES: &str = "no_legal_moves";
pub const MAX_PLIES: &str = "max_plies";

/// How a finished game ended (public information: both players learn it).
///
/// Attributes: `winner` (0 = white, 1 = black, None for draws), `reason`
/// (`"king_captured"`, `"fifty_move"`, `"repetition"`, `"no_legal_moves"`,
/// `"max_plies"`), `result` (`"1-0"`, `"0-1"`, `"1/2-1/2"`), `is_draw`,
/// `is_truncation` (draw by the configured ply cap — treat as truncation,
/// not as a real draw, when training).
#[pyclass(name = "Outcome", module = "fogchess._fogchess", frozen, eq, hash)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PyOutcome {
    pub inner: Outcome,
}

impl PyOutcome {
    pub fn new(inner: Outcome) -> Self {
        PyOutcome { inner }
    }
}

/// `"1-0"`, `"0-1"` or `"1/2-1/2"`.
pub fn result_str(o: Outcome) -> &'static str {
    match o.winner() {
        Some(Color::White) => "1-0",
        Some(Color::Black) => "0-1",
        None => "1/2-1/2",
    }
}

pub fn reason_str(o: Outcome) -> &'static str {
    match o {
        Outcome::Win { .. } => KING_CAPTURED,
        Outcome::Draw(DrawReason::FiftyMove) => FIFTY_MOVE,
        Outcome::Draw(DrawReason::Repetition) => REPETITION,
        Outcome::Draw(DrawReason::NoLegalMoves) => NO_LEGAL_MOVES,
        Outcome::Draw(DrawReason::MaxPlies) => MAX_PLIES,
    }
}

#[pymethods]
impl PyOutcome {
    /// `Outcome(winner, reason)`; mainly for unpickling and tests.
    #[new]
    #[pyo3(signature = (winner, reason))]
    fn py_new(winner: Option<i64>, reason: &str) -> PyResult<Self> {
        let inner = match (winner, reason) {
            (Some(w), KING_CAPTURED) => Outcome::Win {
                winner: color_arg(w)?,
            },
            (None, FIFTY_MOVE) => Outcome::Draw(DrawReason::FiftyMove),
            (None, REPETITION) => Outcome::Draw(DrawReason::Repetition),
            (None, NO_LEGAL_MOVES) => Outcome::Draw(DrawReason::NoLegalMoves),
            (None, MAX_PLIES) => Outcome::Draw(DrawReason::MaxPlies),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "invalid outcome: winner={winner:?}, reason={reason:?}"
                )))
            }
        };
        Ok(PyOutcome { inner })
    }

    /// 0 (white), 1 (black) or None (draw).
    #[getter]
    fn winner(&self) -> Option<usize> {
        self.inner.winner().map(Color::index)
    }

    #[getter]
    fn reason(&self) -> &'static str {
        reason_str(self.inner)
    }

    /// `"1-0"`, `"0-1"` or `"1/2-1/2"`.
    #[getter]
    fn result(&self) -> &'static str {
        result_str(self.inner)
    }

    #[getter]
    fn is_draw(&self) -> bool {
        self.inner.is_draw()
    }

    /// True for a draw by the configured ply cap (`max_plies`).
    #[getter]
    fn is_truncation(&self) -> bool {
        self.inner == Outcome::Draw(DrawReason::MaxPlies)
    }

    /// 1.0 win, 0.5 draw, 0.0 loss from `color`'s point of view.
    fn score_for(&self, color: i64) -> PyResult<f32> {
        Ok(self.inner.score_for(color_arg(color)?))
    }

    /// +1 win, 0 draw, −1 loss from `color`'s point of view.
    fn reward_for(&self, color: i64) -> PyResult<f32> {
        Ok(2.0 * self.inner.score_for(color_arg(color)?) - 1.0)
    }

    /// `{"winner": ..., "reason": ..., "result": ...}`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("winner", self.winner())?;
        d.set_item("reason", self.reason())?;
        d.set_item("result", self.result())?;
        Ok(d)
    }

    fn __getnewargs__(&self) -> (Option<usize>, &'static str) {
        (self.winner(), self.reason())
    }

    fn __repr__(&self) -> String {
        let w = match self.winner() {
            Some(w) => w.to_string(),
            None => "None".to_string(),
        };
        format!(
            "Outcome(winner={w}, reason='{}', result='{}')",
            self.reason(),
            self.result()
        )
    }
}
