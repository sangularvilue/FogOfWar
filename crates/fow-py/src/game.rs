//! `Game`: the referee. Holds the true position; **never hand it to an agent**.

use fow_core::encode::try_move_to_action;
use fow_core::{Color, Game, Move, Position};
use numpy::PyArray3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::observation::{new_f32_array3, PyObservation};
use crate::outcome::{result_str, PyOutcome};
use crate::tensors::{
    hidden_enemy_planes, true_board_planes, HIDDEN_ENEMY_PLANES, TRUE_BOARD_PLANES,
};
use crate::util::{
    color_arg, color_name, piece_letter, square_arg, uci_arg, uci_list, IllegalMoveError,
};

/// The referee: true position, move history, legality and adjudication.
///
/// REFEREE ONLY — a `Game` (and everything it returns except `Observation`s
/// and the public outcome) reveals hidden information. Give playing agents
/// only `game.observation(color)`.
#[pyclass(name = "Game", module = "fogchess._fogchess")]
#[derive(Clone)]
pub struct PyGame {
    inner: Game,
}

impl PyGame {
    pub fn from_game(inner: Game) -> Self {
        PyGame { inner }
    }

    /// The wrapped referee (Rust side only).
    pub fn inner(&self) -> &Game {
        &self.inner
    }

    /// Plays `m` for the side to move, mapping errors to `IllegalMoveError`.
    pub fn push_move(&mut self, m: Move) -> PyResult<()> {
        self.inner
            .push(m)
            .map_err(|e| IllegalMoveError::new_err(e.to_string()))
    }

    fn build(fen: Option<&str>, max_plies: Option<u32>) -> PyResult<Game> {
        let g = match fen {
            Some(f) => Game::from_fen(f).map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => Game::new(),
        };
        Ok(match max_plies {
            Some(n) => g.with_max_plies(n),
            None => g,
        })
    }

    fn position(&self) -> &Position {
        self.inner.position()
    }
}

#[pymethods]
impl PyGame {
    /// `Game(fen=None, max_plies=None)`: a new game from the standard start
    /// position or from `fen`; `max_plies` ends the game as a draw with
    /// reason `"max_plies"` (truncation) after that many plies.
    #[new]
    #[pyo3(signature = (fen = None, max_plies = None))]
    fn py_new(fen: Option<&str>, max_plies: Option<u32>) -> PyResult<Self> {
        Ok(PyGame {
            inner: Self::build(fen, max_plies)?,
        })
    }

    /// Replays UCI `moves` from `fen` (default: start position).
    #[staticmethod]
    #[pyo3(signature = (moves, fen = None, max_plies = None))]
    fn from_moves(moves: Vec<String>, fen: Option<&str>, max_plies: Option<u32>) -> PyResult<Self> {
        let mut g = PyGame {
            inner: Self::build(fen, max_plies)?,
        };
        for m in &moves {
            g.push(m)?;
        }
        Ok(g)
    }

    /// FEN of the true position. REFEREE ONLY.
    fn fen(&self) -> String {
        self.position().to_fen()
    }

    /// FEN of the position the game started from.
    fn start_fen(&self) -> String {
        self.inner.start_position().to_fen()
    }

    /// Side to move: 0 (white) or 1 (black).
    #[getter]
    fn turn(&self) -> usize {
        self.inner.side_to_move().index()
    }

    /// Plies played so far.
    #[getter]
    fn ply(&self) -> u32 {
        self.inner.ply()
    }

    #[getter]
    fn max_plies(&self) -> Option<u32> {
        self.inner.max_plies()
    }

    /// Plies since the last capture or pawn move. REFEREE ONLY.
    #[getter]
    fn halfmove_clock(&self) -> u32 {
        self.position().halfmove_clock()
    }

    /// Occurrences of the current position so far (including now). REFEREE ONLY.
    fn repetition_count(&self) -> usize {
        self.inner.repetition_count()
    }

    /// Legal moves (UCI) of the side to move; empty once the game is over.
    fn legal_moves(&self) -> Vec<String> {
        uci_list(&self.inner.legal_moves())
    }

    /// Action indices (side to move's perspective) of `legal_moves()`, sorted.
    fn legal_actions(&self) -> Vec<usize> {
        let stm = self.inner.side_to_move();
        let mut v: Vec<usize> = self
            .inner
            .legal_moves()
            .iter()
            .filter_map(|&m| try_move_to_action(m, stm))
            .collect();
        v.sort_unstable();
        v
    }

    /// Plays a UCI move for the side to move. Raises ValueError for malformed
    /// UCI and IllegalMoveError (a ValueError) for illegal moves / game over.
    fn push(&mut self, uci: &str) -> PyResult<()> {
        let m = uci_arg(uci)?;
        self.push_move(m)
    }

    /// Plays the legal move with action index `action` (side to move's
    /// perspective) and returns its UCI. Raises IllegalMoveError otherwise.
    fn push_action(&mut self, action: i64) -> PyResult<String> {
        if self.inner.is_over() {
            return Err(IllegalMoveError::new_err(format!(
                "action {action} played after the game ended"
            )));
        }
        let stm = self.inner.side_to_move();
        let found = usize::try_from(action).ok().and_then(|a| {
            self.inner
                .legal_moves()
                .iter()
                .copied()
                .find(|&m| try_move_to_action(m, stm) == Some(a))
        });
        match found {
            Some(m) => {
                self.push_move(m)?;
                Ok(m.to_uci())
            }
            None => Err(IllegalMoveError::new_err(format!(
                "action {action} is not a legal move for {}",
                color_name(stm)
            ))),
        }
    }

    /// `color`'s observation of the current state — the only thing to give
    /// to that player.
    fn observation(&self, color: i64) -> PyResult<PyObservation> {
        Ok(PyObservation::new(
            self.inner.observation(color_arg(color)?),
        ))
    }

    /// `(white_observation, black_observation)`.
    fn observations(&self) -> (PyObservation, PyObservation) {
        (
            PyObservation::new(self.inner.observation(Color::White)),
            PyObservation::new(self.inner.observation(Color::Black)),
        )
    }

    /// None while the game is running.
    #[getter]
    fn outcome(&self) -> Option<PyOutcome> {
        self.inner.outcome().map(PyOutcome::new)
    }

    fn is_over(&self) -> bool {
        self.inner.is_over()
    }

    /// `"1-0"`, `"0-1"`, `"1/2-1/2"`, or None while running.
    fn result(&self) -> Option<&'static str> {
        self.inner.outcome().map(result_str)
    }

    /// Moves played so far (UCI). REFEREE ONLY (contains the opponent's moves).
    fn moves(&self) -> Vec<String> {
        uci_list(self.inner.moves())
    }

    fn copy(&self) -> PyGame {
        self.clone()
    }

    fn __copy__(&self) -> PyGame {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> PyGame {
        self.clone()
    }

    /// FEN letter of the piece on `square`, or None. REFEREE ONLY.
    fn piece_at(&self, square: &str) -> PyResult<Option<String>> {
        Ok(self
            .position()
            .piece_at(square_arg(square)?)
            .map(piece_letter))
    }

    /// `{square: FEN letter}` of every piece on the true board. REFEREE ONLY.
    fn board<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for sq in 0..64u8 {
            if let Some(p) = self.position().piece_at(sq) {
                d.set_item(fow_core::square_name(sq), piece_letter(p))?;
            }
        }
        Ok(d)
    }

    /// REFEREE / TRAINING-LABEL ONLY — never an agent input. One-hot float32
    /// `(12, 8, 8)` of the true board from `color`'s perspective (own pieces
    /// 0–5, enemy pieces 6–11, P,N,B,R,Q,K), same orientation as
    /// `Observation.planes()`. Target for a belief head.
    fn true_board_planes<'py>(
        &self,
        py: Python<'py>,
        color: i64,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let c = color_arg(color)?;
        new_f32_array3(py, [TRUE_BOARD_PLANES, 8, 8], |out| {
            true_board_planes(self.position(), c, out)
        })
    }

    /// REFEREE / TRAINING-LABEL ONLY. Float32 `(6, 8, 8)`: enemy pieces
    /// (P..K) of `color` standing on squares `color` cannot see.
    fn hidden_enemy_planes<'py>(
        &self,
        py: Python<'py>,
        color: i64,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let c = color_arg(color)?;
        let visible = self.position().visible(c);
        new_f32_array3(py, [HIDDEN_ENEMY_PLANES, 8, 8], |out| {
            hidden_enemy_planes(self.position(), visible, c, out)
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let ctor = py.get_type::<PyGame>().getattr("from_moves")?;
        let g = slf.borrow();
        let args = (g.moves(), g.start_fen(), g.inner.max_plies()).into_pyobject(py)?;
        PyTuple::new(py, [ctor.into_any(), args.into_any()])
    }

    fn __repr__(&self) -> String {
        let outcome = match self.inner.outcome() {
            Some(o) => format!("{} ({})", result_str(o), crate::outcome::reason_str(o)),
            None => "None".to_string(),
        };
        format!(
            "Game[REFEREE VIEW: true board, never show to an agent]\n{}\nply={} turn={} outcome={}",
            self.position(),
            self.inner.ply(),
            color_name(self.inner.side_to_move()),
            outcome
        )
    }
}
