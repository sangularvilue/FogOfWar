//! `Observation`: everything one player knows at one moment. The only game
//! information a playing agent may receive.

use fow_core::encode::{self, orient, try_move_to_action};
use fow_core::{
    legal_action_mask, observation_planes, square_name, Color, Observation, Piece, PieceKind,
    NUM_ACTIONS, NUM_PLANES,
};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::codec::{decode_observation, encode_observation};
use crate::outcome::{reason_str, result_str, PyOutcome};
use crate::tensors::bool_grid;
use crate::util::{color_name, piece_letter, square_arg, square_names, uci_arg};

/// One player's view of the game (immutable). Produced only by the referee
/// (`Game.observation`) or by unpickling / `Observation.from_bytes`.
///
/// Board arrays are in the observer's orientation: shape `(…, 8, 8)` indexed
/// `[rank, file]`, rank 0 = the observer's back rank (rows are flipped for
/// Black), file 0 = the a-file (files are never mirrored). Square names and
/// UCI strings are always absolute (`"e4"` is e4 for both colours).
#[pyclass(name = "Observation", module = "fogchess._fogchess", frozen, eq, hash)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PyObservation {
    inner: Observation,
}

impl PyObservation {
    pub fn new(inner: Observation) -> Self {
        PyObservation { inner }
    }

    /// The wrapped Rust observation (for Rust-side agents in this crate).
    pub fn inner(&self) -> &Observation {
        &self.inner
    }
}

/// Fills a fresh NumPy array of `shape` from a writer callback.
pub(crate) fn new_f32_array3<'py>(
    py: Python<'py>,
    shape: [usize; 3],
    fill: impl FnOnce(&mut [f32]),
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let arr = PyArray3::<f32>::zeros(py, shape, false);
    {
        let mut rw = arr.readwrite();
        fill(rw.as_slice_mut()?);
    }
    Ok(arr)
}

pub(crate) fn mask_array<'py>(
    py: Python<'py>,
    obs: &Observation,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let arr = PyArray1::<bool>::zeros(py, NUM_ACTIONS, false);
    {
        let mut rw = arr.readwrite();
        legal_action_mask(obs, rw.as_slice_mut()?);
    }
    Ok(arr)
}

fn pieces_dict<'py>(
    py: Python<'py>,
    color: Color,
    boards: &[u64; 6],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for k in PieceKind::ALL {
        for sq in fow_core::bitboard::squares_of(boards[k.index()]) {
            d.set_item(square_name(sq), piece_letter(Piece::new(color, k)))?;
        }
    }
    Ok(d)
}

fn opt_square(sq: Option<u8>) -> Option<String> {
    sq.map(square_name)
}

/// Multi-line ASCII board of `obs` from the observer's side (own back rank
/// at the bottom, files a..h left to right — the orientation of `planes()`):
/// FEN letters for known pieces, `·` for visible empty squares, `?` for fog.
pub fn ascii_board(obs: &Observation) -> String {
    let c = obs.observer;
    let mut s = String::new();
    for row in (0..8u8).rev() {
        // `row` is the rank from the observer's side; map back to the real square.
        let real_rank = orient(row * 8, c) / 8;
        s.push_str(&format!("{} ", real_rank + 1));
        for file in 0..8u8 {
            let sq = real_rank * 8 + file;
            let ch = match obs.known_piece_at(sq) {
                Some(p) => p.to_fen_char(),
                None if obs.visible & (1u64 << sq) != 0 => '·',
                None => '?',
            };
            s.push(ch);
            if file < 7 {
                s.push(' ');
            }
        }
        s.push('\n');
    }
    s.push_str("  a b c d e f g h");
    s
}

#[pymethods]
impl PyObservation {
    /// 0 (white) or 1 (black): whose view this is.
    #[getter]
    fn observer(&self) -> usize {
        self.inner.observer.index()
    }

    #[getter]
    fn side_to_move(&self) -> usize {
        self.inner.side_to_move.index()
    }

    /// Plies played so far (0 at the start).
    #[getter]
    fn ply(&self) -> u32 {
        self.inner.ply
    }

    #[getter]
    fn is_my_turn(&self) -> bool {
        self.inner.is_my_turn()
    }

    /// True once the game is over (`outcome is not None`).
    #[getter]
    fn is_terminal(&self) -> bool {
        self.inner.outcome.is_some()
    }

    /// Visible squares as a bool array `(8, 8)` in observer orientation.
    #[getter]
    fn visible<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let grid = bool_grid(self.inner.visible, self.inner.observer);
        let arr = PyArray2::<bool>::zeros(py, [8, 8], false);
        arr.readwrite().as_slice_mut()?.copy_from_slice(&grid);
        Ok(arr)
    }

    /// Visible squares as absolute names, in square order a1, b1, …, h8.
    fn visible_squares(&self) -> Vec<String> {
        square_names(self.inner.visible)
    }

    /// Whether the (absolute) square is visible to the observer.
    fn is_visible(&self, square: &str) -> PyResult<bool> {
        Ok(self.inner.visible & (1u64 << square_arg(square)?) != 0)
    }

    /// `{square: FEN letter}` of the observer's own pieces (always fully known).
    fn own_pieces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pieces_dict(py, self.inner.observer, &self.inner.own)
    }

    /// `{square: FEN letter}` of enemy pieces on visible squares.
    fn visible_enemy_pieces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pieces_dict(py, !self.inner.observer, &self.inner.enemy_visible)
    }

    /// FEN letter of a known piece on `square`, None if empty *or hidden*
    /// (check `is_visible` to tell them apart).
    fn known_piece_at(&self, square: &str) -> PyResult<Option<String>> {
        Ok(self
            .inner
            .known_piece_at(square_arg(square)?)
            .map(piece_letter))
    }

    /// `(kingside, queenside)`: the observer still holds these castling rights.
    #[getter]
    fn own_castling(&self) -> (bool, bool) {
        let [k, q] = self.inner.own_castling;
        (k, q)
    }

    /// `(kingside, queenside)`: castling would be legal now if the observer were to move.
    #[getter]
    fn castle_legal(&self) -> (bool, bool) {
        let [k, q] = self.inner.castle_legal;
        (k, q)
    }

    /// En-passant destination (absolute name), only when the observer is to
    /// move and can capture en passant.
    #[getter]
    fn ep_square(&self) -> Option<String> {
        opt_square(self.inner.ep_square)
    }

    /// UCI of the observer's own move iff this observation immediately follows it.
    #[getter]
    fn last_own_move(&self) -> Option<String> {
        self.inner.last_own_move.map(|m| m.to_uci())
    }

    #[getter]
    fn outcome(&self) -> Option<PyOutcome> {
        self.inner.outcome.map(PyOutcome::new)
    }

    /// Raw bitboards (absolute squares, bit i = square i, a1 = 0):
    /// `(visible, own[6], enemy_visible[6])`, piece order P,N,B,R,Q,K.
    fn bitboards(&self) -> (u64, [u64; 6], [u64; 6]) {
        (self.inner.visible, self.inner.own, self.inner.enemy_visible)
    }

    /// NN input planes, float32 `(16, 8, 8)`: 0–5 own P,N,B,R,Q,K; 6–11
    /// visible enemy P..K; 12 visible mask; 13/14 own kingside/queenside
    /// castling right (constant planes); 15 all ones.
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        new_f32_array3(py, [NUM_PLANES, 8, 8], |out| {
            observation_planes(&self.inner, out)
        })
    }

    /// The observer's legal moves (UCI), a function of the observation alone.
    /// When it is not the observer's turn these are the moves it would have
    /// if it were to move (no en passant). Not emptied when the game is over.
    fn legal_moves(&self) -> Vec<String> {
        self.inner
            .legal_moves()
            .iter()
            .map(|m| m.to_uci())
            .collect()
    }

    /// Action indices of `legal_moves()`, sorted.
    fn legal_actions(&self) -> Vec<usize> {
        encode::legal_actions(&self.inner)
    }

    /// Bool array `(4672,)`, True exactly at `legal_actions()`.
    fn legal_action_mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        mask_array(py, &self.inner)
    }

    /// Decodes an action index (from the observer's perspective) to UCI.
    /// Returns None if the action does not denote a move on the board, or,
    /// with `legal_only=True`, if it is not one of `legal_moves()`. Queen-like
    /// moves of an own pawn to the last rank decode as queen promotions.
    #[pyo3(signature = (action, legal_only = false))]
    fn action_to_move(&self, action: i64, legal_only: bool) -> Option<String> {
        let a = usize::try_from(action).ok()?;
        let m = encode::action_to_move(a, &self.inner)?;
        if legal_only && !self.inner.legal_moves().contains(&m) {
            return None;
        }
        Some(m.to_uci())
    }

    /// Action index of a UCI move played by the observer (legality is not
    /// checked). Raises ValueError for malformed or unencodable moves.
    fn move_to_action(&self, uci: &str) -> PyResult<usize> {
        let m = uci_arg(uci)?;
        try_move_to_action(m, self.inner.observer)
            .ok_or_else(|| PyValueError::new_err(format!("move {uci} has no action encoding")))
    }

    /// Equality of every field except `ply`, `last_own_move` and `outcome`
    /// (the belief-consistency test of DESIGN.md §3).
    fn same_info(&self, other: &Bound<'_, PyObservation>) -> bool {
        self.inner.same_info(&other.get().inner)
    }

    /// Compact versioned encoding (115 bytes); inverse of `from_bytes`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &encode_observation(&self.inner))
    }

    /// Decodes `to_bytes()` output. Raises ValueError on malformed input.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<PyObservation> {
        decode_observation(data)
            .map(PyObservation::new)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let ctor = py.get_type::<PyObservation>().getattr("from_bytes")?;
        let data = PyBytes::new(py, &encode_observation(&slf.get().inner));
        PyTuple::new(py, [ctor.into_any(), PyTuple::new(py, [data])?.into_any()])
    }

    fn __copy__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: PyRef<'py, Self>, _memo: &Bound<'py, PyAny>) -> PyRef<'py, Self> {
        slf
    }

    fn __repr__(&self) -> String {
        let o = &self.inner;
        let flag = |b: bool, ch: char| if b { ch } else { '-' };
        format!(
            "Observation(observer={}, side_to_move={}, ply={}, my_turn={}, last_own_move={}, outcome={})\n{}\n\
             castling rights: {}{}  castling legal now: {}{}  ep: {}",
            color_name(o.observer),
            color_name(o.side_to_move),
            o.ply,
            if o.is_my_turn() { "True" } else { "False" },
            o.last_own_move.map_or("None".to_string(), |m| m.to_uci()),
            o.outcome.map_or("None".to_string(), |x| format!("{} ({})", result_str(x), reason_str(x))),
            ascii_board(o),
            flag(o.own_castling[0], 'K'),
            flag(o.own_castling[1], 'Q'),
            flag(o.castle_legal[0], 'K'),
            flag(o.castle_legal[1], 'Q'),
            o.ep_square.map_or("-".to_string(), square_name),
        )
    }
}
