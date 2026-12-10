//! `Tokenizer`, `decode_tokens`, `replay_games`: the raw observation-stream
//! tokens of `fow-data::tokens` (token format v1) for sequence models.

use std::sync::{Mutex, MutexGuard};

use fow_core::{Color, Observation};
use fow_data::datagen::outcome_code;
use fow_data::tokens::{self, replay_game, Token, Tokenizer, TOKEN_FIELDS};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::agents::observation_arg;
use crate::observation::PyObservation;
use crate::util::{color_arg, color_name};

fn rows_array<'py>(py: Python<'py>, toks: &[Token]) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let mut flat = Vec::with_capacity(toks.len() * TOKEN_FIELDS);
    tokens::to_rows(toks, &mut flat);
    PyArray1::from_vec(py, flat).reshape([toks.len(), TOKEN_FIELDS])
}

struct State {
    tok: Tokenizer,
    started: bool,
}

/// `Tokenizer(color=None)`: one player's observation stream as tokens
/// (token format `TOKEN_FORMAT_VERSION`; `python/fogchess/seq/README.md`).
///
/// Call `reset(color)` at the start of a game (or pass the colour to the
/// constructor; otherwise the first observation sets it), then
/// `observe(obs)` with **every** observation of that player, in order (the
/// start observation and the one after every ply, own plies included).
/// `observe` returns the new tokens as int32 rows `(k, TOKEN_FIELDS)`:
/// one row per square whose content changed (ascending oriented square),
/// then one step row. The tokens are a pure function of the observations.
#[pyclass(name = "Tokenizer", module = "fogchess._fogchess", frozen)]
pub struct PyTokenizer {
    state: Mutex<State>,
}

impl PyTokenizer {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyTokenizer {
    #[new]
    #[pyo3(signature = (color = None))]
    fn py_new(color: Option<i64>) -> PyResult<Self> {
        let (c, started) = match color {
            Some(c) => (color_arg(c)?, true),
            None => (Color::White, false),
        };
        Ok(PyTokenizer {
            state: Mutex::new(State {
                tok: Tokenizer::new(c),
                started,
            }),
        })
    }

    /// Forgets everything; a new stream for `color`.
    fn reset(&self, color: i64) -> PyResult<()> {
        let c = color_arg(color)?;
        let mut st = self.lock();
        st.tok.reset(c);
        st.started = true;
        Ok(())
    }

    /// Tokens of the next observation (this player's own): int32 `(k, 8)`.
    fn observe<'py>(
        &self,
        py: Python<'py>,
        obs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let o = observation_arg(obs, "Tokenizer.observe")?;
        let mut st = self.lock();
        if !st.started {
            st.tok.reset(o.observer);
            st.started = true;
        }
        if o.observer != st.tok.color() {
            return Err(PyValueError::new_err(format!(
                "Tokenizer for {} given {}'s observation",
                color_name(st.tok.color()),
                color_name(o.observer)
            )));
        }
        let toks = st.tok.tokens(&o);
        rows_array(py, &toks)
    }

    /// Oriented square contents after the latest observation, uint8
    /// `(8, 8)` `[rank, file]` (all 0 = fogged before the first).
    fn board<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let b = *self.lock().tok.board();
        PyArray1::from_vec(py, b.to_vec()).reshape([8, 8])
    }

    /// Colour of the player (None until set).
    #[getter]
    fn color(&self) -> Option<usize> {
        let st = self.lock();
        st.started.then(|| st.tok.color().index())
    }

    /// Observations processed since the last reset.
    #[getter]
    fn observations(&self) -> usize {
        self.lock().tok.observations()
    }

    fn __repr__(&self) -> String {
        let st = self.lock();
        format!(
            "Tokenizer(v{}, color={}, observations={})",
            tokens::TOKEN_FORMAT_VERSION,
            if st.started {
                color_name(st.tok.color())
            } else {
                "unset"
            },
            st.tok.observations()
        )
    }
}

/// `decode_tokens(rows, color=None) -> list[Observation]`: the inverse of
/// `Tokenizer` — every observation of a token stream (one per step row),
/// rebuilt exactly. `rows`: int32 `(T, 8)` from the start of a stream;
/// `color` is optional (the start row says).
#[pyfunction]
#[pyo3(signature = (rows, color = None))]
pub fn decode_tokens(
    rows: PyReadonlyArray2<'_, i32>,
    color: Option<i64>,
) -> PyResult<Vec<PyObservation>> {
    let arr = rows.as_array();
    if arr.ncols() != TOKEN_FIELDS {
        return Err(PyValueError::new_err(format!(
            "rows must have {TOKEN_FIELDS} columns"
        )));
    }
    let c = color.map(color_arg).transpose()?;
    let flat: Vec<i32> = arr.iter().copied().collect();
    let toks = tokens::from_rows(&flat).map_err(PyValueError::new_err)?;
    let obs: Vec<Observation> = tokens::decode(&toks, c).map_err(PyValueError::new_err)?;
    Ok(obs.into_iter().map(PyObservation::new).collect())
}

fn put<'py, T: numpy::Element>(d: &Bound<'py, PyDict>, key: &str, v: Vec<T>) -> PyResult<()> {
    d.set_item(key, PyArray1::from_vec(d.py(), v))
}

/// `replay_games(actions, offsets, max_plies=300) -> dict`: replays games
/// from the standard initial position and returns both players' token
/// streams plus what training needs per decision. The GIL is released.
///
/// Input: `actions` int16/uint16-compatible int array (concatenated move
/// lists; each move is a 4672 action in the **mover's** orientation, as in
/// `generate_games` data), `offsets` int64 `(G+1,)` (game `g` is
/// `actions[offsets[g]:offsets[g+1]]`), `max_plies` the generation cap
/// (needed to reproduce max-plies draws; None = no cap).
///
/// Output (S = 2G streams, stream `2g + c` is colour `c` of game `g`; N =
/// total plies, one decision per ply):
/// `tokens` int32 `(T, 8)`, `stream_offsets` int64 `(S+1,)`;
/// per decision `decision_stream` int64, `decision_token` int32 (index of
/// the decision's step token inside its stream), `color` uint8, `ply`
/// uint16, `game` int64, `legal_offsets` int64 `(N+1,)` / `legal_actions`
/// int16 (sorted legal actions of the mover, from its observation alone),
/// `hidden_label` uint8 `(N, 8, 8)` (TRUE board in the mover's
/// orientation, 0 empty/own, 1–6 enemy P..K — a LABEL, never an input),
/// `hidden_mask` uint64 (bit `sq'` set iff not visible); per game
/// `game_plies` uint16, `game_result` int8 (White's view; 0 if unfinished),
/// `game_reason` uint8 (as `generate_games`; 0 if unfinished).
#[pyfunction]
#[pyo3(signature = (actions, offsets, max_plies = Some(300)))]
pub fn replay_games<'py>(
    py: Python<'py>,
    actions: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
    max_plies: Option<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let acts: Vec<i64> = actions.as_array().iter().copied().collect();
    let offs: Vec<i64> = offsets.as_array().iter().copied().collect();
    if offs.is_empty()
        || offs[0] != 0
        || *offs.last().unwrap() as usize != acts.len()
        || offs.windows(2).any(|w| w[1] < w[0])
    {
        return Err(PyValueError::new_err(
            "offsets must start at 0, be non-decreasing and end at len(actions)",
        ));
    }
    if acts
        .iter()
        .any(|&a| !(0..fow_core::NUM_ACTIONS as i64).contains(&a))
    {
        return Err(PyValueError::new_err("actions must be in 0..4672"));
    }
    #[derive(Default)]
    struct Out {
        tokens: Vec<i32>,
        stream_offsets: Vec<i64>,
        decision_stream: Vec<i64>,
        decision_token: Vec<i32>,
        color: Vec<u8>,
        ply: Vec<u16>,
        game: Vec<i64>,
        legal_offsets: Vec<i64>,
        legal_actions: Vec<i16>,
        hidden_label: Vec<u8>,
        hidden_mask: Vec<u64>,
        game_plies: Vec<u16>,
        game_result: Vec<i8>,
        game_reason: Vec<u8>,
    }
    let out: Result<Out, String> = py.detach(|| {
        let mut o = Out {
            stream_offsets: vec![0],
            legal_offsets: vec![0],
            ..Out::default()
        };
        let mut ntok: i64 = 0;
        for g in 0..offs.len() - 1 {
            let a: Vec<u16> = acts[offs[g] as usize..offs[g + 1] as usize]
                .iter()
                .map(|&x| x as u16)
                .collect();
            let r = replay_game(&a, max_plies).map_err(|e| format!("game {g}: {e}"))?;
            for c in 0..2 {
                tokens::to_rows(&r.tokens[c], &mut o.tokens);
                ntok += r.tokens[c].len() as i64;
                o.stream_offsets.push(ntok);
            }
            let base = *o.legal_offsets.last().unwrap();
            o.legal_offsets
                .extend(r.legal_offsets[1..].iter().map(|&x| base + x as i64));
            o.legal_actions
                .extend(r.legal_actions.iter().map(|&x| x as i16));
            for (i, &m) in r.mover.iter().enumerate() {
                o.decision_stream.push(2 * g as i64 + m.index() as i64);
                o.decision_token.push(r.steps[m.index()][i] as i32);
                o.color.push(m.index() as u8);
                o.ply.push(i as u16);
                o.game.push(g as i64);
            }
            o.hidden_label.extend_from_slice(&r.hidden_label);
            o.hidden_mask.extend_from_slice(&r.hidden_mask);
            o.game_plies.push(r.moves.len() as u16);
            o.game_result
                .push(match r.outcome.and_then(|x| x.winner()) {
                    Some(Color::White) => 1,
                    Some(Color::Black) => -1,
                    None => 0,
                });
            o.game_reason.push(r.outcome.map_or(0, outcome_code));
        }
        Ok(o)
    });
    let o = out.map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    let t = o.tokens.len() / TOKEN_FIELDS;
    d.set_item(
        "tokens",
        PyArray1::from_vec(py, o.tokens).reshape([t, TOKEN_FIELDS])?,
    )?;
    put(&d, "stream_offsets", o.stream_offsets)?;
    put(&d, "decision_stream", o.decision_stream)?;
    put(&d, "decision_token", o.decision_token)?;
    put(&d, "color", o.color)?;
    put(&d, "ply", o.ply)?;
    put(&d, "game", o.game)?;
    put(&d, "legal_offsets", o.legal_offsets)?;
    put(&d, "legal_actions", o.legal_actions)?;
    let n = o.hidden_mask.len();
    d.set_item(
        "hidden_label",
        PyArray1::from_vec(py, o.hidden_label).reshape([n, 8, 8])?,
    )?;
    put(&d, "hidden_mask", o.hidden_mask)?;
    put(&d, "game_plies", o.game_plies)?;
    put(&d, "game_result", o.game_result)?;
    put(&d, "game_reason", o.game_reason)?;
    Ok(d)
}
