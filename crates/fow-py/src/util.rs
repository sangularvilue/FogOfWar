//! Argument conversion and error helpers shared by the bindings.

use fow_core::{parse_square, Bitboard, Color, Move, Piece, Square};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pyo3::create_exception!(
    fogchess._fogchess,
    IllegalMoveError,
    PyValueError,
    "An illegal move or action was pushed, or the game is already over."
);

/// `0`/`1` (also `False`/`True`) to a [`Color`].
pub fn color_arg(c: i64) -> PyResult<Color> {
    match c {
        0 => Ok(Color::White),
        1 => Ok(Color::Black),
        _ => Err(PyValueError::new_err(format!(
            "colour must be 0 (white) or 1 (black), got {c}"
        ))),
    }
}

/// Lower-case colour name used in reprs.
pub fn color_name(c: Color) -> &'static str {
    match c {
        Color::White => "white",
        Color::Black => "black",
    }
}

/// Parses an algebraic square name (`"e4"`).
pub fn square_arg(s: &str) -> PyResult<Square> {
    parse_square(s).ok_or_else(|| PyValueError::new_err(format!("bad square name {s:?}")))
}

/// Parses a UCI move string (`"e2e4"`, `"a7a8n"`).
pub fn uci_arg(s: &str) -> PyResult<Move> {
    Move::from_uci(s).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// FEN letter of a piece as a one-character string.
pub fn piece_letter(p: Piece) -> String {
    p.to_fen_char().to_string()
}

/// UCI strings of a move slice.
pub fn uci_list(moves: &[Move]) -> Vec<String> {
    moves.iter().map(Move::to_uci).collect()
}

/// Squares of a bitboard as names, in index order (a1, b1, …, h8).
pub fn square_names(b: Bitboard) -> Vec<String> {
    fow_core::bitboard::squares_of(b)
        .map(fow_core::square_name)
        .collect()
}
