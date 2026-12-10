//! # ⚠ CHEATING ORACLE — REFERENCE CEILING ONLY ⚠
//!
//! **This player sees hidden information.** It searches the *true, full*
//! position, including every piece hidden in the fog. It is NOT a Fog of
//! War player and must **never** be used as one: not in matches reported
//! as engine strength, not as a training opponent presented as fair, not
//! inside any `Agent`. It exists only as an upper-bound reference
//! ("how well could one play with perfect information?"), and every report
//! that includes it must label it as cheating (DESIGN.md §5–§6).
//!
//! It deliberately does not implement any agent trait and takes a
//! `Position` (which only the referee has), so it cannot be plugged into the
//! observation-only agent interface by accident.

use fow_core::{Move, Position};

use crate::eval::Evaluator;
use crate::search::{SearchLimits, SearchResult, Searcher};

/// **CHEATS** (sees the full hidden position). Plain full-information
/// best move: [`Searcher::search`] on the true position.
///
/// Deterministic for depth/node limits if the caller [`Searcher::clear`]s
/// the searcher first.
///
/// # Panics
///
/// If the side to move has no legal move or no king (the game is already
/// over; the referee never asks for a move then).
pub fn choose_move<E: Evaluator>(
    searcher: &mut Searcher<E>,
    pos: &Position,
    limits: &SearchLimits,
) -> Move {
    analyse(searcher, pos, limits)
        .best_move
        .expect("oracle::choose_move: no legal move (game already over)")
}

/// **CHEATS** (sees the full hidden position). Like [`choose_move`] but
/// returns the whole search result (score, PV, ...).
pub fn analyse<E: Evaluator>(
    searcher: &mut Searcher<E>,
    pos: &Position,
    limits: &SearchLimits,
) -> SearchResult {
    searcher.search(pos, limits)
}
