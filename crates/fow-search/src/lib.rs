//! # fow-search — perfect-information search for Fog of War chess
//!
//! An alpha-beta searcher that sees the **whole** board. It is meant to be
//! run inside hypothetical full positions ("worlds") sampled from a belief
//! state (PIMC, DESIGN.md §6 engine E5), and as the cheating reference
//! [`oracle`]. It knows the FoW rules: there is no check, a king can be
//! captured, and capturing it wins at once.
//!
//! * [`Searcher::search`] — iterative deepening PVS with a transposition
//!   table, MVV-LVA/killer/history ordering, late-move reductions and
//!   quiescence; depth / node / time limits.
//! * [`Searcher::score_root_moves`] — the **exact** fixed-depth minimax
//!   score of every legal root move (full window, never a bound), which is
//!   what PIMC averages over worlds.
//! * [`evaluate`] — tapered PeSTO evaluation; the searcher is generic over
//!   an [`Evaluator`] so it can be replaced (e.g. by a network).
//!
//! ```
//! use fow_core::{Move, Position};
//! use fow_search::{score_to_win_prob, SearchConfig, SearchLimits, Searcher, MATE};
//!
//! let mut s = Searcher::new(SearchConfig::default());
//! // 1.c4 d5 2.Qa4 d4?? — White captures the king through the fog.
//! let mut p = Position::startpos();
//! for m in ["c2c4", "d7d5", "d1a4", "d5d4"] {
//!     p.make_move(Move::from_uci(m).unwrap());
//! }
//! s.clear(); // determinism: start from a clean table
//! let r = s.search(&p, &SearchLimits::fixed_depth(4));
//! assert_eq!(r.best_move, Some(Move::from_uci("a4e8").unwrap()));
//! assert_eq!(r.score, MATE);
//!
//! // PIMC: exact scores of every root move (legal-move order) in one world.
//! let scores = s.score_root_moves(&Position::startpos(), 3);
//! assert_eq!(scores.len(), 20);
//! let probs: Vec<f64> = scores.iter().map(|&(_, cp)| score_to_win_prob(cp)).collect();
//! assert!(probs.iter().all(|&p| p > 0.3 && p < 0.7));
//! ```
//!
//! ## Scores
//!
//! Centipawns from the side to move's point of view. A node whose side to
//! move can capture the enemy king scores `MATE - ply` (`ply` = distance
//! from the search root), detected at node entry; so a root position with
//! a king capture available scores [`MATE`], a capture available after one
//! move of ours and one reply scores `MATE - 2`, and a move that leaves our
//! king capturable scores `-(MATE - 1)`. [`is_mate_score`] recognises these.
//!
//! ## Determinism
//!
//! Same position + depth/node limits + fresh (or [`Searcher::clear`]ed)
//! searcher ⇒ identical results, node counts included. Exact-mode scores
//! ([`Searcher::score_root_moves`], [`Searcher::exact_score`]) do not even
//! depend on the searcher's state. Time limits are inherently
//! non-deterministic, but a timed search always completes depth 1 and
//! reports the depth it actually completed — it never silently falls back to
//! something weaker.

pub mod eval;
mod movepick;
pub mod oracle;
mod search;
pub mod tt;

pub use eval::{evaluate, Evaluator, Pesto, Weights};
pub use movepick::see;
pub use search::{SearchConfig, SearchLimits, SearchResult, Searcher, DEFAULT_DEPTH};

/// Score of a position whose side to move can capture the enemy king
/// (at the search root). Deeper captures score `MATE - ply`.
pub const MATE: i32 = 30000;

/// Maximum search ply (main search + extensions + quiescence).
pub const MAX_PLY: usize = 128;

/// Maximum iterative-deepening depth.
pub const MAX_DEPTH: u32 = 64;

/// Scores with absolute value `>= MATE_BOUND` are king-capture scores.
/// Static evaluations are clamped strictly inside `(-MATE_BOUND, MATE_BOUND)`.
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32;

/// Larger than any score.
pub const INF: i32 = MATE + 1;

/// Whether `s` is a king-capture ("mate") score, for either side.
#[inline]
pub fn is_mate_score(s: i32) -> bool {
    s.abs() >= MATE_BOUND
}

/// Number of plies until the king capture for a mate score (`MATE - |s|`),
/// `None` for ordinary scores.
#[inline]
pub fn mate_distance(s: i32) -> Option<u32> {
    is_mate_score(s).then(|| (MATE - s.abs()).max(0) as u32)
}

/// Moves a king-capture score `plies` further away from the root (ordinary
/// scores are unchanged). Relates a root search of a position to the same
/// position searched `plies` deep: e.g. for a root move `m`,
/// `score_root_moves` gives `-mate_ply_shift(exact_score(after m), 1)`.
#[inline]
pub fn mate_ply_shift(s: i32, plies: i32) -> i32 {
    if s >= MATE_BOUND {
        s - plies
    } else if s <= -MATE_BOUND {
        s + plies
    } else {
        s
    }
}

/// Default logistic scale: a 400 cp advantage = 10:1 odds (Elo convention).
pub const DEFAULT_WIN_PROB_SCALE: f64 = 400.0;

/// Expected score (win probability) for the side to move:
/// `1 / (1 + 10^(-cp / 400))`; king-capture scores map to exactly 1.0 / 0.0.
#[inline]
pub fn score_to_win_prob(cp: i32) -> f64 {
    score_to_win_prob_with_scale(cp, DEFAULT_WIN_PROB_SCALE)
}

/// [`score_to_win_prob`] with a configurable scale: `1 / (1 + 10^(-cp /
/// scale))` (`scale` in centipawns per factor-10 of odds; must be > 0).
#[inline]
pub fn score_to_win_prob_with_scale(cp: i32, scale: f64) -> f64 {
    if cp >= MATE_BOUND {
        1.0
    } else if cp <= -MATE_BOUND {
        0.0
    } else {
        1.0 / (1.0 + 10f64.powf(-(cp as f64) / scale))
    }
}

/// Inverse of [`score_to_win_prob_with_scale`] for ordinary scores
/// (`p` is clamped to `(0, 1)`; the result is clamped to the non-mate range).
pub fn win_prob_to_score_with_scale(p: f64, scale: f64) -> i32 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    let cp = -scale * (1.0 / p - 1.0).log10();
    (cp.round() as i64).clamp(-(MATE_BOUND as i64) + 1, MATE_BOUND as i64 - 1) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_prob() {
        assert_eq!(score_to_win_prob(0), 0.5);
        assert_eq!(score_to_win_prob(MATE), 1.0);
        assert_eq!(score_to_win_prob(MATE - 5), 1.0);
        assert_eq!(score_to_win_prob(-MATE), 0.0);
        assert_eq!(score_to_win_prob(-(MATE - 9)), 0.0);
        assert!((score_to_win_prob(400) - 10.0 / 11.0).abs() < 1e-12);
        assert!((score_to_win_prob(-400) - 1.0 / 11.0).abs() < 1e-12);
        assert!(score_to_win_prob(3000) < 1.0 && score_to_win_prob(-3000) > 0.0);
        for cp in [-1500, -300, -1, 0, 7, 250, 2000] {
            let p = score_to_win_prob(cp);
            assert!((score_to_win_prob(-cp) - (1.0 - p)).abs() < 1e-12);
            assert_eq!(win_prob_to_score_with_scale(p, 400.0), cp);
        }
    }

    #[test]
    fn mate_helpers() {
        assert!(is_mate_score(MATE) && is_mate_score(-MATE + 3));
        assert!(!is_mate_score(MATE_BOUND - 1));
        assert_eq!(mate_distance(MATE - 3), Some(3));
        assert_eq!(mate_distance(-(MATE - 1)), Some(1));
        assert_eq!(mate_distance(250), None);
        assert_eq!(mate_ply_shift(MATE - 2, 1), MATE - 3);
        assert_eq!(mate_ply_shift(-(MATE - 2), 1), -(MATE - 3));
        assert_eq!(mate_ply_shift(-120, 1), -120);
    }
}
