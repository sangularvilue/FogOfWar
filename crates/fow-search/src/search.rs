//! Alpha-beta search with king-capture rules.
//!
//! Negamax / principal-variation search with iterative deepening, a
//! transposition table, MVV-LVA + killer + history move ordering,
//! late-move reductions (in [`Searcher::search`] only) and a quiescence
//! search over captures and queen promotions with stand-pat.
//!
//! # FoW rules in the search
//!
//! * There is no check. A node whose side to move can capture the enemy
//!   king is scored `MATE - ply` **at node entry**, before any move
//!   generation, so king captures are never actually played inside the
//!   tree.
//! * "Danger" = the side to move's king is attacked (it could be captured
//!   next ply). In quiescence, standing pat is unsound in danger, so all
//!   moves are searched instead (for the first
//!   [`SearchConfig::qs_evasion_plies`] quiescence plies, which bounds
//!   mutual-attack sequences). In the main search a node in danger is
//!   extended by one ply when its remaining depth is at most
//!   [`SearchConfig::danger_extension_depth`]. At a node in danger, moves
//!   that cannot possibly save the king (not a king move, and not a
//!   capture/block of a single attacker) are not searched: they all score
//!   exactly `-(MATE - (ply + 1))`, the lowest possible value, so skipping
//!   them never changes a result.
//! * Quiescence skips captures that lose material by static exchange
//!   ([`crate::see`]) unless they attack the enemy king
//!   ([`SearchConfig::qs_see_pruning`]); this depends only on the position,
//!   so it keeps exact mode exact.
//! * Draws by repetition and by the 50-move rule are **not** detected
//!   inside the search (sampled worlds have no reliable history, and it
//!   keeps every node value a pure function of the position). A position
//!   without legal moves scores 0.
//!
//! # Exact mode
//!
//! [`Searcher::score_root_moves`] and [`Searcher::exact_score`] run in
//! "exact mode": no window-dependent pruning (no LMR), and a transposition
//! entry may only cut off if it was written by an exact-mode search at
//! exactly the same remaining depth. Every node value is then a pure
//! function of (position, remaining depth) — up to the ply offset of
//! king-capture scores — so alpha-beta returns the true fixed-depth minimax
//! value regardless of move ordering or of what the table contains. In
//! particular these scores do not depend on the searcher's state at all
//! (only the node counts do).

use std::time::{Duration, Instant};

use fow_core::{Color, Move, MoveList, Position, MAX_MOVES};

use crate::eval::{Evaluator, Pesto};
use crate::movepick::{
    gen_all, gen_tactical, pick_next, retain_evasion_candidates, see, tactical_score,
    GOOD_TACTICAL, HISTORY_MAX, KILLER_1, KILLER_2, SEE_VALUE, TT_MOVE, UNDERPROMOTION,
};
use crate::tt::{Bound, TranspositionTable};
use crate::{is_mate_score, INF, MATE, MATE_BOUND, MAX_DEPTH, MAX_PLY};

/// Search depth used when [`SearchLimits`] sets no limit at all.
pub const DEFAULT_DEPTH: u32 = 6;

/// How long a [`Searcher::search`] may run. Any combination may be set;
/// the search stops at the first limit reached.
///
/// * `depth`: maximum iterative-deepening depth (plies, before extensions
///   and quiescence). `Some(0)` is treated as 1.
/// * `nodes`: node budget. Deterministic: the same position, limits and
///   (cleared) searcher always stop at the same node.
/// * `time_ms`: wall-clock budget. **Not deterministic.**
///
/// Iteration 1 is always completed, whatever the node/time limits say, so
/// a search always returns a real move; [`SearchResult::depth`] reports the
/// depth actually completed (and [`SearchResult::stopped`] whether a limit
/// cut the search short). Iterative deepening also ends early, without
/// `stopped`, once a king capture (for either side) is proven within the
/// completed depth. With no limit at all, [`DEFAULT_DEPTH`] is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub time_ms: Option<u64>,
}

impl SearchLimits {
    /// Fixed depth.
    pub fn fixed_depth(depth: u32) -> SearchLimits {
        SearchLimits {
            depth: Some(depth),
            ..SearchLimits::default()
        }
    }

    /// Fixed node budget.
    pub fn fixed_nodes(nodes: u64) -> SearchLimits {
        SearchLimits {
            nodes: Some(nodes),
            ..SearchLimits::default()
        }
    }

    /// Wall-clock budget (non-deterministic).
    pub fn movetime(ms: u64) -> SearchLimits {
        SearchLimits {
            time_ms: Some(ms),
            ..SearchLimits::default()
        }
    }
}

/// Searcher configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchConfig {
    /// Transposition table size in MiB.
    pub tt_mb: usize,
    /// Late-move reductions in [`Searcher::search`] (never used by the exact
    /// searches). Deterministic, but changes values, so off in exact mode.
    pub lmr: bool,
    /// Main-search nodes whose king is attacked are extended by one ply
    /// when their remaining depth is at most this (0 disables).
    pub danger_extension_depth: u32,
    /// Quiescence nodes whose king is attacked search all moves (no
    /// stand-pat) during the first this-many quiescence plies; beyond that
    /// they fall back to stand-pat + captures (bounds mutual-attack chains).
    pub qs_evasion_plies: u32,
    /// In quiescence (when not in danger), skip captures that lose material
    /// by static exchange evaluation, unless they attack the enemy king.
    /// A pure function of the position, so exact-mode scores stay exact.
    pub qs_see_pruning: bool,
    /// Iterative deepening inside [`Searcher::score_root_moves`] (only
    /// affects speed, never scores).
    pub root_scores_iterative: bool,
    /// Half-width of the aspiration window around the previous iteration's
    /// score used by [`Searcher::score_root_moves`] (0 = full window).
    /// Results are re-searched until exact, so this only affects speed.
    pub root_scores_window: i32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            tt_mb: 16,
            lmr: true,
            danger_extension_depth: 2,
            qs_evasion_plies: 6,
            qs_see_pruning: true,
            root_scores_iterative: true,
            root_scores_window: 0,
        }
    }
}

/// Result of [`Searcher::search`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResult {
    /// Best move (`None` only if there are no legal moves or the side to
    /// move has no king).
    pub best_move: Option<Move>,
    /// Score of the last completed iteration, centipawns from the side to
    /// move's point of view (king-capture scores: see [`crate::MATE`]).
    pub score: i32,
    /// Depth of the last completed iteration.
    pub depth: u32,
    /// Maximum ply reached (including extensions and quiescence).
    pub seldepth: u32,
    /// Nodes searched (main search + quiescence).
    pub nodes: u64,
    /// Principal variation, starting with `best_move`.
    pub pv: Vec<Move>,
    /// The search was cut short by the node or time limit (the result is
    /// that of the last completed iteration).
    pub stopped: bool,
    /// Wall-clock time spent (informational; not deterministic).
    pub elapsed: Duration,
}

/// Late-move reduction table, `[depth][moves searched]`.
fn lmr_table() -> Box<[[i8; 64]; 64]> {
    let mut t = Box::new([[0i8; 64]; 64]);
    for (d, row) in t.iter_mut().enumerate().skip(1) {
        for (i, r) in row.iter_mut().enumerate().skip(1) {
            let v = 0.5 + (d as f64).ln() * (i as f64).ln() / 2.5;
            *r = v.max(0.0) as i8;
        }
    }
    t
}

struct RootMove {
    mv: Move,
    score: i32,
}

/// The alpha-beta searcher. Generic over the static evaluation; the default
/// is [`Pesto`].
pub struct Searcher<E: Evaluator = Pesto> {
    cfg: SearchConfig,
    eval: E,
    tt: TranspositionTable,
    killers: Box<[[Option<Move>; 2]; MAX_PLY]>,
    /// `[side to move][from][to]`.
    history: Box<[[[i32; 64]; 64]; 2]>,
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    /// Move-ordering scores, one row per ply (avoids per-node allocation).
    order_buf: Box<[[i32; MAX_MOVES]; MAX_PLY]>,
    lmr: Box<[[i8; 64]; 64]>,
    nodes: u64,
    seldepth: usize,
    exact: bool,
    // Limits of the current search.
    node_limit: u64,
    deadline: Option<Instant>,
    can_stop: bool,
    stopped: bool,
}

const NO_MOVE: Move = Move::new(0, 0);

impl Searcher<Pesto> {
    /// A searcher with the default PeSTO evaluation.
    pub fn new(cfg: SearchConfig) -> Self {
        Searcher::with_evaluator(cfg, Pesto::new())
    }
}

impl Default for Searcher<Pesto> {
    fn default() -> Self {
        Searcher::new(SearchConfig::default())
    }
}

impl<E: Evaluator> Searcher<E> {
    /// A searcher with a custom evaluation.
    pub fn with_evaluator(cfg: SearchConfig, eval: E) -> Self {
        let tt = TranspositionTable::new(cfg.tt_mb);
        Searcher {
            cfg,
            eval,
            tt,
            killers: Box::new([[None; 2]; MAX_PLY]),
            history: Box::new([[[0; 64]; 64]; 2]),
            pv: Box::new([[NO_MOVE; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            order_buf: vec![[0; MAX_MOVES]; MAX_PLY]
                .into_boxed_slice()
                .try_into()
                .expect("MAX_PLY rows"),
            lmr: lmr_table(),
            nodes: 0,
            seldepth: 0,
            exact: false,
            node_limit: u64::MAX,
            deadline: None,
            can_stop: false,
            stopped: false,
        }
    }

    /// The configuration.
    pub fn config(&self) -> &SearchConfig {
        &self.cfg
    }

    /// The evaluator. Call [`Searcher::clear`] after changing it: table
    /// entries computed with the old evaluation would otherwise be reused.
    pub fn evaluator_mut(&mut self) -> &mut E {
        &mut self.eval
    }

    /// Resets the transposition table, killers and history, so the next
    /// search behaves exactly like one on a freshly created searcher. Cheap
    /// (the table is cleared logically in O(1)).
    pub fn clear(&mut self) {
        self.tt.clear();
        for k in self.killers.iter_mut() {
            *k = [None; 2];
        }
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                row.fill(0);
            }
        }
        self.nodes = 0;
    }

    /// Nodes searched by the most recent [`Searcher::search`],
    /// [`Searcher::score_root_moves`] or [`Searcher::exact_score`] call.
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Static evaluation of `pos` with this searcher's evaluator (clamped
    /// to the non-mate range).
    pub fn static_eval(&mut self, pos: &Position) -> i32 {
        self.eval
            .evaluate(pos)
            .clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn begin(&mut self, exact: bool, limits: Option<&SearchLimits>, start: Instant) {
        self.nodes = 0;
        self.seldepth = 0;
        self.exact = exact;
        self.stopped = false;
        self.can_stop = false;
        self.node_limit = u64::MAX;
        self.deadline = None;
        if let Some(l) = limits {
            if let Some(n) = l.nodes {
                self.node_limit = n;
            }
            if let Some(ms) = l.time_ms {
                self.deadline = Some(start + Duration::from_millis(ms));
            }
        }
    }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.can_stop && !self.stopped {
            if self.nodes >= self.node_limit {
                self.stopped = true;
            } else if self.nodes & 1023 == 0 {
                if let Some(d) = self.deadline {
                    if Instant::now() >= d {
                        self.stopped = true;
                    }
                }
            }
        }
        self.stopped
    }

    // ------------------------------------------------------------------
    // Public entry points
    // ------------------------------------------------------------------

    /// Iterative-deepening search of `pos` within `limits`.
    ///
    /// Deterministic for depth/node limits on a fresh or [`cleared`]
    /// searcher. The transposition table, killers and history are kept
    /// between calls (call [`Searcher::clear`] for reproducibility).
    ///
    /// [`cleared`]: Searcher::clear
    pub fn search(&mut self, pos: &Position, limits: &SearchLimits) -> SearchResult {
        let start = Instant::now();
        self.begin(false, Some(limits), start);
        let max_depth = match (limits.depth, limits.nodes, limits.time_ms) {
            (Some(d), _, _) => d.clamp(1, MAX_DEPTH),
            (None, None, None) => DEFAULT_DEPTH,
            (None, _, _) => MAX_DEPTH,
        };
        let mut result = SearchResult {
            best_move: None,
            score: 0,
            depth: 0,
            seldepth: 0,
            nodes: 0,
            pv: Vec::new(),
            stopped: false,
            elapsed: Duration::ZERO,
        };
        self.nodes = 1;
        let us = pos.side_to_move();
        let moves = pos.legal_moves();
        let finish = |mut r: SearchResult, s: &Self| {
            r.nodes = s.nodes;
            r.seldepth = s.seldepth as u32;
            r.elapsed = start.elapsed();
            r
        };
        // Terminal / trivial roots.
        if pos.king_square(us).is_none() {
            result.score = -MATE;
            return finish(result, self);
        }
        if let Some(m) = moves.iter().copied().find(|&m| pos.captures_king(m)) {
            result.best_move = Some(m);
            result.score = MATE;
            result.depth = max_depth;
            result.pv = vec![m];
            return finish(result, self);
        }
        if pos.king_square(!us).is_none() {
            // Not a real game position (the opponent has no king); any move wins.
            result.best_move = moves.first().copied();
            result.score = MATE;
            result.depth = max_depth;
            result.pv = result.best_move.into_iter().collect();
            return finish(result, self);
        }
        if moves.is_empty() {
            result.depth = max_depth;
            return finish(result, self);
        }

        // Initial root ordering: the same heuristics as interior nodes.
        let key = pos.zobrist();
        let tt_move = self.tt.probe(key).and_then(|e| e.best_move());
        let mut moves = moves;
        let mut scores: Vec<i32> = moves
            .iter()
            .map(|&m| self.order_score(pos, m, tt_move, 0))
            .collect();
        let mut root: Vec<RootMove> = Vec::with_capacity(moves.len());
        let mut next = 0;
        while let Some(m) = pick_next(&mut moves, &mut scores, &mut next) {
            root.push(RootMove { mv: m, score: -INF });
        }

        let mut prev_score = 0;
        for depth in 1..=max_depth {
            let depth = depth as i32;
            let mut delta = 30;
            let (mut alpha, mut beta) = if depth >= 4 && !is_mate_score(prev_score) {
                (prev_score - delta, prev_score + delta)
            } else {
                (-INF, INF)
            };
            let score = loop {
                let s = self.root_search(pos, &mut root, depth, alpha, beta);
                if self.stopped {
                    break s;
                }
                if s <= alpha && alpha > -INF {
                    alpha = (s - delta).max(-INF);
                    delta *= 3;
                } else if s >= beta && beta < INF {
                    beta = (s + delta).min(INF);
                    delta *= 3;
                } else {
                    break s;
                }
                if delta > 1500 {
                    alpha = -INF;
                    beta = INF;
                }
            };
            if self.stopped {
                result.stopped = true;
                break;
            }
            prev_score = score;
            result.best_move = Some(root[0].mv);
            result.score = score;
            result.depth = depth as u32;
            result.pv = self.pv[0][..self.pv_len[0]].to_vec();
            if result.pv.first() != Some(&root[0].mv) {
                result.pv = vec![root[0].mv];
            }
            // Iteration 1 is always completed; later ones may be cut short.
            self.can_stop = true;
            if self.nodes >= self.node_limit {
                result.stopped = depth < max_depth as i32;
                break;
            }
            // A proven king capture (either way) within the full-width
            // horizon cannot change with more depth in a way that matters.
            if is_mate_score(score) && MATE - score.abs() < depth {
                break;
            }
            if let Some(d) = self.deadline {
                let now = Instant::now();
                if now >= d {
                    result.stopped = depth < max_depth as i32;
                    break;
                }
                // Do not start an iteration we are unlikely to finish.
                let used = now - start;
                let left = d - now;
                if left < used {
                    result.stopped = depth < max_depth as i32;
                    break;
                }
            }
        }
        finish(result, self)
    }

    /// Exact fixed-depth minimax score of **every** legal root move, in
    /// [`Position::legal_moves`] order, from the root side to move's point
    /// of view.
    ///
    /// The score of move `m` is `-v`, where `v` is the full-window value of
    /// the position after `m` searched to `depth - 1` plies (+ extensions +
    /// quiescence) at ply 1 — i.e. what an independent full-window
    /// [`Searcher::exact_score`] of the child returns, with king-capture
    /// scores one ply further from the root (see [`crate::mate_ply_shift`]).
    /// Never a fail-high/fail-low bound. A move that captures the king
    /// scores [`MATE`]. `depth` is clamped to at least 1 (`depth == 1`: one
    /// ply + quiescence).
    ///
    /// Scores do not depend on the searcher's state (only speed and node
    /// counts do), so they are deterministic even without [`Searcher::clear`]
    /// (as long as the evaluator is not changed in between).
    ///
    /// Cost: roughly one full-window search of depth `depth - 1` per move
    /// (a few ms at depth 3 for typical middlegames; see
    /// `examples/bench_search.rs`).
    pub fn score_root_moves(&mut self, pos: &Position, depth: u32) -> Vec<(Move, i32)> {
        self.begin(true, None, Instant::now());
        let depth = depth.clamp(1, MAX_DEPTH) as i32;
        self.nodes = 1;
        let moves = pos.legal_moves();
        let n = moves.len();
        let mut scores = vec![0i32; n];
        let mut children: Vec<Option<Position>> = Vec::with_capacity(n);
        for (i, &m) in moves.iter().enumerate() {
            if pos.captures_king(m) {
                scores[i] = MATE;
                children.push(None);
            } else {
                children.push(Some(pos.after(m)));
            }
        }
        // Search order: initially by the usual move-ordering heuristics,
        // then by the previous iteration's scores (best first).
        let mut order: Vec<usize> = (0..n).collect();
        let first = if self.cfg.root_scores_iterative {
            1
        } else {
            depth
        };
        let initial: Vec<i32> = moves
            .iter()
            .map(|&m| self.order_score(pos, m, None, 0))
            .collect();
        order.sort_by_key(|&i| std::cmp::Reverse(initial[i]));
        let window = self.cfg.root_scores_window;
        for d in first..=depth {
            if d > first {
                order.sort_by_key(|&i| std::cmp::Reverse(scores[i]));
            }
            for &i in &order {
                let Some(child) = &children[i] else { continue };
                let prev = scores[i];
                scores[i] = if d > first && window > 0 && !is_mate_score(prev) {
                    self.exact_root_child(child, d - 1, prev - window, prev + window)
                } else {
                    -self.negamax(child, d - 1, -INF, INF, 1)
                };
            }
        }
        moves.iter().copied().zip(scores).collect()
    }

    /// [`Searcher::score_root_moves`] that is exact only near the top: every
    /// root move is searched (once, at `depth`, in move-ordering order) with
    /// the window `(best − margin, ∞)`, where `best` is the best score found
    /// so far. Returns `(move, score, exact)` in [`Position::legal_moves`]
    /// order: `exact` scores are the true fixed-depth values (as
    /// [`Searcher::score_root_moves`] gives); the others are fail-soft
    /// **upper bounds**, each at most `best − margin` for the final `best`.
    /// Moves scoring more than `best − margin` are always exact (`margin`
    /// is at least 1). A margin of [`crate::INF`] or more makes every score
    /// exact.
    ///
    /// Bad moves are refuted at the first cutoff instead of being searched
    /// with a full window, so this is much cheaper when most root moves are
    /// clearly worse than the best (typical for one-ply + quiescence).
    /// Which moves end up exact (and the bound values) depends on the move
    /// order, i.e. on the searcher's killer / history state: call
    /// [`Searcher::clear`] first for reproducible results.
    pub fn score_root_moves_margin(
        &mut self,
        pos: &Position,
        depth: u32,
        margin: i32,
    ) -> Vec<(Move, i32, bool)> {
        self.begin(true, None, Instant::now());
        let depth = depth.clamp(1, MAX_DEPTH) as i32;
        self.nodes = 1;
        let moves = pos.legal_moves();
        let n = moves.len();
        let margin = margin.max(1);
        let mut out: Vec<(Move, i32, bool)> = moves.iter().map(|&m| (m, -INF, true)).collect();
        let mut best = -INF;
        let mut order: Vec<usize> = Vec::with_capacity(n);
        for (i, &m) in moves.iter().enumerate() {
            if pos.captures_king(m) {
                out[i].1 = MATE;
                best = MATE;
            } else {
                order.push(i);
            }
        }
        let keys: Vec<i32> = moves
            .iter()
            .map(|&m| self.order_score(pos, m, None, 0))
            .collect();
        order.sort_by_key(|&i| std::cmp::Reverse(keys[i]));
        for i in order {
            let child = pos.after(moves[i]);
            let floor = if margin >= INF || best <= -INF + margin {
                -INF
            } else {
                best - margin
            };
            let v = -self.negamax(&child, depth - 1, -INF, -floor, 1);
            out[i].1 = v;
            if v > floor {
                best = best.max(v);
            } else {
                out[i].2 = false;
            }
        }
        out
    }

    /// Exact value (root's point of view) of a root child searched to
    /// `depth`, trying the root window `(alpha, beta)` first. A fail-soft
    /// result strictly inside the window is exact; otherwise it is a bound
    /// on the true value and the child is searched again with a window that
    /// is open on that side, so the result is always exact.
    fn exact_root_child(&mut self, child: &Position, depth: i32, alpha: i32, beta: i32) -> i32 {
        let v = -self.negamax(child, depth, -beta, -alpha, 1);
        if v > alpha && v < beta {
            v
        } else if v <= alpha {
            // True value <= v.
            -self.negamax(child, depth, -(v + 1), INF, 1)
        } else {
            // True value >= v.
            -self.negamax(child, depth, -INF, -(v - 1), 1)
        }
    }

    /// Exact full-window fixed-depth minimax value of `pos` (searched as a
    /// root, ply 0), from its side to move's point of view. `depth == 0` is
    /// the quiescence value. Same semantics and guarantees as
    /// [`Searcher::score_root_moves`].
    pub fn exact_score(&mut self, pos: &Position, depth: u32) -> i32 {
        self.begin(true, None, Instant::now());
        let depth = depth.min(MAX_DEPTH) as i32;
        self.negamax(pos, depth, -INF, INF, 0)
    }

    /// Quiescence value of `pos` (= [`Searcher::exact_score`] at depth 0).
    pub fn qsearch_score(&mut self, pos: &Position) -> i32 {
        self.exact_score(pos, 0)
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    /// Move-ordering score (higher first).
    #[inline]
    fn order_score(&self, pos: &Position, m: Move, tt_move: Option<Move>, ply: usize) -> i32 {
        if Some(m) == tt_move {
            return TT_MOVE;
        }
        match m.promo {
            Some(fow_core::PieceKind::Queen) | None => {}
            Some(_) => return UNDERPROMOTION + tactical_score(pos, m),
        }
        if m.promo.is_some() || pos.is_capture(m) {
            return GOOD_TACTICAL + tactical_score(pos, m);
        }
        let k = &self.killers[ply];
        if k[0] == Some(m) {
            return KILLER_1;
        }
        if k[1] == Some(m) {
            return KILLER_2;
        }
        self.history[pos.side_to_move().index()][m.from as usize][m.to as usize]
    }

    fn update_quiet_cutoff(&mut self, us: Color, m: Move, depth: i32, ply: usize) {
        let k = &mut self.killers[ply];
        if k[0] != Some(m) {
            k[1] = k[0];
            k[0] = Some(m);
        }
        let h = &mut self.history[us.index()][m.from as usize][m.to as usize];
        *h += depth * depth;
        if *h >= HISTORY_MAX / 2 {
            for side in self.history.iter_mut() {
                for row in side.iter_mut() {
                    for v in row.iter_mut() {
                        *v /= 2;
                    }
                }
            }
        }
    }

    #[inline]
    fn update_pv(&mut self, ply: usize, m: Move) {
        let child_len = self.pv_len[ply + 1].max(ply + 1);
        self.pv[ply][ply] = m;
        let (head, tail) = self.pv.split_at_mut(ply + 1);
        head[ply][ply + 1..child_len].copy_from_slice(&tail[0][ply + 1..child_len]);
        self.pv_len[ply] = child_len;
    }

    /// Root of one iteration of [`Searcher::search`]. Reorders `root` so the
    /// best move is first; returns the (fail-soft) root score.
    fn root_search(
        &mut self,
        pos: &Position,
        root: &mut [RootMove],
        depth: i32,
        mut alpha: i32,
        beta: i32,
    ) -> i32 {
        self.pv_len[0] = 0;
        let mut best = -INF;
        let mut best_idx = None;
        for (i, rm) in root.iter_mut().enumerate() {
            let m = rm.mv;
            let child = pos.after(m);
            let score = if i == 0 {
                -self.negamax(&child, depth - 1, -beta, -alpha, 1)
            } else {
                let mut s = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, 1);
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(&child, depth - 1, -beta, -alpha, 1);
                }
                s
            };
            if self.stopped {
                return best;
            }
            rm.score = score;
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_idx = Some(i);
                    self.update_pv(0, m);
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        if let Some(b) = best_idx {
            // Best move first; the others keep their relative order, sorted
            // (stably) by their latest score bounds.
            root[..=b].rotate_right(1);
            root[1..].sort_by_key(|r| std::cmp::Reverse(r.score));
            if best < beta {
                let key = pos.zobrist();
                self.tt
                    .store(key, depth, 0, best, Bound::Exact, Some(root[0].mv), false);
            }
        }
        best
    }

    /// Main search node.
    fn negamax(
        &mut self,
        pos: &Position,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
    ) -> i32 {
        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, 0);
        }
        self.nodes += 1;
        self.pv_len[ply] = ply;
        if self.check_stop() {
            return 0;
        }
        let us = pos.side_to_move();
        let Some(our_king) = pos.king_square(us) else {
            return -(MATE - ply as i32);
        };
        let Some(their_king) = pos.king_square(!us) else {
            return MATE - ply as i32;
        };
        if pos.attacks_square(us, their_king) {
            return MATE - ply as i32;
        }
        if ply >= MAX_PLY - 1 {
            return self.static_eval(pos);
        }
        let in_danger = pos.attacks_square(!us, our_king);
        let pv_node = beta - alpha > 1;

        let key = pos.zobrist();
        let entry = self.tt.probe(key);
        let tt_move = entry.and_then(|e| e.best_move());
        if let Some(e) = entry {
            let usable = if self.exact {
                e.exact_mode() && e.depth() == depth
            } else {
                !pv_node && e.depth() >= depth
            };
            if usable {
                let s = e.score(ply);
                match e.bound() {
                    Bound::Exact => return s,
                    Bound::Lower if s >= beta => return s,
                    Bound::Upper if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        let ext = (in_danger && depth <= self.cfg.danger_extension_depth as i32) as i32;
        let new_depth = depth - 1 + ext;

        let mut moves = MoveList::new();
        gen_all(pos, &mut moves);
        if moves.is_empty() {
            return 0;
        }
        let alpha_orig = alpha;
        let mut best = -INF;
        if in_danger && retain_evasion_candidates(pos, our_king, &mut moves) {
            // The dropped moves let our king be captured at ply + 1: their
            // exact value, and a lower bound for every move.
            best = -(MATE - (ply as i32 + 1));
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        for i in 0..moves.len() {
            let sc = self.order_score(pos, moves[i], tt_move, ply);
            self.order_buf[ply][i] = sc;
        }
        let mut next = 0;
        let mut best_move = None;
        let mut searched = 0usize;
        let allow_lmr = self.cfg.lmr && !self.exact && depth >= 3 && !in_danger;
        while let Some(m) = pick_next(&mut moves, &mut self.order_buf[ply], &mut next) {
            let quiet = m.promo.is_none() && !pos.is_capture(m);
            let child = pos.after(m);
            let score = if searched == 0 {
                -self.negamax(&child, new_depth, -beta, -alpha, ply + 1)
            } else {
                let mut r = 0;
                if allow_lmr
                    && quiet
                    && searched >= 3
                    && self.killers[ply][0] != Some(m)
                    && self.killers[ply][1] != Some(m)
                    && !child.attacks_square(us, their_king)
                {
                    r = self.lmr[(depth as usize).min(63)][searched.min(63)] as i32;
                    if pv_node {
                        r -= 1;
                    }
                    r = r.clamp(0, new_depth - 1);
                }
                let mut s = -self.negamax(&child, new_depth - r, -alpha - 1, -alpha, ply + 1);
                if r > 0 && s > alpha && !self.stopped {
                    s = -self.negamax(&child, new_depth, -alpha - 1, -alpha, ply + 1);
                }
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(&child, new_depth, -beta, -alpha, ply + 1);
                }
                s
            };
            searched += 1;
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = Some(m);
                    self.update_pv(ply, m);
                    if score >= beta {
                        if quiet {
                            self.update_quiet_cutoff(us, m, depth, ply);
                        }
                        break;
                    }
                }
            }
        }

        let bound = if best >= beta {
            Bound::Lower
        } else if best > alpha_orig {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt
            .store(key, depth, ply, best, bound, best_move, self.exact);
        best
    }

    /// Quiescence search. `qply` counts quiescence plies below the horizon.
    fn qsearch(&mut self, pos: &Position, mut alpha: i32, beta: i32, ply: usize, qply: u32) -> i32 {
        self.nodes += 1;
        self.pv_len[ply] = ply;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if self.check_stop() {
            return 0;
        }
        let us = pos.side_to_move();
        let Some(our_king) = pos.king_square(us) else {
            return -(MATE - ply as i32);
        };
        let Some(their_king) = pos.king_square(!us) else {
            return MATE - ply as i32;
        };
        if pos.attacks_square(us, their_king) {
            return MATE - ply as i32;
        }
        if ply >= MAX_PLY - 1 {
            return self.static_eval(pos);
        }

        let in_danger = pos.attacks_square(!us, our_king);
        let evasion = in_danger && qply < self.cfg.qs_evasion_plies;
        let mut best;
        let mut moves = MoveList::new();
        if evasion {
            gen_all(pos, &mut moves);
            // Our king can be captured next ply: standing pat is unsound,
            // every move must be tried. Moves that cannot possibly save the
            // king are not searched: their value is known exactly.
            if moves.is_empty() {
                return 0;
            }
            best = -INF;
            if retain_evasion_candidates(pos, our_king, &mut moves) {
                best = -(MATE - (ply as i32 + 1));
                if best >= beta {
                    return best;
                }
                alpha = alpha.max(best);
            }
        } else {
            let stand = self.static_eval(pos);
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
            best = stand;
            gen_tactical(pos, &mut moves);
        }
        let see_pruning = self.cfg.qs_see_pruning && !evasion;
        for i in 0..moves.len() {
            let m = moves[i];
            self.order_buf[ply][i] = if m.promo.is_some() || pos.is_capture(m) {
                GOOD_TACTICAL + tactical_score(pos, m)
            } else {
                self.history[us.index()][m.from as usize][m.to as usize]
            };
        }
        let mut next = 0;
        while let Some(m) = pick_next(&mut moves, &mut self.order_buf[ply], &mut next) {
            let child = pos.after(m);
            if see_pruning && m.promo.is_none() {
                if let (Some(a), Some(v)) = (pos.piece_at(m.from), pos.piece_at(m.to)) {
                    if SEE_VALUE[a.kind.index()] > SEE_VALUE[v.kind.index()]
                        && see(pos, m) < 0
                        && !child.attacks_square(us, their_king)
                    {
                        continue;
                    }
                }
            }
            let score = -self.qsearch(&child, -beta, -alpha, ply + 1, qply + 1);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        best
    }
}
