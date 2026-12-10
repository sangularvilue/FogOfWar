//! E5 `search` — belief tracker + PIMC (perfect-information Monte Carlo).
//!
//! Per decision:
//!
//! 1. A legal king capture (visible enemy king) gets probability 1.
//! 2. `worlds` states are drawn from the posterior over hidden positions
//!    ([`crate::common::sample_worlds`]: all of P with exact weights when
//!    |P| ≤ `worlds`, otherwise systematic weight-proportional resampling,
//!    seeded by (agent seed, ply)).
//! 3. In every world, [`Searcher::score_root_moves`] gives the exact
//!    `depth`-ply alpha-beta score of each of our moves, converted to a win
//!    probability (`1 / (1 + 10^(-cp/scale))`, king captures exactly 0/1).
//!    Q(m) is the posterior-weighted mean over worlds.
//! 4. P_kc(m), the posterior probability that the opponent can capture our
//!    king right after m, is estimated on a larger sample (`kcworlds`,
//!    cheap: one make-move + attack test per world and move).
//! 5. score(m) = Q(m) − `lambda`·P_kc(m); policy = softmax(score/`temp`)
//!    (temp = 0: uniform over the arg-max set), mixed with `mix` uniform.
//!
//! Worlds are searched in parallel by `threads` workers, each with its own
//! [`Searcher`] cleared before every world. Because exact root scores do
//! not depend on the searcher state, the policy is bit-identical for any
//! thread count. `Limits::depth` overrides `depth`; `Limits::nodes` is a
//! node budget: worlds are searched in fixed batches of 8 (belief order)
//! until the cumulative node count reaches it (at least one batch);
//! `Limits::time_ms` does the same with wall-clock time (NOT reproducible).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use fow_belief::BeliefConfig;
use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation, Position};
use fow_engine::policy::sorted_moves;
use fow_engine::registry::FromConfig;
use fow_engine::{engine_config, Agent, AgentInfo, EngineConfig, Limits};
use fow_search::{SearchConfig as AbConfig, Searcher};

use crate::common::{
    argmax, decision_seed, king_capture_probs, make_policy, one_hot, sample_worlds, status_str,
    total_weight, visible_king_capture, win_prob, PriorChoice, Tracker, World, KC_PROB,
};

engine_config! {
    /// E5 configuration.
    pub struct SearchConfig: "search" {
        worlds: usize = 64, "worlds sampled from the belief per decision (all of P if |P| <= worlds)";
        depth: u32 = 3, "alpha-beta depth per world (plies, + quiescence)";
        temp: f32 = 0.0, "softmax temperature over Q in win-probability units (0 = uniform over the best)";
        lambda: f32 = 0.0, "extra penalty lambda * P(our king capturable right after the move)";
        info: f32 = 0.0, "weight of the expected information gain (nats of belief marginal entropy revealed by the move)";
        kcworlds: usize = 512, "worlds used to estimate P(king capturable)";
        kcmix: bool = true, "Q = (1 - P_kc) * E[win prob | king safe after the move], with P_kc from kcworlds (false: plain mean over the searched worlds)";
        scale: f64 = 400.0, "win-probability logistic scale (cp per factor 10 of odds)";
        states: usize = 200000, "belief cap max_states (children of an expansion beyond it are resampled to half)";
        replays: u32 = 0, "belief replays per game after the (sampled) belief lost every state (0 = constraint sampling only)";
        parents: usize = 50000, "belief max_parents: parents beyond this are resampled away before an opponent-ply expansion, after our own observation filtered them (0 = states)";
        lookback: usize = 1, "belief lookback: state sets kept from before the last resamplings; when P empties it is regrown from them with the stored observations (0 = off)";
        prior: PriorChoice = PriorChoice::Adapt, "opponent model in the belief: uniform|softmax|fitted|refit|rich|adapt (fitted: the default until opponent model v2)";
        mix: f32 = 0.0, "uniform mixing weight";
        threads: usize = 1, "worker threads for the world searches (results identical for any value)";
        ttmb: usize = 4, "transposition table MiB per worker";
    }
}

/// Worlds per batch when a node / time budget is set.
const BATCH: usize = 8;

/// Details of the last decision (diagnostics, tests, analysis tools).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SearchDecision {
    pub moves: Vec<Move>,
    /// Q(m): posterior-weighted mean win probability.
    pub q: Vec<f64>,
    /// P_kc(m).
    pub kc: Vec<f64>,
    /// Final scores Q − λ·P_kc.
    pub score: Vec<f64>,
    /// Worlds searched / drawn (distinct states).
    pub worlds_used: usize,
    pub worlds_drawn: usize,
    pub depth: u32,
    pub nodes: u64,
    pub belief_len: usize,
    /// The decision was forced (king capture or a single legal move).
    pub forced: bool,
    /// Seconds spent in belief updates since the previous decision, and in
    /// this decision's sampling + search (informational, wall clock).
    pub belief_secs: f64,
    pub search_secs: f64,
}

/// Policy of the current decision point: (ply, limits, policy).
type CachedPolicy = (u32, Limits, Vec<(Move, f32)>);

/// Win probabilities of one world and its node count.
type WorldResult = (Vec<f64>, u64);

/// E5: PIMC over the belief.
pub struct SearchAgent {
    cfg: SearchConfig,
    seed: u64,
    rng: Rng,
    tracker: Tracker,
    searchers: Vec<Searcher>,
    cache: Option<CachedPolicy>,
    info: Option<AgentInfo>,
    last: Option<SearchDecision>,
}

impl SearchConfig {
    /// The belief configuration this agent tracks with (seed set per game).
    pub fn belief_config(&self) -> BeliefConfig {
        crate::common::BeliefKnobs {
            states: self.states,
            parents: self.parents,
            replays: self.replays,
            lookback: self.lookback,
            prior: self.prior,
        }
        .config()
    }
}

impl SearchAgent {
    pub fn new(cfg: SearchConfig) -> SearchAgent {
        SearchAgent {
            tracker: Tracker::with_config(cfg.belief_config()),
            cfg,
            seed: 0,
            rng: Rng::new(0),
            searchers: Vec::new(),
            cache: None,
            info: None,
            last: None,
        }
    }

    pub fn config(&self) -> &SearchConfig {
        &self.cfg
    }

    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }

    /// Details of the last (non-cached) decision.
    pub fn last_decision(&self) -> Option<&SearchDecision> {
        self.last.as_ref()
    }

    fn ensure_searchers(&mut self) {
        let n = self.cfg.threads.max(1);
        while self.searchers.len() < n {
            self.searchers.push(Searcher::new(AbConfig {
                tt_mb: self.cfg.ttmb.max(1),
                ..AbConfig::default()
            }));
        }
    }

    fn decide(&mut self, obs: &Observation, limits: &Limits) -> Vec<(Move, f32)> {
        let belief_secs = self.tracker.take_secs();
        let t0 = Instant::now();
        let moves = sorted_moves(obs);
        let us = obs.observer;
        let belief_len = self.tracker.belief().len();
        let status = self.tracker.belief().status();
        let king_capture = visible_king_capture(obs, &moves);
        let forced = king_capture.or((moves.len() == 1).then(|| moves[0]));
        if let Some(m) = forced {
            let d = SearchDecision {
                moves: moves.clone(),
                forced: true,
                belief_len,
                belief_secs,
                search_secs: t0.elapsed().as_secs_f64(),
                ..SearchDecision::default()
            };
            self.info = Some(AgentInfo {
                value: king_capture.map(|_| 1.0),
                belief_size: Some(belief_len),
                notes: format!(
                    "forced {m} belief={belief_len} {} belief_ms={:.2} search_ms=0",
                    status_str(status),
                    belief_secs * 1e3
                ),
            });
            self.last = Some(d);
            return one_hot(&moves, m);
        }
        if belief_len == 0 {
            // Cannot happen during a game (the belief recovers); be safe.
            let p = 1.0 / moves.len() as f32;
            self.info = Some(AgentInfo {
                value: None,
                belief_size: Some(0),
                notes: "empty belief: uniform".into(),
            });
            return moves.iter().map(|&m| (m, p)).collect();
        }

        let depth = limits.depth.unwrap_or(self.cfg.depth).max(1);
        let worlds = sample_worlds(
            self.tracker.belief(),
            self.cfg.worlds,
            decision_seed(self.seed, obs.ply, 1),
        );
        let kc_worlds = if self.cfg.kcworlds <= self.cfg.worlds {
            worlds.clone()
        } else {
            sample_worlds(
                self.tracker.belief(),
                self.cfg.kcworlds,
                decision_seed(self.seed, obs.ply, 2),
            )
        };
        self.ensure_searchers();
        let states = self.tracker.belief().states();
        let kc = king_capture_probs(states, &kc_worlds, &moves, us);

        let deadline = limits.time_ms.map(|ms| t0 + Duration::from_millis(ms));
        let out = search_worlds(
            &mut self.searchers,
            states,
            &worlds,
            &moves,
            depth,
            self.cfg.scale,
            limits.nodes,
            deadline,
        );
        let q: Vec<f64> = (0..moves.len())
            .map(|j| {
                if self.cfg.kcmix && out.w_safe[j] > 0.0 {
                    // Stratified estimate: king-capture risk from the large
                    // sample, the rest from the searched worlds.
                    let safe = out.q_safe[j] / out.w_safe[j];
                    (1.0 - kc[j]) * safe + kc[j] * KC_PROB
                } else {
                    out.q[j] / out.weight.max(1e-300)
                }
            })
            .collect();
        let lambda = self.cfg.lambda as f64;
        let mut score: Vec<f64> = q.iter().zip(&kc).map(|(a, b)| a - lambda * b).collect();
        if self.cfg.info != 0.0 {
            let belief = self.tracker.belief();
            let h = crate::common::square_entropies(belief, obs);
            let ig = crate::common::info_gain(belief.states(), &worlds, &moves, obs, &h);
            for (s, g) in score.iter_mut().zip(&ig) {
                *s += self.cfg.info as f64 * g;
            }
        }
        let policy = make_policy(&moves, &score, self.cfg.temp, self.cfg.mix);
        let best = argmax(&score);
        let search_secs = t0.elapsed().as_secs_f64();
        self.info = Some(AgentInfo {
            value: Some(q[best].clamp(0.0, 1.0) as f32),
            belief_size: Some(belief_len),
            notes: format!(
                "best {} q={:.3} kc={:.3} belief={belief_len} {} worlds={}/{} depth={depth} \
                 nodes={} belief_ms={:.2} search_ms={:.2} {}",
                moves[best],
                q[best],
                kc[best],
                status_str(status),
                out.used,
                worlds.len(),
                out.nodes,
                belief_secs * 1e3,
                search_secs * 1e3,
                crate::common::belief_counters(self.tracker.belief())
            ) + if limits.is_deterministic() {
                ""
            } else {
                " time-limited: NOT reproducible"
            },
        });
        self.last = Some(SearchDecision {
            moves,
            q,
            kc,
            score,
            worlds_used: out.used,
            worlds_drawn: worlds.len(),
            depth,
            nodes: out.nodes,
            belief_len,
            forced: false,
            belief_secs,
            search_secs,
        });
        policy
    }
}

/// Weighted sums over the searched worlds.
pub(crate) struct WorldsOut {
    /// Σ_w ω_w · p_w(m).
    pub q: Vec<f64>,
    /// Σ_w ω_w · p_w(m) over the worlds where our king is safe after m.
    pub q_safe: Vec<f64>,
    /// Σ_w ω_w over the worlds where our king is safe after m.
    pub w_safe: Vec<f64>,
    /// Σ_w ω_w over the searched worlds.
    pub weight: f64,
    pub used: usize,
    pub nodes: u64,
}

/// Win probabilities of every move (canonical order) in one world.
pub(crate) fn world_probs(
    s: &mut Searcher,
    pos: &Position,
    moves: &[Move],
    depth: u32,
    scale: f64,
) -> (Vec<f64>, u64) {
    s.clear();
    let scores = s.score_root_moves(pos, depth);
    let mut p = vec![f64::NAN; moves.len()];
    for (m, cp) in scores {
        if let Ok(i) = moves.binary_search(&m) {
            p[i] = win_prob(cp, scale);
        }
    }
    debug_assert!(p.iter().all(|x| !x.is_nan()), "world legal moves differ");
    for x in p.iter_mut() {
        if x.is_nan() {
            *x = 0.5;
        }
    }
    (p, s.nodes())
}

/// Searches `worlds` (in order) with the given searchers, in parallel when
/// there are several. With a node budget or deadline, worlds are processed
/// in batches of [`BATCH`] and the loop stops after the batch in which the
/// budget ran out. Results never depend on the number of searchers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_worlds(
    searchers: &mut [Searcher],
    states: &[Position],
    worlds: &[World],
    moves: &[Move],
    depth: u32,
    scale: f64,
    node_budget: Option<u64>,
    deadline: Option<Instant>,
) -> WorldsOut {
    let budgeted = node_budget.is_some() || deadline.is_some();
    let batch = if budgeted { BATCH } else { worlds.len().max(1) };
    let mut out = WorldsOut {
        q: vec![0.0; moves.len()],
        q_safe: vec![0.0; moves.len()],
        w_safe: vec![0.0; moves.len()],
        weight: 0.0,
        used: 0,
        nodes: 0,
    };
    for chunk in worlds.chunks(batch) {
        let results = run_batch(searchers, states, chunk, moves, depth, scale);
        for (&(_, w), (p, n)) in chunk.iter().zip(results) {
            for (j, &x) in p.iter().enumerate() {
                out.q[j] += w * x;
                // Exactly the "king capturable right after m" score.
                if x != KC_PROB {
                    out.q_safe[j] += w * x;
                    out.w_safe[j] += w;
                }
            }
            out.weight += w;
            out.nodes += n;
            out.used += 1;
        }
        if node_budget.is_some_and(|b| out.nodes >= b)
            || deadline.is_some_and(|d| Instant::now() >= d)
        {
            break;
        }
    }
    debug_assert!((out.weight - total_weight(&worlds[..out.used])).abs() < 1e-9);
    out
}

fn run_batch(
    searchers: &mut [Searcher],
    states: &[Position],
    chunk: &[World],
    moves: &[Move],
    depth: u32,
    scale: f64,
) -> Vec<WorldResult> {
    let workers = searchers.len().min(chunk.len()).max(1);
    if workers == 1 {
        let s = &mut searchers[0];
        return chunk
            .iter()
            .map(|&(i, _)| world_probs(s, &states[i], moves, depth, scale))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<WorldResult>>> =
        (0..chunk.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for s in searchers.iter_mut().take(workers) {
            let (next, slots) = (&next, &slots);
            sc.spawn(move || loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= chunk.len() {
                    break;
                }
                let r = world_probs(s, &states[chunk[k].0], moves, depth, scale);
                *slots[k].lock().unwrap() = Some(r);
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every world searched"))
        .collect()
}

impl FromConfig for SearchAgent {
    type Config = SearchConfig;
    fn from_config(cfg: SearchConfig) -> Self {
        SearchAgent::new(cfg)
    }
}

impl Agent for SearchAgent {
    fn name(&self) -> String {
        self.cfg.label()
    }

    fn new_game(&mut self, color: Color, seed: u64) {
        self.seed = seed;
        self.rng = Rng::new(seed);
        self.tracker.reset(color, seed);
        self.cache = None;
        self.info = None;
        self.last = None;
    }

    fn observe(&mut self, obs: &Observation) {
        self.cache = None;
        self.tracker.observe(obs);
    }

    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        let Some(obs) = self.tracker.decision_obs().cloned() else {
            return Vec::new();
        };
        if let Some((ply, l, p)) = &self.cache {
            if *ply == obs.ply && l == limits && limits.is_deterministic() {
                return p.clone();
            }
        }
        let p = self.decide(&obs, limits);
        self.cache = Some((obs.ply, *limits, p.clone()));
        p
    }

    fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }

    fn last_info(&self) -> Option<AgentInfo> {
        self.info.clone()
    }
}
