//! E6 `issearch` — PIMC plus observation-grouped subgames at the root.
//!
//! Per decision:
//!
//! 1. A legal capture of the (visible) enemy king → probability 1.
//! 2. P_kc(m), the posterior probability that the opponent can capture our
//!    king right after m, over the **whole** belief P (or a weighted
//!    systematic sample of `kcworlds` states when |P| is larger; `kcflat`
//!    flattens the belief weights for this estimate), with the
//!    make-move-free test of [`crate::kingsafe`].
//! 3. PIMC exactly as E5 `search` ([`crate::search`]): `worlds` posterior
//!    worlds, exact depth-`depth` root scores in win-probability space,
//!    `Q_pimc(m) = (1 − P_kc)·E[p | king safe] + P_kc·KC_PROB`.
//! 4. The best `cands` moves by PIMC score (more, up to `maxcands`, while
//!    an unevaluated move's PIMC score is above the best subgame score:
//!    the PIMC value is an upper bound of the grouped one) are each solved
//!    as an observation-grouped subgame on `gworlds` posterior worlds
//!    ([`crate::isgame`]): the opponent replies knowing the world, we pick
//!    one follow-up per observation we would actually receive. This removes
//!    PIMC's strategy fusion at our next move. `solver=fixed` (default):
//!    the opponent plays its PIMC reply in every world and we best-respond
//!    per observation; `solver=cfr`: the subgame is solved by CFR+ with the
//!    opponent playing `(1 − soft)·σ + soft·π_prior` (σ its CFR strategy,
//!    π_prior the belief's opponent move model). Measured (README): a pure
//!    best responder (`soft=0`) is too pessimistic; `soft=0.3` beats E5
//!    clearly but loses much more to E4 than E5 does; `fixed` gains
//!    against E5 and holds E5's result against E4. With `gmode=gap` the
//!    move's safe value is the PIMC value
//!    minus the subgame's fusion gap (`pimc_on_table − subgame value`,
//!    measured on the same leaves); with `gmode=replace` it is the subgame
//!    value itself.
//! 5. score = Q − `lambda`·P_kc; moves outside the evaluated set are capped
//!    below the worst evaluated one; policy = softmax(score/`temp`) mixed
//!    with `mix` uniform.
//!
//! Determinism: world tables and PIMC worlds are computed with searchers
//! cleared per world and collected in world order; CFR+ is sequential.
//! The policy is bit-identical for any `threads` (tested). `Limits::depth`
//! overrides `depth`; `Limits::nodes` is a node budget for the whole
//! decision (PIMC batches of 8 worlds until half of it is used, then
//! subgames, at least one; checked between units, so reproducible);
//! `Limits::time_ms` likewise by wall clock (NOT reproducible). Whenever a
//! budget cuts the work short, `last_info().notes` says so ("budget hit").

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use fow_belief::{BeliefConfig, MovePrior};
use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation};
use fow_engine::policy::sorted_moves;
use fow_engine::registry::FromConfig;
use fow_engine::{engine_config, Agent, AgentInfo, EngineConfig, Limits};
use fow_search::{SearchConfig as AbConfig, Searcher};

use crate::common::{
    argmax, decision_seed, make_policy, one_hot, sample_worlds, status_str, visible_king_capture,
    PriorChoice, Tracker, KC_PROB,
};
use crate::isgame::{world_table, Subgame, TableParams};
use crate::kingsafe::KingTest;
use crate::search::search_worlds;

/// How a subgame is solved (`solver=`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Solver {
    /// The opponent plays its PIMC reply in every world; we best-respond
    /// per observation group.
    Fixed,
    /// CFR+ on the subgame (opponent best-responds knowing the world).
    Cfr,
}

impl fmt::Display for Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Solver::Fixed => "fixed",
            Solver::Cfr => "cfr",
        })
    }
}

impl FromStr for Solver {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "fixed" => Ok(Solver::Fixed),
            "cfr" => Ok(Solver::Cfr),
            _ => Err(format!("expected fixed|cfr, got {s:?}")),
        }
    }
}

/// Which CFR value is used (`gval=`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GVal {
    /// Opponent's best response to our average strategy (pessimistic).
    Lower,
    /// Midpoint of the lower and upper bounds.
    Mid,
    /// Our best response to the opponent's average strategy.
    Upper,
}

impl fmt::Display for GVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GVal::Lower => "lower",
            GVal::Mid => "mid",
            GVal::Upper => "upper",
        })
    }
}

impl FromStr for GVal {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "lower" => Ok(GVal::Lower),
            "mid" => Ok(GVal::Mid),
            "upper" => Ok(GVal::Upper),
            _ => Err(format!("expected lower|mid|upper, got {s:?}")),
        }
    }
}

/// How the subgame value enters the move score (`gmode=`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GMode {
    /// PIMC safe value minus the fusion gap measured on the subgame worlds.
    Gap,
    /// The subgame value itself.
    Replace,
}

impl fmt::Display for GMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GMode::Gap => "gap",
            GMode::Replace => "replace",
        })
    }
}

impl FromStr for GMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gap" => Ok(GMode::Gap),
            "replace" => Ok(GMode::Replace),
            _ => Err(format!("expected gap|replace, got {s:?}")),
        }
    }
}

engine_config! {
    /// E6 configuration.
    pub struct IsSearchConfig: "issearch" {
        worlds: usize = 64, "PIMC worlds sampled from the belief per decision (all of P if |P| <= worlds)";
        depth: u32 = 3, "PIMC alpha-beta depth per world (plies, + quiescence)";
        gworlds: usize = 32, "worlds of the observation-grouped subgames (0 = no subgames: PIMC only)";
        cands: usize = 4, "root moves (best PIMC scores first) solved as subgames";
        maxcands: usize = 8, "... continuing up to this many while an unsolved move's PIMC score beats the best subgame score";
        solver: Solver = Solver::Fixed, "subgame solution: fixed (the opponent plays its PIMC reply in every world, we best-respond per observation) | cfr (CFR+; the opponent knows the world)";
        iters: usize = 128, "CFR+ iterations per subgame (solver=cfr)";
        gval: GVal = GVal::Mid, "CFR value (solver=cfr): lower (opponent best response) | mid | upper (our best response)";
        gmode: GMode = GMode::Gap, "gap: PIMC value minus the subgame's fusion gap | replace: subgame value";
        soft: f32 = 0.0, "solver=cfr: weight of the belief's opponent move model in the subgame opponent's play (0 = best responder; 0.3 beats E5 but loses to E4)";
        gmargin: i32 = 150, "subgame leaves: follow-ups more than this many cp below the best get fail-soft upper bounds instead of exact values (0 = all exact)";
        gext: bool = false, "subgame leaves: danger extensions as in the PIMC search (false: follow-up + quiescence only)";
        kcworlds: usize = 65536, "states for P(king capturable): all of P if |P| <= kcworlds, else a weighted sample";
        kcflat: f64 = 0.0, "P(king capturable) with belief weights w^(1-kcflat): 0 = posterior, 1 = every state of P equally (robust to an over-confident opponent model)";
        temp: f32 = 0.0, "softmax temperature over the scores in win-probability units (0 = uniform over the best)";
        lambda: f32 = 0.0, "extra penalty lambda * P(our king capturable right after the move)";
        scale: f64 = 400.0, "win-probability logistic scale (cp per factor 10 of odds)";
        states: usize = 200000, "belief cap max_states (children of an expansion beyond it are resampled to half)";
        replays: u32 = 0, "belief replays per game after the (sampled) belief lost every state";
        parents: usize = 50000, "belief max_parents (0 = states)";
        lookback: usize = 1, "belief lookback snapshots (0 = off)";
        prior: PriorChoice = PriorChoice::Adapt, "opponent model in the belief: uniform|softmax|fitted|refit|rich|adapt (fitted: the default until opponent model v2)";
        mix: f32 = 0.0, "uniform mixing weight";
        threads: usize = 1, "worker threads for the world searches and subgame tables (results identical for any value)";
        ttmb: usize = 4, "transposition table MiB per worker";
    }
}

impl IsSearchConfig {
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

/// Unsolved moves are capped this far (win-probability units) below the
/// worst solved one.
const UNSOLVED_MARGIN: f64 = 1e-5;

/// One root move solved as a subgame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubgameInfo {
    /// Index into [`IsDecision::moves`].
    pub idx: usize,
    /// PIMC on the subgame table, and the subgame value (both
    /// `E[win prob | king safe after the move]` over the subgame worlds).
    pub pimc: f64,
    pub value: f64,
    /// CFR bounds (NaN for `solver=fixed`).
    pub lower: f64,
    pub upper: f64,
    /// Safe worlds, (world, reply) pairs, observation groups.
    pub worlds: usize,
    pub replies: usize,
    pub groups: usize,
    pub nodes: u64,
}

/// Details of the last decision (diagnostics, tests, analysis tools).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IsDecision {
    pub moves: Vec<Move>,
    /// PIMC Q(m) (kcmix with the exact P_kc).
    pub q_pimc: Vec<f64>,
    /// P_kc(m) over the belief.
    pub kc: Vec<f64>,
    /// States used for P_kc (|P| when exact).
    pub kc_states: usize,
    /// Final Q (after the subgame corrections) and score Q − λ·P_kc.
    pub q: Vec<f64>,
    pub score: Vec<f64>,
    /// Arg-max of the PIMC scores and of the final scores.
    pub pimc_best: usize,
    pub best: usize,
    pub subgames: Vec<SubgameInfo>,
    pub worlds_used: usize,
    pub worlds_drawn: usize,
    pub gworlds_drawn: usize,
    pub depth: u32,
    pub nodes: u64,
    pub belief_len: usize,
    pub forced: bool,
    /// A node / time budget cut the work short.
    pub budget_hit: bool,
    pub belief_secs: f64,
    /// P_kc, PIMC (including P_kc) and subgame wall-clock seconds.
    pub kc_secs: f64,
    pub pimc_secs: f64,
    pub subgame_secs: f64,
}

/// Policy of the current decision point: (ply, limits, policy).
type CachedPolicy = (u32, Limits, Vec<(Move, f32)>);

/// E6: PIMC + observation-grouped subgames.
pub struct IsSearchAgent {
    cfg: IsSearchConfig,
    seed: u64,
    rng: Rng,
    tracker: Tracker,
    searchers: Vec<Searcher>,
    cache: Option<CachedPolicy>,
    info: Option<AgentInfo>,
    last: Option<IsDecision>,
}

impl IsSearchAgent {
    pub fn new(cfg: IsSearchConfig) -> IsSearchAgent {
        IsSearchAgent {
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

    pub fn config(&self) -> &IsSearchConfig {
        &self.cfg
    }

    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }

    /// Details of the last (non-cached) decision.
    pub fn last_decision(&self) -> Option<&IsDecision> {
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
            self.info = Some(AgentInfo {
                value: king_capture.map(|_| 1.0),
                belief_size: Some(belief_len),
                notes: format!(
                    "forced {m} belief={belief_len} {} belief_ms={:.2} search_ms=0",
                    status_str(status),
                    belief_secs * 1e3
                ),
            });
            self.last = Some(IsDecision {
                moves: moves.clone(),
                forced: true,
                belief_len,
                belief_secs,
                ..IsDecision::default()
            });
            return one_hot(&moves, m);
        }
        if belief_len == 0 {
            let p = 1.0 / moves.len() as f32;
            self.info = Some(AgentInfo {
                value: None,
                belief_size: Some(0),
                notes: "empty belief: uniform".into(),
            });
            return moves.iter().map(|&m| (m, p)).collect();
        }
        self.ensure_searchers();
        let cfg = self.cfg.clone();
        let belief = self.tracker.belief();
        let states = belief.states();
        let depth = limits.depth.unwrap_or(cfg.depth).max(1);
        let budget = limits.nodes;
        let deadline = limits.time_ms.map(|ms| t0 + Duration::from_millis(ms));
        // Half of a budget for PIMC, the rest for the subgames.
        let pimc_deadline = limits
            .time_ms
            .map(|ms| t0 + Duration::from_millis(ms.div_ceil(2)));

        // 2. P_kc over the belief.
        let kc_seed = decision_seed(self.seed, obs.ply, 2);
        let kc_worlds = if cfg.kcflat > 0.0 {
            let e = 1.0 - cfg.kcflat.clamp(0.0, 1.0);
            let w: Vec<f64> = belief.weights().iter().map(|&x| x.powf(e)).collect();
            systematic(&w, cfg.kcworlds.max(1), kc_seed)
        } else {
            sample_worlds(belief, cfg.kcworlds.max(1), kc_seed)
        };
        let kt = KingTest::new(&states[kc_worlds[0].0], &moves, us);
        let kc = kt.probs(states, &kc_worlds);
        let kc_secs = t0.elapsed().as_secs_f64();

        // 3. PIMC.
        let worlds = sample_worlds(belief, cfg.worlds, decision_seed(self.seed, obs.ply, 1));
        let out = search_worlds(
            &mut self.searchers,
            states,
            &worlds,
            &moves,
            depth,
            cfg.scale,
            budget.map(|b| b.div_ceil(2)),
            pimc_deadline,
        );
        let mut budget_hit = out.used < worlds.len();
        let safe_pimc: Vec<Option<f64>> = (0..moves.len())
            .map(|j| (out.w_safe[j] > 0.0).then(|| out.q_safe[j] / out.w_safe[j]))
            .collect();
        let q_of = |j: usize, safe: Option<f64>| match safe {
            Some(s) => (1.0 - kc[j]) * s + kc[j] * KC_PROB,
            None if kc[j] >= 1.0 => KC_PROB,
            // Every searched world was a king loss but the belief says
            // otherwise: no information about the safe worlds.
            None => (1.0 - kc[j]) * (out.q[j] / out.weight.max(1e-300)) + kc[j] * KC_PROB,
        };
        let q_pimc: Vec<f64> = (0..moves.len()).map(|j| q_of(j, safe_pimc[j])).collect();
        let lambda = cfg.lambda as f64;
        let pimc_score: Vec<f64> = q_pimc
            .iter()
            .zip(&kc)
            .map(|(q, k)| q - lambda * k)
            .collect();
        let pimc_secs = t0.elapsed().as_secs_f64();
        let mut nodes = out.nodes;

        // 4. Subgames.
        let t1 = Instant::now();
        let mut q = q_pimc.clone();
        let mut score = pimc_score.clone();
        let mut subgames: Vec<SubgameInfo> = Vec::new();
        let mut gworlds_drawn = 0;
        if cfg.gworlds > 0 && cfg.cands > 0 {
            let gw = sample_worlds(belief, cfg.gworlds, decision_seed(self.seed, obs.ply, 3));
            gworlds_drawn = gw.len();
            let mut order: Vec<usize> = (0..moves.len()).collect();
            order.sort_by(|&a, &b| pimc_score[b].total_cmp(&pimc_score[a]).then(a.cmp(&b)));
            let prior: Option<&dyn MovePrior> = (cfg.soft > 0.0).then(|| &**belief.prior());
            let tp = TableParams {
                us,
                scale: cfg.scale,
                ext: cfg.gext,
                margin: cfg.gmargin,
            };
            let maxc = cfg.maxcands.max(cfg.cands);
            let mut best_g = f64::NEG_INFINITY;
            let mut k = 0;
            while k < order.len() && k < maxc {
                let j = order[k];
                if k >= cfg.cands && pimc_score[j] <= best_g {
                    break;
                }
                if k > 0
                    && (budget.is_some_and(|b| nodes >= b)
                        || deadline.is_some_and(|d| Instant::now() >= d))
                {
                    budget_hit = true;
                    break;
                }
                k += 1;
                if kc[j] >= 1.0 {
                    // A certain king loss: nothing to solve.
                    best_g = best_g.max(score[j]);
                    continue;
                }
                let tables = par_map(&mut self.searchers, gw.len(), |s, i| {
                    world_table(s, &states[gw[i].0], moves[j], &tp, prior)
                });
                let sg = Subgame::assemble(moves[j], &gw, tables);
                nodes += sg.nodes;
                let (w, r, g) = sg.counts();
                let mut info = SubgameInfo {
                    idx: j,
                    worlds: w,
                    replies: r,
                    groups: g,
                    nodes: sg.nodes,
                    lower: f64::NAN,
                    upper: f64::NAN,
                    ..SubgameInfo::default()
                };
                if w > 0 {
                    info.pimc = sg.pimc();
                    info.value = match cfg.solver {
                        Solver::Fixed => sg.fixed_reply(),
                        Solver::Cfr => {
                            let sol = sg.solve(cfg.iters, cfg.soft as f64);
                            info.lower = sol.lower;
                            info.upper = sol.upper;
                            match cfg.gval {
                                GVal::Lower => sol.lower,
                                GVal::Mid => sol.mid(),
                                GVal::Upper => sol.upper,
                            }
                        }
                    };
                    let safe = match cfg.gmode {
                        GMode::Replace => info.value,
                        GMode::Gap => {
                            let base = safe_pimc[j].unwrap_or(info.pimc);
                            (base - (info.pimc - info.value)).clamp(KC_PROB, 1.0)
                        }
                    };
                    q[j] = (1.0 - kc[j]) * safe + kc[j] * KC_PROB;
                    score[j] = q[j] - lambda * kc[j];
                }
                best_g = best_g.max(score[j]);
                subgames.push(info);
            }
            if !subgames.is_empty() {
                // Unsolved moves never rank above the worst solved one.
                let floor = subgames
                    .iter()
                    .map(|s| score[s.idx])
                    .fold(f64::INFINITY, f64::min);
                let solved: Vec<bool> = {
                    let mut v = vec![false; moves.len()];
                    for s in &subgames {
                        v[s.idx] = true;
                    }
                    v
                };
                for (j, s) in score.iter_mut().enumerate() {
                    // Strictly below, so that ties never favour them.
                    if !solved[j] && *s > floor - UNSOLVED_MARGIN {
                        *s = floor - UNSOLVED_MARGIN;
                    }
                }
            }
        }
        let subgame_secs = t1.elapsed().as_secs_f64();

        // 5. Policy.
        let policy = make_policy(&moves, &score, cfg.temp, cfg.mix);
        let best = argmax(&score);
        let pimc_best = argmax(&pimc_score);
        let sg_best = subgames.iter().find(|s| s.idx == best);
        let search_secs = t0.elapsed().as_secs_f64();
        self.info = Some(AgentInfo {
            value: Some(q[best].clamp(0.0, 1.0) as f32),
            belief_size: Some(belief_len),
            notes: format!(
                "best {} pimc_best {} q={:.3} q_pimc={:.3} kc={:.4} belief={belief_len} {} worlds={}/{} \
                 depth={depth} kc_states={} subgames={} gap={:.3} groups={} nodes={} \
                 belief_ms={:.2} kc_ms={:.2} pimc_ms={:.2} subgame_ms={:.2} search_ms={:.2} {}{}{}",
                moves[best],
                moves[pimc_best],
                q[best],
                q_pimc[best],
                kc[best],
                status_str(status),
                out.used,
                worlds.len(),
                kc_worlds.len(),
                subgames.len(),
                sg_best.map_or(0.0, |s| s.pimc - s.value),
                sg_best.map_or(0, |s| s.groups),
                nodes,
                belief_secs * 1e3,
                kc_secs * 1e3,
                pimc_secs * 1e3,
                subgame_secs * 1e3,
                search_secs * 1e3,
                crate::common::belief_counters(belief),
                if budget_hit { " budget hit" } else { "" },
                if limits.is_deterministic() {
                    ""
                } else {
                    " time-limited: NOT reproducible"
                },
            ),
        });
        self.last = Some(IsDecision {
            moves,
            q_pimc,
            kc,
            kc_states: kc_worlds.len(),
            q,
            score,
            pimc_best,
            best,
            subgames,
            worlds_used: out.used,
            worlds_drawn: worlds.len(),
            gworlds_drawn,
            depth,
            nodes,
            belief_len,
            forced: false,
            budget_hit,
            belief_secs,
            kc_secs,
            pimc_secs,
            subgame_secs,
        });
        policy
    }
}

/// [`sample_worlds`] for arbitrary weights: all states with normalised
/// weights if there are at most `k`, else `k` systematic weight-proportional
/// draws (a state drawn c times gets weight c/k).
fn systematic(w: &[f64], k: usize, seed: u64) -> Vec<(usize, f64)> {
    let n = w.len();
    let total: f64 = w.iter().sum();
    if n == 0 || total <= 0.0 {
        return (0..n).map(|i| (i, 1.0 / n as f64)).collect();
    }
    if n <= k {
        return w.iter().enumerate().map(|(i, &x)| (i, x / total)).collect();
    }
    let mut rng = Rng::new(seed);
    let step = total / k as f64;
    let mut u = rng.next_f64() * step;
    let mut out: Vec<(usize, f64)> = Vec::new();
    let mut acc = 0.0;
    let mut drawn = 0usize;
    for (i, &x) in w.iter().enumerate() {
        acc += x;
        let mut c = 0usize;
        while drawn < k && u < acc {
            c += 1;
            drawn += 1;
            u += step;
        }
        if c > 0 {
            out.push((i, c as f64));
        }
    }
    if drawn < k {
        let missing = (k - drawn) as f64;
        match out.last_mut() {
            Some(last) if last.0 == n - 1 => last.1 += missing,
            _ => out.push((n - 1, missing)),
        }
    }
    for e in out.iter_mut() {
        e.1 /= k as f64;
    }
    out
}

/// `f(searcher, i)` for `i in 0..n`, on the given searchers in parallel
/// (dynamic assignment), results in index order. Results must not depend
/// on which searcher ran them (callers clear the searcher per item).
fn par_map<T, F>(searchers: &mut [Searcher], n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(&mut Searcher, usize) -> T + Sync,
{
    let workers = searchers.len().min(n).max(1);
    if workers == 1 {
        let s = &mut searchers[0];
        return (0..n).map(|i| f(s, i)).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for s in searchers.iter_mut().take(workers) {
            let (next, slots, f) = (&next, &slots, &f);
            sc.spawn(move || loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let r = f(s, k);
                *slots[k].lock().unwrap() = Some(r);
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every item computed"))
        .collect()
}

impl FromConfig for IsSearchAgent {
    type Config = IsSearchConfig;
    fn from_config(cfg: IsSearchConfig) -> Self {
        IsSearchAgent::new(cfg)
    }
}

impl Agent for IsSearchAgent {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::make_agent;
    use fow_core::Game;

    /// Plays a game (we are White) against `opp` and returns every
    /// non-forced decision.
    fn play(spec: &str, opp: &str, seed: u64, plies: u32) -> Vec<IsDecision> {
        let mut a = IsSearchAgent::new(IsSearchConfig::parse(spec).unwrap());
        let mut b = make_agent(opp).unwrap();
        let mut g = Game::new().with_max_plies(plies);
        a.new_game(Color::White, seed);
        b.new_game(Color::Black, seed ^ 1);
        a.observe(&g.observation(Color::White));
        b.observe(&g.observation(Color::Black));
        let mut out = Vec::new();
        while !g.is_over() {
            let m = if g.side_to_move() == Color::White {
                let m = a.choose_move(&Limits::NONE);
                let d = a.last_decision().unwrap().clone();
                if !d.forced {
                    out.push(d);
                }
                m
            } else {
                b.choose_move(&Limits::NONE)
            };
            g.push(m).unwrap();
            a.observe(&g.observation(Color::White));
            b.observe(&g.observation(Color::Black));
        }
        out
    }

    /// Strip the wall-clock fields (and make the NaN bounds of
    /// `solver=fixed` comparable).
    fn untimed(mut v: Vec<IsDecision>) -> Vec<IsDecision> {
        for d in v.iter_mut() {
            d.belief_secs = 0.0;
            d.kc_secs = 0.0;
            d.pimc_secs = 0.0;
            d.subgame_secs = 0.0;
            for s in d.subgames.iter_mut() {
                for x in [&mut s.lower, &mut s.upper] {
                    if x.is_nan() {
                        *x = -1.0;
                    }
                }
            }
        }
        v
    }

    #[test]
    fn decisions_do_not_depend_on_thread_count() {
        let spec = "issearch:worlds=12,depth=2,gworlds=10,cands=3,maxcands=5,iters=16,states=5000";
        let opp = "search:worlds=8,depth=1,states=5000";
        // Both solvers (CFR with a soft opponent on even seeds).
        let games = |threads: usize| -> Vec<IsDecision> {
            (3..6)
                .flat_map(|seed| {
                    let solver = if seed % 2 == 0 {
                        "solver=cfr,soft=0.2"
                    } else {
                        "solver=fixed"
                    };
                    untimed(play(
                        &format!("{spec},{solver},threads={threads}"),
                        opp,
                        seed,
                        100,
                    ))
                })
                .collect()
        };
        let one = games(1);
        let three = games(3);
        assert!(one.len() >= 30, "{}", one.len());
        assert!(one.iter().any(|d| d.subgames.len() >= 3));
        // Bit-identical scores, subgame values and node counts.
        assert_eq!(one, three);
        // And reproducible run to run.
        assert_eq!(one, games(2));
    }

    #[test]
    fn subgames_are_bounded_by_pimc_and_respect_the_candidate_rule() {
        let d = play(
            "issearch:worlds=16,depth=3,gworlds=12,cands=2,maxcands=6,iters=32,states=5000,solver=cfr,soft=0,gval=lower",
            "guardian:temp=0.5",
            5,
            50,
        );
        let mut solved = 0;
        for x in &d {
            // Candidates in PIMC-score order; the first `cands` always.
            assert!(x.subgames.len() >= 2.min(x.moves.len()) || x.budget_hit);
            for s in &x.subgames {
                if s.worlds > 0 {
                    assert!(s.value <= s.pimc + 1e-9, "{s:?}");
                    assert!(s.lower <= s.upper + 1e-9, "{s:?}");
                    solved += 1;
                }
            }
            // Unsolved moves never outrank every solved one.
            let best = x.best;
            assert!(x.subgames.iter().any(|s| s.idx == best) || x.subgames.is_empty());
        }
        assert!(solved >= 30, "{solved}");
    }
}
