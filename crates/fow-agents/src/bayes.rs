//! E4 `bayes` — belief tracker + one-ply expected objective.
//!
//! Per decision (a visible king capture is played with probability 1):
//!
//! ```text
//! Q(m) = value · E_w[ v_w(m) ]  −  kc · P_kc(m)  +  info · IG(m)
//! ```
//!
//! over `worlds` posterior samples w (all of P with exact weights when
//! |P| ≤ `worlds`), where
//!
//! * `v_w(m)` — win probability of our position after `m` in world w:
//!   quiescence value (`qs=true`: [`Searcher::score_root_moves`] at depth 1,
//!   i.e. our move + full quiescence for both sides, king captures exact) or
//!   the static evaluation of the child (`qs=false`, king capture / king
//!   left capturable mapped to 1 / 0);
//! * `P_kc(m)` — posterior probability that the opponent can capture our
//!   king right after `m`;
//! * `IG(m)` — expected information gain: Σ over squares newly visible
//!   after `m` (in world w, averaged over worlds) of the belief's marginal
//!   entropy of that square's content (empty or one of the six enemy piece
//!   kinds), in nats.
//!
//! policy = softmax(Q / `temp`) mixed with `mix` uniform. Ignores
//! `Limits` (it is a fixed one-ply evaluation).

use fow_belief::BeliefConfig;
use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation};
use fow_engine::policy::sorted_moves;
use fow_engine::registry::FromConfig;
use fow_engine::{engine_config, Agent, AgentInfo, EngineConfig, Limits};
use fow_search::{SearchConfig as AbConfig, Searcher};
use std::time::Instant;

use crate::common::{
    argmax, decision_seed, king_capturable, make_policy, one_hot, sample_worlds, status_str,
    total_weight, visible_king_capture, win_prob, PriorChoice, Tracker,
};

engine_config! {
    /// E4 configuration.
    pub struct BayesConfig: "bayes" {
        worlds: usize = 256, "worlds sampled from the belief per decision (all of P if |P| <= worlds)";
        value: f32 = 1.0, "weight of E[win probability after the move]";
        kc: f32 = 1.0, "penalty weight of P(our king capturable right after the move)";
        info: f32 = 0.005, "weight of the expected information gain (nats of marginal entropy revealed)";
        qs: bool = true, "value by quiescence search (true) or static evaluation (false)";
        scale: f64 = 400.0, "win-probability logistic scale (cp per factor 10 of odds)";
        temp: f32 = 0.0, "softmax temperature over Q (0 = uniform over the best)";
        mix: f32 = 0.0, "uniform mixing weight";
        states: usize = 200000, "belief cap max_states (children of an expansion beyond it are resampled to half)";
        replays: u32 = 0, "belief replays per game after the (sampled) belief lost every state (0 = constraint sampling only)";
        parents: usize = 50000, "belief max_parents: parents beyond this are resampled away before an opponent-ply expansion, after our own observation filtered them (0 = states)";
        lookback: usize = 1, "belief lookback: state sets kept from before the last resamplings; when P empties it is regrown from them with the stored observations (0 = off)";
        prior: PriorChoice = PriorChoice::Adapt, "opponent model in the belief: uniform|softmax|fitted|refit|rich|adapt (fitted: the default until opponent model v2)";
    }
}

/// Details of the last decision.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BayesDecision {
    pub moves: Vec<Move>,
    pub value: Vec<f64>,
    pub kc: Vec<f64>,
    pub info: Vec<f64>,
    pub score: Vec<f64>,
    pub worlds: usize,
    pub belief_len: usize,
    pub forced: bool,
}

/// E4.
pub struct BayesAgent {
    cfg: BayesConfig,
    seed: u64,
    rng: Rng,
    tracker: Tracker,
    searcher: Option<Searcher>,
    cache: Option<(u32, Vec<(Move, f32)>)>,
    info: Option<AgentInfo>,
    last: Option<BayesDecision>,
}

/// Shannon entropy (nats) of a categorical distribution given by
/// (unnormalised) probabilities.
fn entropy(ps: &[f64]) -> f64 {
    let z: f64 = ps.iter().sum();
    if z <= 0.0 {
        return 0.0;
    }
    ps.iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| {
            let q = p / z;
            -q * q.ln()
        })
        .sum()
}

impl BayesConfig {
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

impl BayesAgent {
    pub fn new(cfg: BayesConfig) -> BayesAgent {
        BayesAgent {
            tracker: Tracker::with_config(cfg.belief_config()),
            cfg,
            seed: 0,
            rng: Rng::new(0),
            searcher: None,
            cache: None,
            info: None,
            last: None,
        }
    }

    pub fn config(&self) -> &BayesConfig {
        &self.cfg
    }

    pub fn last_decision(&self) -> Option<&BayesDecision> {
        self.last.as_ref()
    }

    fn decide(&mut self, obs: &Observation) -> Vec<(Move, f32)> {
        let belief_secs = self.tracker.take_secs();
        let t0 = Instant::now();
        let moves = sorted_moves(obs);
        let us = obs.observer;
        let belief = self.tracker.belief();
        let belief_len = belief.len();
        let status = belief.status();
        let king_capture = visible_king_capture(obs, &moves);
        if let Some(m) = king_capture.or((moves.len() == 1).then(|| moves[0])) {
            self.info = Some(AgentInfo {
                value: king_capture.map(|_| 1.0),
                belief_size: Some(belief_len),
                notes: format!(
                    "forced {m} belief={belief_len} belief_ms={:.2}",
                    belief_secs * 1e3
                ),
            });
            self.last = Some(BayesDecision {
                moves: moves.clone(),
                belief_len,
                forced: true,
                ..BayesDecision::default()
            });
            return one_hot(&moves, m);
        }
        if belief_len == 0 {
            let p = 1.0 / moves.len() as f32;
            return moves.iter().map(|&m| (m, p)).collect();
        }
        let worlds = sample_worlds(
            belief,
            self.cfg.worlds,
            decision_seed(self.seed, obs.ply, 3),
        );
        let tw = total_weight(&worlds).max(1e-300);
        let states = belief.states();

        // Marginal entropy of every fogged square (only if used).
        let use_info = self.cfg.info != 0.0;
        let mut h = [0.0f64; 64];
        if use_info {
            let marg = belief.marginals();
            let fog = !obs.visible;
            for (sq, hs) in h.iter_mut().enumerate() {
                if fog & (1u64 << sq) == 0 {
                    continue;
                }
                let mut ps = [0.0f64; 7];
                for (k, p) in ps.iter_mut().take(6).enumerate() {
                    *p = marg.piece[k][sq];
                }
                ps[6] = marg.empty[sq];
                *hs = entropy(&ps);
            }
        }

        let n = moves.len();
        let mut value = vec![0.0; n];
        let mut kc = vec![0.0; n];
        let mut ig = vec![0.0; n];
        let scale = self.cfg.scale;
        let searcher = self.searcher.get_or_insert_with(|| {
            Searcher::new(AbConfig {
                tt_mb: 1,
                ..AbConfig::default()
            })
        });
        let mut nodes = 0u64;
        for &(i, w) in &worlds {
            let pos = &states[i];
            if self.cfg.qs {
                let (p, nn) = crate::search::world_probs(searcher, pos, &moves, 1, scale);
                nodes += nn;
                for (v, x) in value.iter_mut().zip(&p) {
                    *v += w * x;
                }
            }
            for (j, &m) in moves.iter().enumerate() {
                let child = pos.after(m);
                let capturable = king_capturable(&child, us);
                if capturable {
                    kc[j] += w;
                }
                if !self.cfg.qs {
                    let p = if pos.captures_king(m) {
                        1.0
                    } else if capturable {
                        0.0
                    } else {
                        win_prob(-searcher.static_eval(&child), scale)
                    };
                    value[j] += w * p;
                }
                if use_info {
                    let newly = child.visible(us) & !obs.visible;
                    let mut s = 0.0;
                    let mut b = newly;
                    while b != 0 {
                        let sq = b.trailing_zeros() as usize;
                        b &= b - 1;
                        s += h[sq];
                    }
                    ig[j] += w * s;
                }
            }
        }
        for j in 0..n {
            value[j] /= tw;
            kc[j] /= tw;
            ig[j] /= tw;
        }
        let (wv, wk, wi) = (
            self.cfg.value as f64,
            self.cfg.kc as f64,
            self.cfg.info as f64,
        );
        let score: Vec<f64> = (0..n)
            .map(|j| wv * value[j] - wk * kc[j] + wi * ig[j])
            .collect();
        let policy = make_policy(&moves, &score, self.cfg.temp, self.cfg.mix);
        let best = argmax(&score);
        let search_secs = t0.elapsed().as_secs_f64();
        self.info = Some(AgentInfo {
            value: Some(value[best].clamp(0.0, 1.0) as f32),
            belief_size: Some(belief_len),
            notes: format!(
                "best {} v={:.3} kc={:.3} ig={:.2} belief={belief_len} {} worlds={} nodes={nodes} \
                 belief_ms={:.2} search_ms={:.2}",
                moves[best],
                value[best],
                kc[best],
                ig[best],
                status_str(status),
                worlds.len(),
                belief_secs * 1e3,
                search_secs * 1e3
            ),
        });
        self.last = Some(BayesDecision {
            moves,
            value,
            kc,
            info: ig,
            score,
            worlds: worlds.len(),
            belief_len,
            forced: false,
        });
        policy
    }
}

impl FromConfig for BayesAgent {
    type Config = BayesConfig;
    fn from_config(cfg: BayesConfig) -> Self {
        BayesAgent::new(cfg)
    }
}

impl Agent for BayesAgent {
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

    fn policy(&mut self, _limits: &Limits) -> Vec<(Move, f32)> {
        let Some(obs) = self.tracker.decision_obs().cloned() else {
            return Vec::new();
        };
        if let Some((ply, p)) = &self.cache {
            if *ply == obs.ply {
                return p.clone();
            }
        }
        let p = self.decide(&obs);
        self.cache = Some((obs.ply, p.clone()));
        p
    }

    fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }

    fn last_info(&self) -> Option<AgentInfo> {
        self.info.clone()
    }
}
