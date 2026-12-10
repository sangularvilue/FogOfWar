//! Building blocks shared by the belief-based agents (E4 `bayes`, E5
//! `search`): the observation-driven belief tracker, opponent-model
//! presets, posterior world sampling, king-danger estimates and the
//! value-to-policy step.
//!
//! Everything here is a deterministic function of the agent's seed and
//! observation stream (DESIGN.md §5). Wall-clock time is only *measured*
//! (for reports), never used for a decision unless `Limits::time_ms` is set.

use std::fmt;
use std::str::FromStr;

use fow_belief::{Belief, BeliefConfig, BeliefStatus, PriorConfig, PriorKind};
use fow_core::bitboard::bb;
use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation, PieceKind, Position};
use fow_engine::mix_seed;
use fow_engine::policy::{mix_uniform, softmax};
use fow_search::{mate_distance, score_to_win_prob_with_scale};

use crate::presets;

/// Opponent move model used inside the belief (`prior=` parameter).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PriorChoice {
    /// π(m) = 1/n.
    Uniform,
    /// fow-belief's hand-set softmax weights (T = 1, ε = 0.04).
    Softmax,
    /// Maximum-likelihood weights fitted on engine games
    /// (`examples/fit_prior.rs`, see [`presets::fitted`]).
    Fitted,
    /// The same 11 features refit on E4/E5/E6/network games and human
    /// games (`examples/prior_lab.rs`, see [`presets::refit`]).
    Refit,
    /// fow-belief's rich prior (30 features) fitted on the same data
    /// ([`presets::rich`]).
    Rich,
    /// Online-weighted mixture of the rich model and per-opponent-family
    /// fits, reweighted by our own observations ([`presets::adapt`]).
    Adapt,
}

/// Every [`PriorChoice`] value name (for help texts).
pub const PRIOR_NAMES: &str = "uniform|softmax|fitted|refit|rich|adapt";

impl PriorChoice {
    pub fn config(self) -> PriorConfig {
        match self {
            PriorChoice::Uniform => PriorConfig::uniform(),
            PriorChoice::Softmax => PriorConfig::default(),
            PriorChoice::Fitted => presets::fitted(),
            PriorChoice::Refit => presets::refit(),
            PriorChoice::Rich => presets::rich(),
            PriorChoice::Adapt => presets::adapt(),
        }
    }

    /// Every choice.
    pub const ALL: [PriorChoice; 6] = [
        PriorChoice::Uniform,
        PriorChoice::Softmax,
        PriorChoice::Fitted,
        PriorChoice::Refit,
        PriorChoice::Rich,
        PriorChoice::Adapt,
    ];
}

impl fmt::Display for PriorChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PriorChoice::Uniform => "uniform",
            PriorChoice::Softmax => "softmax",
            PriorChoice::Fitted => "fitted",
            PriorChoice::Refit => "refit",
            PriorChoice::Rich => "rich",
            PriorChoice::Adapt => "adapt",
        })
    }
}

impl FromStr for PriorChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "uniform" | "u" => Ok(PriorChoice::Uniform),
            "softmax" | "hand" | "handset" | "s" => Ok(PriorChoice::Softmax),
            "fitted" | "fit" | "f" => Ok(PriorChoice::Fitted),
            "refit" => Ok(PriorChoice::Refit),
            "rich" => Ok(PriorChoice::Rich),
            "adapt" | "mixture" => Ok(PriorChoice::Adapt),
            _ => Err(format!("expected {PRIOR_NAMES}, got {s:?}")),
        }
    }
}

/// The belief configuration of the agents' `states` / `prior` / `replays`
/// parameters (everything else at the fow-belief defaults).
pub fn belief_config(max_states: usize, prior: PriorChoice, replays: u32) -> BeliefConfig {
    BeliefConfig {
        max_states: max_states.max(16),
        prior: prior.config(),
        replay_attempts: replays.min(2),
        max_total_replays: replays,
        ..BeliefConfig::default()
    }
}

/// The belief parameters of the belief-based agents (see their parameter
/// docs); [`BeliefKnobs::config`] maps them onto a [`BeliefConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeliefKnobs {
    /// `max_states`.
    pub states: usize,
    /// `max_parents` (0 = `states`, i.e. no delayed resampling).
    pub parents: usize,
    /// Total replays per game.
    pub replays: u32,
    /// Lookback snapshots (0 = off).
    pub lookback: usize,
    pub prior: PriorChoice,
}

impl BeliefKnobs {
    pub fn config(&self) -> BeliefConfig {
        let mut cfg = belief_config(self.states, self.prior, self.replays);
        if self.parents > 0 && self.parents < cfg.max_states {
            cfg.max_parents = Some(self.parents.max(16));
            // Regrowths use the same parent cap (their children cap is
            // 2 × max_states until our next observation has filtered them).
            cfg.lookback_parents = cfg.max_parents;
        }
        cfg.lookback = self.lookback;
        cfg
    }
}

/// Seed of the belief of an agent seeded with `agent_seed`.
pub fn belief_seed(agent_seed: u64) -> u64 {
    mix_seed(agent_seed, 0xBE11_EF00)
}

/// The belief plus the current observation, fed only from `observe()`.
pub struct Tracker {
    color: Color,
    cfg: BeliefConfig,
    belief: Belief,
    obs: Option<Observation>,
    /// Belief-update seconds since the last decision (informational).
    pending_secs: f64,
    /// ... attributed to the last decision.
    last_secs: f64,
}

impl Tracker {
    /// `replays`: total belief replays allowed per game when a sampled
    /// belief loses every state (each replay re-runs the history from the
    /// last exact checkpoint; 0 = go straight to constraint sampling).
    pub fn new(max_states: usize, prior: PriorChoice, replays: u32) -> Tracker {
        Tracker::with_config(belief_config(max_states, prior, replays))
    }

    /// Tracker with an explicit belief configuration (its `seed` is
    /// replaced by one derived from the agent seed at every
    /// [`Tracker::reset`]).
    pub fn with_config(cfg: BeliefConfig) -> Tracker {
        Tracker {
            color: Color::White,
            belief: Belief::new(Color::White, cfg.clone()),
            cfg,
            obs: None,
            pending_secs: 0.0,
            last_secs: 0.0,
        }
    }

    /// Starts a new game: fresh belief seeded from the agent seed.
    pub fn reset(&mut self, color: Color, seed: u64) {
        self.color = color;
        let cfg = BeliefConfig {
            seed: belief_seed(seed),
            ..self.cfg.clone()
        };
        self.belief = Belief::new(color, cfg);
        self.obs = None;
        self.pending_secs = 0.0;
        self.last_secs = 0.0;
    }

    /// Feeds one observation. The final observation (game over) is stored
    /// but not tracked: nothing is decided after it.
    pub fn observe(&mut self, obs: &Observation) {
        if obs.observer != self.color {
            // Not ours: ignore rather than panic (the referee never does this).
            return;
        }
        if obs.outcome.is_none() {
            self.belief.update(obs);
            self.pending_secs += self.belief.stats().last_update_seconds;
        }
        self.obs = Some(obs.clone());
    }

    /// Marks a decision point: belief time accumulated since the previous
    /// decision is attributed to this one.
    pub fn take_secs(&mut self) -> f64 {
        if self.pending_secs > 0.0 {
            self.last_secs = self.pending_secs;
            self.pending_secs = 0.0;
        }
        self.last_secs
    }

    pub fn color(&self) -> Color {
        self.color
    }

    pub fn belief(&self) -> &Belief {
        &self.belief
    }

    pub fn current(&self) -> Option<&Observation> {
        self.obs.as_ref()
    }

    /// The current observation if a decision is due (our turn, game on).
    pub fn decision_obs(&self) -> Option<&Observation> {
        self.obs
            .as_ref()
            .filter(|o| o.is_my_turn() && o.outcome.is_none())
    }
}

/// A sampled world: index into [`Belief::states`] and its weight (weights
/// of a sample sum to 1).
pub type World = (usize, f64);

/// Draws up to `k` worlds from the posterior.
///
/// * `|P| <= k`: every state with its exact posterior weight.
/// * otherwise: systematic (low-variance) resampling — `k` evenly spaced
///   points on the cumulative weight with one random offset; a state drawn
///   `c` times becomes one world of weight `c / k`. Unbiased, and heavy
///   states are searched once instead of repeatedly.
///
/// Worlds come in belief order (by state hash, i.e. unrelated to content),
/// so any prefix is a fair sub-sample. Deterministic given `seed`.
pub fn sample_worlds(belief: &Belief, k: usize, seed: u64) -> Vec<World> {
    let w = belief.weights();
    let n = w.len();
    if n == 0 {
        return Vec::new();
    }
    let k = k.max(1);
    let total: f64 = w.iter().sum();
    if n <= k {
        return w.iter().enumerate().map(|(i, &x)| (i, x / total)).collect();
    }
    let mut rng = Rng::new(seed);
    let step = total / k as f64;
    let mut u = rng.next_f64() * step;
    let mut out: Vec<World> = Vec::new();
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
        // Rounding at the very end of the cumulative sum.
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

/// Sum of the weights of `worlds`.
pub fn total_weight(worlds: &[World]) -> f64 {
    worlds.iter().map(|w| w.1).sum()
}

/// Whether `us`'s king can be captured by the side to move of `pos`
/// (i.e. right after our move, in that world).
#[inline]
pub fn king_capturable(pos: &Position, us: Color) -> bool {
    pos.king_square(us)
        .is_some_and(|k| pos.attacks_square(!us, k))
}

/// P_kc(m): posterior probability (over `worlds`) that the opponent can
/// capture our king right after each of `moves`.
pub fn king_capture_probs(
    states: &[Position],
    worlds: &[World],
    moves: &[Move],
    us: Color,
) -> Vec<f64> {
    let mut kc = vec![0.0; moves.len()];
    let tw = total_weight(worlds).max(1e-300);
    for &(i, w) in worlds {
        let pos = &states[i];
        for (j, &m) in moves.iter().enumerate() {
            if king_capturable(&pos.after(m), us) {
                kc[j] += w;
            }
        }
    }
    for x in kc.iter_mut() {
        *x /= tw;
    }
    kc
}

/// Marginal entropy (nats) of every square's content under the belief:
/// empty or one of the six enemy piece kinds; 0 on visible squares.
pub fn square_entropies(belief: &Belief, obs: &Observation) -> [f64; 64] {
    let mut h = [0.0f64; 64];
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
        let z: f64 = ps.iter().sum();
        if z > 0.0 {
            *hs = ps
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|&p| -(p / z) * (p / z).ln())
                .sum();
        }
    }
    h
}

/// IG(m): posterior expectation (over `worlds`) of the summed marginal
/// entropy `h` of the squares that become visible after each move.
pub fn info_gain(
    states: &[Position],
    worlds: &[World],
    moves: &[Move],
    obs: &Observation,
    h: &[f64; 64],
) -> Vec<f64> {
    let us = obs.observer;
    let mut ig = vec![0.0; moves.len()];
    let tw = total_weight(worlds).max(1e-300);
    for &(i, w) in worlds {
        let pos = &states[i];
        for (j, &m) in moves.iter().enumerate() {
            let mut b = pos.after(m).visible(us) & !obs.visible;
            let mut s = 0.0;
            while b != 0 {
                s += h[b.trailing_zeros() as usize];
                b &= b - 1;
            }
            ig[j] += w * s;
        }
    }
    for x in ig.iter_mut() {
        *x /= tw;
    }
    ig
}

/// A legal king capture on the visible board (first in canonical order).
pub fn visible_king_capture(obs: &Observation, moves: &[Move]) -> Option<Move> {
    let king = obs.enemy_visible[PieceKind::King.index()];
    moves.iter().copied().find(|m| king & bb(m.to) != 0)
}

/// One-hot policy on `m`.
pub fn one_hot(moves: &[Move], m: Move) -> Vec<(Move, f32)> {
    moves
        .iter()
        .map(|&x| (x, if x == m { 1.0 } else { 0.0 }))
        .collect()
}

/// Softmax policy over `scores` (canonical move order) with temperature
/// `temp` (0 = uniform over the arg-max set) and uniform mixing `mix`.
pub fn make_policy(moves: &[Move], scores: &[f64], temp: f32, mix: f32) -> Vec<(Move, f32)> {
    // Scores are compared in f32 (as the softmax helper does); round once
    // so that ties are exact.
    let s: Vec<f32> = scores.iter().map(|&x| x as f32).collect();
    let mut p = softmax(&s, temp);
    mix_uniform(&mut p, mix);
    moves.iter().copied().zip(p).collect()
}

/// Index of the highest score (first on ties).
pub fn argmax(scores: &[f64]) -> usize {
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] {
            best = i;
        }
    }
    best
}

/// Belief bookkeeping counters for `AgentInfo::notes`: resampling events,
/// successful / failed replays, constraint-sampling recoveries, peak |P|.
pub fn belief_counters(b: &Belief) -> String {
    let s = b.stats();
    format!(
        "resamples={} replays={}/{} recoveries={} peak={}",
        s.resamples, s.replay_recoveries, s.failed_replays, s.constraint_recoveries, s.peak_len
    )
}

/// Short belief description for `AgentInfo::notes`.
pub fn status_str(s: BeliefStatus) -> &'static str {
    match s {
        BeliefStatus::Exact => "exact",
        BeliefStatus::Sampled => "sampled",
        BeliefStatus::Approximate => "approx",
    }
}

/// Name of a prior kind (for notes).
pub fn prior_kind_str(p: &PriorConfig) -> &'static str {
    match p.kind {
        PriorKind::Uniform => "uniform",
        PriorKind::Softmax => "softmax",
        PriorKind::Rich => "rich",
        PriorKind::Mixture => "mixture",
    }
}

/// Win probability of a search score: [`score_to_win_prob_with_scale`] for
/// ordinary scores, clamped to `[1e-3, 1 − 1e-3]`; king-capture ("mate")
/// scores map outside that range, to `1 − 1e-6·d` (win in `d` plies) and
/// `1e-6·d` (loss in `d` plies). So a forced king capture beats any
/// ordinary score, the fastest forced win is preferred (no
/// procrastination) and among forced losses the slowest.
#[inline]
pub fn win_prob(cp: i32, scale: f64) -> f64 {
    match mate_distance(cp) {
        Some(d) if cp > 0 => 1.0 - MATE_STEP * d.min(200) as f64,
        Some(d) => MATE_STEP * d.min(200) as f64,
        None => score_to_win_prob_with_scale(cp, scale).clamp(1e-3, 1.0 - 1e-3),
    }
}

/// Win-probability step per ply of king-capture distance in [`win_prob`].
pub const MATE_STEP: f64 = 1e-6;

/// [`win_prob`] of the score −(MATE − 1): our king is captured on the very
/// next ply (i.e. it is capturable right after our move).
pub const KC_PROB: f64 = MATE_STEP;

/// Per-decision RNG seed derived from the agent seed and the ply.
pub fn decision_seed(agent_seed: u64, ply: u32, stream: u64) -> u64 {
    mix_seed(mix_seed(agent_seed, 0xDEC1_5104 ^ stream), ply as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::Game;

    #[test]
    fn mate_scores_prefer_fast_wins() {
        use fow_search::MATE;
        assert!(win_prob(MATE, 400.0) > win_prob(MATE - 2, 400.0));
        assert!(win_prob(MATE - 2, 400.0) > win_prob(2000, 400.0));
        assert!(win_prob(-(MATE - 1), 400.0) < win_prob(-(MATE - 3), 400.0));
        assert!(win_prob(-(MATE - 3), 400.0) < win_prob(-2000, 400.0));
        assert_eq!(win_prob(-(MATE - 1), 400.0), KC_PROB);
        assert!(win_prob(30_000 - 120, 400.0) > win_prob(29_000, 400.0));
        assert_eq!(win_prob(0, 400.0), 0.5);
    }

    #[test]
    fn prior_choice_round_trip() {
        for p in PriorChoice::ALL {
            assert_eq!(p.to_string().parse::<PriorChoice>().unwrap(), p);
        }
        assert!("nope".parse::<PriorChoice>().is_err());
    }

    #[test]
    fn systematic_sampling_is_unbiased_and_deterministic() {
        let mut g = Game::new();
        let mut b = Belief::new(Color::White, BeliefConfig::default());
        b.update(&g.observation(Color::White));
        for m in ["e2e4", "h7h6"] {
            g.push(Move::from_uci(m).unwrap()).unwrap();
            b.update(&g.observation(Color::White));
        }
        assert!(b.len() > 10);
        // All states when k >= |P|.
        let all = sample_worlds(&b, 1000, 1);
        assert_eq!(all.len(), b.len());
        assert!((total_weight(&all) - 1.0).abs() < 1e-12);
        // Systematic sampling: weights are multiples of 1/k, sum 1.
        let k = 7;
        let s = sample_worlds(&b, k, 3);
        assert_eq!(s, sample_worlds(&b, k, 3));
        assert!((total_weight(&s) - 1.0).abs() < 1e-12);
        assert!(s.len() <= k);
        for &(_, w) in &s {
            let c = w * k as f64;
            assert!((c - c.round()).abs() < 1e-9);
        }
        // Average inclusion frequency ≈ weight.
        let mut freq = vec![0.0; b.len()];
        let reps = 4000;
        for seed in 0..reps {
            for (i, w) in sample_worlds(&b, k, seed) {
                freq[i] += w / reps as f64;
            }
        }
        for (f, w) in freq.iter().zip(b.weights()) {
            assert!((f - w).abs() < 0.02, "{f} vs {w}");
        }
    }
}
