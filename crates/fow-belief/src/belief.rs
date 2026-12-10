//! The belief tracker: [`Belief`].

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use fow_core::bitboard::squares_of;
use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation, PieceKind, Position};
use rayon::prelude::*;

use crate::expand::{Batch, ExpandCounts, ExpandCtx};
use crate::key::{group_parts, materialize_entries, merge_transpositions, Entry, KeyKind, Sources};
use crate::prior::{MovePrior, PriorConfig};
use crate::recovery::{ConstraintSampler, Tracker};
use crate::resample::{mix_seed, resample, sample_without_replacement};

/// Parents per rayon task during expansion. Chunks are processed
/// independently and their outputs combined in chunk order, so results
/// never depend on the thread count.
const CHUNK: usize = 256;
/// Parents per sequential "super chunk"; after each one the accumulated
/// children may be compacted (merged / resampled) to bound memory.
const SUPER_CHUNK: usize = 1 << 15;
/// Seed variants of lookback regrowths (replays use 1, 2, ...).
const LOOKBACK_EPOCH: u64 = 1 << 32;

/// Configuration of a [`Belief`].
///
/// Every option added after the first release defaults to "off", so the
/// default configuration behaves exactly as it always did.
#[derive(Clone, Debug, PartialEq)]
pub struct BeliefConfig {
    /// Cap on |P|. When an update produces more states, P is resampled
    /// (unbiased, weight-proportional, seeded) down to [`Self::resample_target`].
    pub max_states: usize,
    /// Size after resampling; `None` = `max_states / 2`.
    pub resample_to: Option<usize>,
    /// Seed of every random choice (resampling, recovery).
    pub seed: u64,
    /// Built-in opponent model (ignored by [`Belief::with_prior`]).
    pub prior: PriorConfig,
    /// Optional count-based compute guard: before an opponent-ply expansion,
    /// parents beyond this many are resampled away (unbiased). `None` = no
    /// guard beyond `max_states`. Never depends on wall-clock time.
    ///
    /// With `max_parents < max_states` the cap is applied *after* our own
    /// move's observation has filtered the set ("delayed resampling"): the
    /// children of an expansion are kept (up to `max_states`), our next
    /// observation removes the inconsistent ones for free, and only then
    /// are the parents of the next expansion resampled.
    pub max_parents: Option<usize>,
    /// Replays (of the stored observation history with a new seed) tried
    /// per recovery event when a *sampled* belief becomes empty. Nothing is
    /// random before the first resampling, so the replay starts from a
    /// checkpoint of the last exact state set (kept from the first
    /// resampling on; up to `max_states` extra states of memory). `0`
    /// disables replays and the checkpoint.
    pub replay_attempts: u32,
    /// Total replay budget per game.
    pub max_total_replays: u32,
    /// Distinct states constraint sampling tries to produce.
    pub recovery_samples: usize,
    /// Candidate draws constraint sampling may make.
    pub recovery_attempts: usize,
    /// Minimum number of parents for parallel expansion. Only affects speed,
    /// never results.
    pub parallel_threshold: usize,
    /// **Lookback regrowth** (0 = off, the default): number of snapshots
    /// kept. A snapshot is the state set right before an opponent-ply
    /// expansion that resampled (after our own move's filter, before the
    /// `max_parents` cap); the truth leaves a sampled P only at a
    /// resampling, so the last `lookback` resamplings can be undone. When
    /// P becomes empty, P is regrown from the newest snapshot, re-running
    /// the stored observations with a new seed and the caps
    /// [`Self::lookback_parents`] / [`Self::lookback_states`]; with the
    /// future observations known, each over-cap set is resampled only after
    /// the next own-move observation has filtered it. If that regrowth
    /// empties too, the next older snapshot is tried. Tried before replays
    /// and constraint sampling. A regrowth from a snapshot that was exact
    /// whose caps are never hit is exact again. Memory: up to `lookback`
    /// sets of ≤ `max_states` states.
    pub lookback: usize,
    /// Parent cap during a regrowth (`None` = `max_states`).
    pub lookback_parents: Option<usize>,
    /// Cap on the children of a regrowth expansion while the next own-move
    /// observation is still to be applied (`None` = 2 × `max_states`).
    pub lookback_states: Option<usize>,
    /// Total regrowth budget per game.
    pub max_total_lookbacks: u32,
}

impl Default for BeliefConfig {
    fn default() -> Self {
        BeliefConfig {
            max_states: 1_000_000,
            resample_to: None,
            seed: 0,
            prior: PriorConfig::default(),
            max_parents: None,
            replay_attempts: 2,
            max_total_replays: 4,
            recovery_samples: 1024,
            recovery_attempts: 100_000,
            parallel_threshold: 512,
            lookback: 0,
            lookback_parents: None,
            lookback_states: None,
            max_total_lookbacks: 8,
        }
    }
}

impl BeliefConfig {
    /// Size P is resampled to when it exceeds `max_states`.
    pub fn resample_target(&self) -> usize {
        self.resample_to
            .unwrap_or(self.max_states / 2)
            .clamp(1, self.max_states.max(1))
    }

    /// Resampling target for a cap other than `max_states` (same ratio).
    fn target_for(&self, cap: usize) -> usize {
        let cap = cap.max(1);
        if cap == self.max_states.max(1) {
            return self.resample_target();
        }
        let t = self.resample_target() as u128 * cap as u128 / self.max_states.max(1) as u128;
        (t as usize).clamp(1, cap)
    }
}

/// How the current state set relates to the true information set.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BeliefStatus {
    /// P is exactly the set of positions consistent with the observation
    /// history (weights = exact posterior under the move model).
    #[default]
    Exact,
    /// P is an unbiased weighted sample of that set (the cap was hit).
    Sampled,
    /// P was rebuilt by constraint sampling from the current observation.
    Approximate,
}

/// Statistics of a [`Belief`]. The timing fields are wall-clock
/// measurements for reporting only; nothing in the tracker depends on them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BeliefStats {
    pub len: usize,
    pub status: BeliefStatus,
    pub ply: u32,
    /// Observations processed.
    pub updates: u64,
    /// Largest |P| after any update.
    pub peak_len: usize,
    /// Resampling events (cap or compute guard).
    pub resamples: u64,
    /// Recoveries by successful replay.
    pub replay_recoveries: u64,
    /// Replays that also ended empty.
    pub failed_replays: u64,
    /// Recoveries by constraint sampling.
    pub constraint_recoveries: u64,
    /// Recoveries by regrowing from a recent snapshot (lookback).
    pub rejuvenations: u64,
    /// Lookback regrowths that also ended empty.
    pub failed_rejuvenations: u64,
    /// Observations that skipped plies (handled by constraint sampling).
    pub gaps: u64,
    /// Work of the last opponent-ply expansion.
    pub last_expand: ExpandCounts,
    /// Work of all expansions.
    pub total_expand: ExpandCounts,
    /// Wall-clock seconds of the last `update` (informational).
    pub last_update_seconds: f64,
    /// Breakdown of the last opponent-ply expansion (informational).
    pub last_phase_seconds: PhaseTimes,
    /// Summed breakdown of all expansions (informational).
    pub total_phase_seconds: PhaseTimes,
    /// Wall-clock seconds of all updates (informational).
    pub total_update_seconds: f64,
    /// `size_of::<Position>() + size_of::<f64>()`.
    pub bytes_per_state: usize,
    /// Approximate heap bytes of the state and weight vectors (current set,
    /// replay checkpoint and lookback snapshots).
    pub memory_bytes: usize,
}

/// Per-square enemy-piece probabilities under the belief (absolute squares,
/// `a1 = 0`; not flipped for Black).
#[derive(Clone, Debug, PartialEq)]
pub struct EnemyMarginals {
    /// The colour of the pieces described (the observer's opponent).
    pub enemy: Color,
    /// `piece[k][sq]` = P(enemy piece of kind `k` on `sq`).
    pub piece: [[f64; 64]; 6],
    /// `empty[sq]` = P(no piece of either colour on `sq`).
    pub empty: [f64; 64],
}

impl EnemyMarginals {
    /// P(some enemy piece on `sq`).
    pub fn enemy_occupied(&self, sq: usize) -> f64 {
        (0..6).map(|k| self.piece[k][sq]).sum()
    }

    /// Expected number of enemy pieces of kind `k`.
    pub fn expected_count(&self, k: PieceKind) -> f64 {
        self.piece[k.index()].iter().sum()
    }
}

/// The replayable part of the tracker.
#[derive(Clone)]
struct Core {
    states: Vec<Position>,
    weights: Vec<f64>,
    status: BeliefStatus,
    ply: u32,
    /// Seed variant (0 = original run, r = r-th replay, ...).
    epoch: u64,
    /// Resampling events of this lineage (part of the resampling seed).
    resample_events: u64,
    /// Resampling events performed by this core object (statistics).
    events_done: u64,
    /// The last exact state set, saved when the first resampling happened.
    /// Nothing before that point is random, so replaying from here is
    /// bit-identical to replaying the whole history from the start.
    checkpoint: Option<Arc<Checkpoint>>,
    /// Lookback snapshots, oldest first (at most `cfg.lookback`).
    snapshots: VecDeque<Arc<Snapshot>>,
    /// Mixture weights of a multi-component prior (empty otherwise).
    mix: Vec<f64>,
    /// Wall-clock seconds of the last expansion / merge (informational).
    times: PhaseTimes,
}

/// Exact parent set at ply `ply`, just before the first resampling.
struct Checkpoint {
    states: Vec<Position>,
    weights: Vec<f64>,
    ply: u32,
    mix: Vec<f64>,
}

/// A state set right before an opponent-ply expansion that resampled
/// (lookback).
struct Snapshot {
    states: Vec<Position>,
    weights: Vec<f64>,
    ply: u32,
    status: BeliefStatus,
    /// History index of the opponent observation that was expanded next.
    next_obs: usize,
    /// `Core::resample_events` when taken.
    resample_events: u64,
    mix: Vec<f64>,
}

/// Wall-clock breakdown of the last opponent-ply update (informational
/// only; nothing depends on it).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PhaseTimes {
    /// Generating and checking children.
    pub expand: f64,
    /// Sorting / merging transpositions, resampling, materialising states.
    pub merge: f64,
}

/// Why a step failed.
#[derive(Debug)]
enum StepError {
    Empty,
    Gap,
}

/// How an observation relates to the belief's current ply.
#[derive(Copy, Clone, Debug)]
enum ObsKind {
    /// Same ply as the belief: re-check consistency (start observation or a
    /// repeated feed).
    Same,
    /// Our own move was just played.
    Own(Move),
    /// The opponent just played (hidden) move.
    Opponent,
    /// Plies were skipped.
    Gap,
}

/// Caps of one step.
#[derive(Copy, Clone, Debug)]
struct Caps {
    /// Parent cap of an opponent-ply expansion.
    parents: Option<usize>,
    /// Cap on the merged children of an expansion.
    children: usize,
    /// Cap applied after the step (regrowth: after the own-move filter).
    after: Option<usize>,
}

impl Caps {
    fn normal(cfg: &BeliefConfig) -> Caps {
        Caps {
            parents: cfg.max_parents,
            children: cfg.max_states.max(1),
            after: None,
        }
    }
}

/// Belief over the hidden full position, from one player's observations.
///
/// See the crate documentation for the update semantics. All results are
/// deterministic functions of `(start position, observation stream,
/// config, prior)` — independent of thread count and wall-clock time.
#[derive(Clone)]
pub struct Belief {
    me: Color,
    cfg: BeliefConfig,
    prior: Arc<dyn MovePrior>,
    start: Position,
    core: Core,
    tracker: Tracker,
    history: Vec<Observation>,
    replays_used: u32,
    lookbacks_used: u32,
    recovery_events: u64,
    /// Resampling events of cores that were replaced or discarded.
    retired_resamples: u64,
    stats: BeliefStats,
}

impl fmt::Debug for Belief {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Belief")
            .field("me", &self.me)
            .field("ply", &self.core.ply)
            .field("len", &self.core.states.len())
            .field("status", &self.core.status)
            .field("prior", &self.prior.name())
            .finish()
    }
}

impl Belief {
    /// Belief from the standard initial position.
    pub fn new(me: Color, cfg: BeliefConfig) -> Self {
        Belief::from_start_position(me, Position::startpos(), cfg)
    }

    /// Belief from a public start position (e.g. a FEN the game started
    /// from). Ply numbering follows [`fow_core::Game::observation`]: the
    /// start is ply 0 regardless of the FEN's move counters.
    pub fn from_start_position(me: Color, start: Position, cfg: BeliefConfig) -> Self {
        let prior: Arc<dyn MovePrior> = Arc::from(cfg.prior.build());
        Belief::with_prior(me, start, cfg, prior)
    }

    /// Belief with a custom opponent model (`cfg.prior` is ignored).
    pub fn with_prior(
        me: Color,
        start: Position,
        cfg: BeliefConfig,
        prior: Arc<dyn MovePrior>,
    ) -> Self {
        let tracker = Tracker::new(me, &start);
        let mix = initial_mix(prior.as_ref());
        let mut b = Belief {
            me,
            prior,
            core: Core::new(start.clone(), 0, mix),
            tracker,
            history: Vec::new(),
            replays_used: 0,
            lookbacks_used: 0,
            recovery_events: 0,
            retired_resamples: 0,
            stats: BeliefStats::default(),
            cfg,
            start,
        };
        b.refresh_stats();
        b
    }

    /// Feeds the next observation. Every observation of the stream must be
    /// fed in order (the start observation may be fed or not; feeding an
    /// observation of the current ply again is a no-op).
    ///
    /// # Panics
    /// If `obs.observer != self.me()`.
    pub fn update(&mut self, obs: &Observation) {
        assert_eq!(obs.observer, self.me, "observation of the wrong player");
        let t0 = Instant::now();
        let kind = classify(self.core.ply, obs);
        if let ObsKind::Same = kind {
            if self.history.last().is_some_and(|h| h.same_info(obs)) {
                self.finish_update(t0);
                return;
            }
        }
        self.stats.updates += 1;
        self.tracker.observe(
            obs,
            match kind {
                ObsKind::Own(m) => Some(m),
                _ => None,
            },
        );
        self.history.push(obs.clone());
        let pos = self.history.len() - 1;

        let mut counts = None;
        let caps = Caps::normal(&self.cfg);
        let result = self.core.step(
            kind,
            obs,
            &self.cfg,
            self.prior.as_ref(),
            &mut counts,
            caps,
            pos,
        );
        if let Some(c) = counts {
            self.stats.last_expand = c;
            self.stats.total_expand.add(&c);
            let t = self.core.times;
            self.stats.last_phase_seconds = t;
            self.stats.total_phase_seconds.expand += t.expand;
            self.stats.total_phase_seconds.merge += t.merge;
        }
        match result {
            Ok(()) => {}
            Err(StepError::Gap) => {
                self.stats.gaps += 1;
                self.core.ply = obs.ply;
                self.constraint_recovery(obs);
            }
            Err(StepError::Empty) => {
                self.core.ply = obs.ply;
                if obs.outcome.is_none() {
                    self.recover(obs);
                }
            }
        }
        self.finish_update(t0);
    }

    fn finish_update(&mut self, t0: Instant) {
        let dt = t0.elapsed().as_secs_f64();
        self.stats.last_update_seconds = dt;
        self.stats.total_update_seconds += dt;
        self.refresh_stats();
    }

    fn refresh_stats(&mut self) {
        let s = &mut self.stats;
        s.len = self.core.states.len();
        s.status = self.core.status;
        s.ply = self.core.ply;
        s.peak_len = s.peak_len.max(s.len);
        let per = std::mem::size_of::<Position>() + std::mem::size_of::<f64>();
        s.bytes_per_state = per;
        let set_bytes = |n_states: usize, n_weights: usize| {
            n_states * std::mem::size_of::<Position>() + n_weights * std::mem::size_of::<f64>()
        };
        let mut mem = set_bytes(self.core.states.capacity(), self.core.weights.capacity());
        if let Some(cp) = &self.core.checkpoint {
            mem += set_bytes(cp.states.capacity(), cp.weights.capacity());
        }
        for sn in &self.core.snapshots {
            mem += set_bytes(sn.states.capacity(), sn.weights.capacity());
        }
        s.memory_bytes = mem;
        s.resamples = self.retired_resamples + self.core.events_done;
    }

    /// Recovery from an empty P (game not over).
    fn recover(&mut self, obs: &Observation) {
        self.recovery_events += 1;
        if self.lookback_recovery() {
            return;
        }
        if self.core.status == BeliefStatus::Sampled {
            let mut tries = 0;
            while tries < self.cfg.replay_attempts && self.replays_used < self.cfg.max_total_replays
            {
                tries += 1;
                self.replays_used += 1;
                let epoch = self.replays_used as u64;
                let (core, events) = self.replay(epoch);
                match core {
                    Some(core) => {
                        self.retired_resamples += self.core.events_done;
                        self.core = core;
                        self.stats.replay_recoveries += 1;
                        return;
                    }
                    None => {
                        self.retired_resamples += events;
                        self.stats.failed_replays += 1
                    }
                }
            }
        }
        self.constraint_recovery(obs);
    }

    /// Re-runs the whole observation history from the start with seed
    /// variant `epoch`. Returns the new core (if non-empty) and the number
    /// of resampling events performed.
    fn replay(&self, epoch: u64) -> (Option<Core>, u64) {
        let (mut core, after) = match &self.core.checkpoint {
            Some(cp) => (Core::from_checkpoint(cp, epoch), Some(cp.ply)),
            None => (
                Core::new(self.start.clone(), epoch, initial_mix(self.prior.as_ref())),
                None,
            ),
        };
        let mut scratch = None;
        let caps = Caps::normal(&self.cfg);
        for (i, obs) in self.history.iter().enumerate() {
            if after.is_some_and(|p| obs.ply <= p) {
                continue;
            }
            let kind = classify(core.ply, obs);
            if core
                .step(
                    kind,
                    obs,
                    &self.cfg,
                    self.prior.as_ref(),
                    &mut scratch,
                    caps,
                    i,
                )
                .is_err()
            {
                return (None, core.events_done);
            }
        }
        (Some(core), 0)
    }

    /// Lookback recovery: regrows P from the newest snapshot after which a
    /// resampling happened (then older ones), within the per-game budget.
    fn lookback_recovery(&mut self) -> bool {
        if self.cfg.lookback == 0 {
            return false;
        }
        let candidates: Vec<Arc<Snapshot>> = self
            .core
            .snapshots
            .iter()
            .rev()
            .filter(|s| s.resample_events < self.core.resample_events)
            .cloned()
            .collect();
        for snap in candidates {
            if self.lookbacks_used >= self.cfg.max_total_lookbacks {
                break;
            }
            self.lookbacks_used += 1;
            let epoch = LOOKBACK_EPOCH + self.lookbacks_used as u64;
            let (core, events) = self.regrow(&snap, epoch);
            match core {
                Some(core) => {
                    self.retired_resamples += self.core.events_done;
                    self.core = core;
                    self.stats.rejuvenations += 1;
                    return true;
                }
                None => {
                    self.retired_resamples += events;
                    self.stats.failed_rejuvenations += 1;
                }
            }
        }
        false
    }

    /// Regrows P from `snap` through the stored observations with seed
    /// variant `epoch` and the lookback caps.
    fn regrow(&self, snap: &Arc<Snapshot>, epoch: u64) -> (Option<Core>, u64) {
        let older: VecDeque<Arc<Snapshot>> = self
            .core
            .snapshots
            .iter()
            .take_while(|s| !Arc::ptr_eq(s, snap))
            .cloned()
            .collect();
        let cfg = &self.cfg;
        let mut core = Core::from_snapshot(snap, epoch, older, self.core.checkpoint.clone());
        let parents = cfg.lookback_parents.unwrap_or(cfg.max_states).max(1);
        let wide = cfg
            .lookback_states
            .unwrap_or(cfg.max_states.saturating_mul(2))
            .max(cfg.max_states.max(1));
        let mut scratch = None;
        let n = self.history.len();
        for i in snap.next_obs..n {
            let obs = &self.history[i];
            let kind = classify(core.ply, obs);
            let next_is_own = self
                .history
                .get(i + 1)
                .is_some_and(|o| o.ply == obs.ply + 1 && o.last_own_move.is_some());
            let caps = Caps {
                parents: Some(parents),
                children: if next_is_own {
                    wide
                } else {
                    cfg.max_states.max(1)
                },
                after: (!next_is_own).then_some(cfg.max_states.max(1)),
            };
            if core
                .step(kind, obs, cfg, self.prior.as_ref(), &mut scratch, caps, i)
                .is_err()
            {
                return (None, core.events_done);
            }
        }
        (Some(core), 0)
    }

    fn constraint_recovery(&mut self, obs: &Observation) {
        self.recovery_events += 1;
        self.stats.constraint_recoveries += 1;
        let seed = mix_seed(&[self.cfg.seed, 0xC0 ^ self.recovery_events, obs.ply as u64]);
        let states = self.sampler(obs, &self.tracker, seed).run();
        let n = states.len();
        self.core.states = states;
        self.core.weights = vec![1.0 / n.max(1) as f64; n];
        self.core.status = BeliefStatus::Approximate;
        self.core.ply = obs.ply;
    }

    fn sampler<'a>(
        &'a self,
        obs: &'a Observation,
        tracker: &'a Tracker,
        seed: u64,
    ) -> ConstraintSampler<'a> {
        ConstraintSampler {
            obs,
            start: &self.start,
            tracker,
            samples: self
                .cfg
                .recovery_samples
                .clamp(1, self.cfg.max_states.max(1)),
            attempts: self.cfg.recovery_attempts.max(1),
            seed,
        }
    }

    // ----- accessors -----

    /// The observer.
    pub fn me(&self) -> Color {
        self.me
    }

    /// |P|.
    pub fn len(&self) -> usize {
        self.core.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.core.states.is_empty()
    }

    /// The states of P (order: by state hash; same order as [`Self::weights`]).
    pub fn states(&self) -> &[Position] {
        &self.core.states
    }

    /// Normalised weights (posterior probabilities), same order as
    /// [`Self::states`].
    pub fn weights(&self) -> &[f64] {
        &self.core.weights
    }

    /// `true` while P is exactly the consistent set.
    pub fn is_exact(&self) -> bool {
        self.core.status == BeliefStatus::Exact
    }

    pub fn status(&self) -> BeliefStatus {
        self.core.status
    }

    /// Ply of the last processed observation.
    pub fn ply(&self) -> u32 {
        self.core.ply
    }

    pub fn config(&self) -> &BeliefConfig {
        &self.cfg
    }

    /// The opponent model.
    pub fn prior(&self) -> &Arc<dyn MovePrior> {
        &self.prior
    }

    /// Current mixture weights of a multi-component prior (empty for a
    /// single model; see [`MovePrior::num_components`]).
    pub fn mixture_weights(&self) -> &[f64] {
        &self.core.mix
    }

    /// The public start position.
    pub fn start_position(&self) -> &Position {
        &self.start
    }

    /// Every observation fed so far (repeated feeds excluded).
    pub fn history(&self) -> &[Observation] {
        &self.history
    }

    /// Enemy pieces we captured so far, by kind.
    pub fn enemy_captured(&self) -> [u32; 6] {
        self.tracker.captured
    }

    /// `k` distinct states drawn weight-proportionally without replacement
    /// (Efraimidis–Spirakis), each with its belief weight. Deterministic
    /// given `rng`'s state. Returns all states if `k >= len`.
    pub fn sample(&self, k: usize, rng: &mut Rng) -> Vec<(Position, f64)> {
        sample_without_replacement(&self.core.weights, k, rng)
            .into_iter()
            .map(|i| (self.core.states[i].clone(), self.core.weights[i]))
            .collect()
    }

    /// Like [`Self::sample`] with a fresh RNG seeded by `seed`.
    pub fn sample_seeded(&self, k: usize, seed: u64) -> Vec<(Position, f64)> {
        self.sample(k, &mut Rng::new(seed))
    }

    /// Per-square enemy-piece and emptiness probabilities.
    pub fn marginals(&self) -> EnemyMarginals {
        let enemy = !self.me;
        const MCHUNK: usize = 8192;
        let part = |states: &[Position], weights: &[f64]| -> Box<[[f64; 64]; 7]> {
            let mut acc = Box::new([[0.0f64; 64]; 7]);
            for (p, &w) in states.iter().zip(weights) {
                for k in PieceKind::ALL {
                    for sq in squares_of(p.pieces(enemy, k)) {
                        acc[k.index()][sq as usize] += w;
                    }
                }
                for sq in squares_of(!p.occupied()) {
                    acc[6][sq as usize] += w;
                }
            }
            acc
        };
        let st = &self.core.states;
        let wt = &self.core.weights;
        let parts: Vec<Box<[[f64; 64]; 7]>> = if st.len() >= 4 * MCHUNK {
            st.par_chunks(MCHUNK)
                .zip(wt.par_chunks(MCHUNK))
                .map(|(s, w)| part(s, w))
                .collect()
        } else {
            st.chunks(MCHUNK)
                .zip(wt.chunks(MCHUNK))
                .map(|(s, w)| part(s, w))
                .collect()
        };
        let mut m = EnemyMarginals {
            enemy,
            piece: [[0.0; 64]; 6],
            empty: [0.0; 64],
        };
        for p in parts {
            for k in 0..6 {
                for sq in 0..64 {
                    m.piece[k][sq] += p[k][sq];
                }
            }
            for sq in 0..64 {
                m.empty[sq] += p[6][sq];
            }
        }
        m
    }

    /// Shannon entropy of the weights, in nats.
    pub fn entropy(&self) -> f64 {
        self.core
            .weights
            .iter()
            .filter(|&&w| w > 0.0)
            .map(|&w| -w * w.ln())
            .sum()
    }

    /// Statistics (size, status, recoveries, work and timing of updates…).
    pub fn stats(&self) -> BeliefStats {
        self.stats.clone()
    }
}

/// Classifies `obs` relative to the belief's current ply.
fn classify(ply: u32, obs: &Observation) -> ObsKind {
    if obs.ply == ply {
        ObsKind::Same
    } else if obs.ply == ply + 1 {
        match obs.last_own_move {
            Some(m) => ObsKind::Own(m),
            None => ObsKind::Opponent,
        }
    } else {
        ObsKind::Gap
    }
}

/// Initial mixture weights of `prior` (empty for a single model).
fn initial_mix(prior: &dyn MovePrior) -> Vec<f64> {
    if prior.num_components() > 1 {
        prior.initial_weights()
    } else {
        Vec::new()
    }
}

impl Core {
    fn new(start: Position, epoch: u64, mix: Vec<f64>) -> Self {
        Core {
            states: vec![start],
            weights: vec![1.0],
            status: BeliefStatus::Exact,
            ply: 0,
            epoch,
            resample_events: 0,
            events_done: 0,
            checkpoint: None,
            snapshots: VecDeque::new(),
            mix,
            times: PhaseTimes::default(),
        }
    }

    fn from_checkpoint(cp: &Arc<Checkpoint>, epoch: u64) -> Self {
        Core {
            states: cp.states.clone(),
            weights: cp.weights.clone(),
            status: BeliefStatus::Exact,
            ply: cp.ply,
            epoch,
            resample_events: 0,
            events_done: 0,
            checkpoint: Some(cp.clone()),
            snapshots: VecDeque::new(),
            mix: cp.mix.clone(),
            times: PhaseTimes::default(),
        }
    }

    /// A core restarting from `snap` (whose expansion is re-run first;
    /// `older` are the lineage's snapshots before it).
    fn from_snapshot(
        snap: &Arc<Snapshot>,
        epoch: u64,
        older: VecDeque<Arc<Snapshot>>,
        checkpoint: Option<Arc<Checkpoint>>,
    ) -> Self {
        Core {
            states: snap.states.clone(),
            weights: snap.weights.clone(),
            status: snap.status,
            ply: snap.ply,
            epoch,
            resample_events: snap.resample_events,
            events_done: 0,
            checkpoint,
            snapshots: older,
            mix: snap.mix.clone(),
            times: PhaseTimes::default(),
        }
    }

    fn mark_sampled(&mut self) {
        if self.status == BeliefStatus::Exact {
            self.status = BeliefStatus::Sampled;
        }
    }

    fn rng_for_resample(&mut self, cfg: &BeliefConfig) -> Rng {
        self.resample_events += 1;
        self.events_done += 1;
        Rng::new(mix_seed(&[
            cfg.seed,
            self.epoch,
            self.ply as u64,
            self.resample_events,
        ]))
    }

    /// Resampling picks for a materialised set.
    fn picks_for(
        &mut self,
        weights: &[f64],
        target: usize,
        cfg: &BeliefConfig,
    ) -> Vec<(usize, f64)> {
        let mut rng = self.rng_for_resample(cfg);
        self.mark_sampled();
        resample(weights, target, &mut rng)
    }

    /// Resamples `(states, weights)` to at most `target` states (consumes
    /// the set).
    fn resample_set(
        &mut self,
        states: Vec<Position>,
        weights: Vec<f64>,
        target: usize,
        cfg: &BeliefConfig,
    ) -> (Vec<Position>, Vec<f64>) {
        let picks = self.picks_for(&weights, target, cfg);
        let mut out_s = Vec::with_capacity(picks.len());
        let mut out_w = Vec::with_capacity(picks.len());
        // `picks` is in increasing index order: move states out in one pass.
        let mut it = picks.into_iter().peekable();
        for (i, s) in states.into_iter().enumerate() {
            match it.peek() {
                Some(&(j, w)) if j == i => {
                    out_s.push(s);
                    out_w.push(w);
                    it.next();
                }
                Some(_) => {}
                None => break,
            }
        }
        (out_s, out_w)
    }

    /// Like [`Self::resample_set`] but copies the picks, leaving the input
    /// intact (for snapshots).
    fn resample_copy(
        &mut self,
        states: &[Position],
        weights: &[f64],
        target: usize,
        cfg: &BeliefConfig,
    ) -> (Vec<Position>, Vec<f64>) {
        let picks = self.picks_for(weights, target, cfg);
        let s = picks.iter().map(|&(i, _)| states[i].clone()).collect();
        let w = picks.iter().map(|&(_, w)| w).collect();
        (s, w)
    }

    /// Applies one observation. On error the state set is left empty or
    /// unchanged (the caller recovers). `pos` is the history index of `obs`.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        kind: ObsKind,
        obs: &Observation,
        cfg: &BeliefConfig,
        prior: &dyn MovePrior,
        counts: &mut Option<ExpandCounts>,
        caps: Caps,
        pos: usize,
    ) -> Result<(), StepError> {
        let me = obs.observer;
        let states = std::mem::take(&mut self.states);
        let weights = std::mem::take(&mut self.weights);
        let (mut states, mut weights) = match kind {
            ObsKind::Gap => {
                self.states = states;
                self.weights = weights;
                return Err(StepError::Gap);
            }
            ObsKind::Same => filter_par(states, weights, cfg, |s| {
                s.observation(me).same_info(obs).then(|| s.clone())
            }),
            ObsKind::Own(m) => {
                let (s, w) = filter_par(states, weights, cfg, |s| {
                    if s.side_to_move() != me || s.piece_at(m.from).is_none_or(|p| p.color != me) {
                        return None;
                    }
                    debug_assert!(s.is_legal(m), "own move {m} illegal in {s:?}");
                    let c = s.after(m);
                    c.observation(me).same_info(obs).then_some(c)
                });
                // Different raw e.p. squares can transpose after our move.
                merge_transpositions(s, w)
            }
            ObsKind::Opponent => {
                let was_exact = self.status == BeliefStatus::Exact;
                let keep = was_exact && cfg.replay_attempts > 0 && self.checkpoint.is_none();
                let snap = cfg.lookback > 0;
                let snap_events = self.resample_events;
                let snap_status = self.status;
                let mix_before = self.mix.clone();
                let (mut states, mut weights) = (states, weights);
                let mut cp = None;
                // The uncapped set, kept for the snapshot when the parent
                // cap resamples.
                let mut kept_full: Option<(Vec<Position>, Vec<f64>)> = None;
                if let Some(mp) = caps.parents {
                    if states.len() > mp.max(1) {
                        if keep {
                            cp = Some(Checkpoint {
                                states: states.clone(),
                                weights: weights.clone(),
                                ply: self.ply,
                                mix: mix_before.clone(),
                            });
                        }
                        if snap {
                            let (s, w) = self.resample_copy(&states, &weights, mp.max(1), cfg);
                            kept_full = Some((states, weights));
                            (states, weights) = (s, w);
                        } else {
                            (states, weights) = self.resample_set(states, weights, mp.max(1), cfg);
                        }
                    }
                }
                let (s, w, c) = self.expand(&states, &weights, obs, cfg, prior, caps.children);
                if keep && cp.is_none() && self.status != BeliefStatus::Exact {
                    let (fs, fw) = match &kept_full {
                        Some((fs, fw)) => (fs.clone(), fw.clone()),
                        None => (states.clone(), weights.clone()),
                    };
                    cp = Some(Checkpoint {
                        states: fs,
                        weights: fw,
                        ply: self.ply,
                        mix: mix_before.clone(),
                    });
                }
                if let Some(cp) = cp {
                    self.checkpoint = Some(Arc::new(cp));
                }
                // Only sets right before a resampling are worth keeping:
                // the truth leaves P only when P is resampled.
                if snap && self.resample_events > snap_events {
                    let (fs, fw) = kept_full.unwrap_or((states, weights));
                    self.snapshots.push_back(Arc::new(Snapshot {
                        states: fs,
                        weights: fw,
                        ply: self.ply,
                        status: snap_status,
                        next_obs: pos,
                        resample_events: snap_events,
                        mix: mix_before,
                    }));
                    while self.snapshots.len() > cfg.lookback {
                        self.snapshots.pop_front();
                    }
                }
                *counts = Some(c);
                (s, w)
            }
        };
        if let Some(cap) = caps.after {
            if states.len() > cap {
                (states, weights) = self.resample_set(states, weights, cfg.target_for(cap), cfg);
            }
        }
        self.ply = obs.ply;
        self.states = states;
        self.weights = weights;
        if self.normalise() {
            Ok(())
        } else {
            self.states.clear();
            self.weights.clear();
            Err(StepError::Empty)
        }
    }

    /// Opponent-ply expansion with transposition merging, memory-bounded
    /// compaction and the cap `max_states` on the merged children.
    ///
    /// Children are kept as compact entries. If more than
    /// `compaction_limit` entries accumulate, they are merged into a
    /// materialised pool (resampled if the pool exceeds `max_states`) and
    /// expansion continues; this bounds memory without depending on
    /// anything but counts.
    fn expand(
        &mut self,
        parents: &[Position],
        pweights: &[f64],
        obs: &Observation,
        cfg: &BeliefConfig,
        prior: &dyn MovePrior,
        max_states: usize,
    ) -> (Vec<Position>, Vec<f64>, ExpandCounts) {
        let mix = self.mix.clone();
        let mut ctx = ExpandCtx::new(obs, prior);
        ctx.mix = &mix;
        let mut mass = vec![0.0f64; mix.len()];
        let enemy = !obs.observer;
        // Exact 128-bit keys unless some parent has more than 16 enemy
        // pieces (possible only from exotic start FENs).
        let kind = if parents
            .iter()
            .all(|p| p.occupancy(enemy).count_ones() <= 16)
        {
            KeyKind::Exact
        } else {
            KeyKind::Hash
        };
        ctx.key_kind = kind;
        let ctx = ctx;
        let mut pool: Vec<Position> = Vec::new();
        // parts[0] = entries of the materialised pool, then one part per
        // expansion chunk.
        let mut parts: Vec<Vec<Entry>> = vec![Vec::new()];
        let mut n_entries = 0usize;
        let mut counts = ExpandCounts::default();
        let max_states = max_states.max(1);
        let compaction_limit = (8 * max_states).max(1 << 22);
        let mut base = 0usize;
        let mut t_merge = 0.0;
        let t0 = Instant::now();
        for (sp, sw) in parents
            .chunks(SUPER_CHUNK)
            .zip(pweights.chunks(SUPER_CHUNK))
        {
            let batches: Vec<Batch> = if sp.len() >= cfg.parallel_threshold.max(1) {
                sp.par_chunks(CHUNK)
                    .zip(sw.par_chunks(CHUNK))
                    .enumerate()
                    .map(|(ci, (p, w))| {
                        let mut b = Batch::default();
                        ctx.expand_slice(p, w, base + ci * CHUNK, &mut b);
                        b
                    })
                    .collect()
            } else {
                let mut b = Batch::default();
                ctx.expand_slice(sp, sw, base, &mut b);
                vec![b]
            };
            base += sp.len();
            for b in batches {
                counts.add(&b.counts);
                for (m, x) in mass.iter_mut().zip(&b.mass) {
                    *m += x;
                }
                if !b.entries.is_empty() {
                    n_entries += b.entries.len();
                    parts.push(b.entries);
                }
            }
            if n_entries > compaction_limit {
                let tm = Instant::now();
                let all = std::mem::take(&mut parts);
                let (s, w) = self.merge_and_cap(all, parents, &pool, kind, cfg, max_states);
                parts = vec![crate::key::pool_entries(&s, &w, kind, enemy)];
                n_entries = s.len();
                pool = s;
                t_merge += tm.elapsed().as_secs_f64();
            }
        }
        let tm = Instant::now();
        let (s, w) = self.merge_and_cap(parts, parents, &pool, kind, cfg, max_states);
        t_merge += tm.elapsed().as_secs_f64();
        self.times = PhaseTimes {
            expand: t0.elapsed().as_secs_f64() - t_merge,
            merge: t_merge,
        };
        if mix.len() > 1 {
            prior.adapt_weights(&mut self.mix, &mass);
        }
        (s, w, counts)
    }

    /// Groups entries (summing transpositions), resamples the groups if
    /// there are more than `max_states`, and materialises the survivors.
    fn merge_and_cap(
        &mut self,
        parts: Vec<Vec<Entry>>,
        parents: &[Position],
        pool: &[Position],
        kind: KeyKind,
        cfg: &BeliefConfig,
        max_states: usize,
    ) -> (Vec<Position>, Vec<f64>) {
        let src = Sources { parents, pool };
        let mut groups = group_parts(parts, src, kind);
        if groups.len() > max_states {
            let weights: Vec<f64> = groups.iter().map(|e| e.w).collect();
            let mut rng = self.rng_for_resample(cfg);
            let picks = resample(&weights, cfg.target_for(max_states), &mut rng);
            self.mark_sampled();
            groups = picks
                .into_iter()
                .map(|(i, w)| Entry { w, ..groups[i] })
                .collect();
        }
        materialize_entries(&groups, src)
    }

    /// Normalises the weights to sum 1 (sequential sum: deterministic).
    /// Returns `false` if P is empty or has no mass.
    fn normalise(&mut self) -> bool {
        if self.states.is_empty() {
            return false;
        }
        let total: f64 = self.weights.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return false;
        }
        let inv = 1.0 / total;
        for w in self.weights.iter_mut() {
            // Keep every state strictly positive (underflow guard).
            *w = (*w * inv).max(f64::MIN_POSITIVE);
        }
        true
    }
}

/// Order-preserving (parallel for large inputs) filter-map over states,
/// carrying weights along.
fn filter_par<F>(
    states: Vec<Position>,
    weights: Vec<f64>,
    cfg: &BeliefConfig,
    f: F,
) -> (Vec<Position>, Vec<f64>)
where
    F: Fn(&Position) -> Option<Position> + Sync,
{
    let run = |s: &[Position], w: &[f64]| -> (Vec<Position>, Vec<f64>) {
        let mut os = Vec::new();
        let mut ow = Vec::new();
        for (p, &x) in s.iter().zip(w) {
            if let Some(c) = f(p) {
                os.push(c);
                ow.push(x);
            }
        }
        (os, ow)
    };
    if states.len() >= cfg.parallel_threshold.max(1) * 8 {
        let parts: Vec<(Vec<Position>, Vec<f64>)> = states
            .par_chunks(4 * CHUNK)
            .zip(weights.par_chunks(4 * CHUNK))
            .map(|(s, w)| run(s, w))
            .collect();
        let n: usize = parts.iter().map(|p| p.0.len()).sum();
        let mut os = Vec::with_capacity(n);
        let mut ow = Vec::with_capacity(n);
        for (mut s, mut w) in parts {
            os.append(&mut s);
            ow.append(&mut w);
        }
        (os, ow)
    } else {
        run(&states, &weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::Game;

    /// Replaying from the checkpoint equals replaying from the start.
    #[test]
    fn checkpoint_replay_equals_full_replay() {
        let mut replays_compared = 0;
        for seed in 0..6u64 {
            let mut rng = Rng::new(seed);
            let mut game = Game::new().with_max_plies(50);
            let cfg = BeliefConfig {
                max_states: 3000,
                seed: 9,
                ..BeliefConfig::default()
            };
            let mut b = Belief::new(Color::Black, cfg);
            b.update(&game.observation(Color::Black));
            while !game.is_over() {
                let moves = game.legal_moves();
                game.push(moves[rng.below(moves.len())]).unwrap();
                b.update(&game.observation(Color::Black));
            }
            if b.core.status != BeliefStatus::Sampled || b.core.checkpoint.is_none() {
                continue;
            }
            let mut no_cp = b.clone();
            no_cp.core.checkpoint = None;
            for epoch in [1u64, 2] {
                let a = b.replay(epoch).0;
                let c = no_cp.replay(epoch).0;
                match (a, c) {
                    (Some(a), Some(c)) => {
                        assert_eq!(a.states, c.states);
                        assert_eq!(
                            a.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
                            c.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
                        );
                        replays_compared += 1;
                    }
                    (None, None) => replays_compared += 1,
                    _ => panic!("checkpoint replay and full replay disagree"),
                }
            }
        }
        assert!(replays_compared > 0);
    }

    /// The count-based compute guard limits the parents of an expansion.
    #[test]
    fn max_parents_guard() {
        let mut rng = Rng::new(3);
        let mut game = Game::new().with_max_plies(30);
        let cfg = BeliefConfig {
            max_parents: Some(50),
            ..BeliefConfig::default()
        };
        let mut b = Belief::new(Color::White, cfg);
        let mut guarded = false;
        while !game.is_over() {
            let moves = game.legal_moves();
            game.push(moves[rng.below(moves.len())]).unwrap();
            b.update(&game.observation(Color::White));
            let st = b.stats();
            assert!(st.last_expand.parents <= 50);
            guarded |= b.status() != BeliefStatus::Exact;
        }
        assert!(guarded);
    }

    /// Snapshots are kept only before resamplings and bounded in number;
    /// regrowing from the first one (still exact) with caps that are never
    /// hit reproduces the exact belief bit for bit.
    #[test]
    fn snapshots_and_exact_regrowth() {
        let mut rng = Rng::new(21);
        let mut game = Game::new().with_max_plies(24);
        let small = BeliefConfig {
            max_states: 300,
            lookback: 50,
            ..BeliefConfig::default()
        };
        let mut b = Belief::new(Color::White, small);
        let mut e = Belief::new(Color::White, BeliefConfig::default());
        let mut few = Belief::new(
            Color::White,
            BeliefConfig {
                max_states: 300,
                lookback: 2,
                ..BeliefConfig::default()
            },
        );
        for x in [&mut b, &mut e, &mut few] {
            x.update(&game.observation(Color::White));
        }
        while !game.is_over() {
            let moves = game.legal_moves();
            game.push(moves[rng.below(moves.len())]).unwrap();
            for x in [&mut b, &mut e, &mut few] {
                x.update(&game.observation(Color::White));
            }
            assert!(few.core.snapshots.len() <= 2);
            for s in b.core.snapshots.iter() {
                assert!(s.resample_events < b.core.resample_events);
            }
        }
        assert!(e.is_exact());
        assert!(!b.is_exact());
        assert!(!b.core.snapshots.is_empty());
        let snap = b.core.snapshots[0].clone();
        assert_eq!(snap.status, BeliefStatus::Exact);
        let mut wide = b.clone();
        wide.cfg.max_states = 10_000_000;
        let (core, _) = wide.regrow(&snap, 77);
        let core = core.expect("exact regrowth is non-empty");
        assert_eq!(core.states, e.core.states);
        assert_eq!(
            core.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            e.core
                .weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(core.status, BeliefStatus::Exact);
        // With the real caps the regrowth is a fresh sample of the cap size.
        if let (Some(c), _) = b.regrow(&snap, 78) {
            assert!(c.states.len() <= 300);
            let obs = b.history.last().unwrap();
            for s in &c.states {
                assert!(s.observation(Color::White).same_info(obs));
            }
        }
    }
}
