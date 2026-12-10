//! [`VecEnv`]: `N` learner-vs-opponent games stepped in parallel (see the
//! crate docs).
//!
//! Protocol (learner-centric, gym-like):
//!
//! ```text
//! env = VecEnv::new(cfg, &[("guardian", 1.0), ("external:self", 1.0)])
//! loop {
//!     while !env.pending_external().is_empty() {            // external opponents to move
//!         env.write_external_inputs(&ids, tensors, masks);    // their OWN inputs / masks
//!         env.step_external(&ids, &actions)?;                 //   (raw: env.external_raw(&ids))
//!     }
//!     env.write_learner_inputs(tensors, masks);               // the learner's decision in every env
//!     let (rewards, terminated, truncated, episodes) = env.results();   //   (raw: env.learner_raw())
//!     env.step(&learner_actions)?;                            // one action per env
//! }
//! ```
//!
//! The stepping logic is independent of the input format: it only feeds
//! each seat's [`SeatEncoder`] (chosen by [`VecEnvConfig::encoding`]) and
//! keeps each seat's latest observation for move decoding / masks.
//!
//! Engine opponents move inside [`VecEnv::step`]; finished episodes restart
//! automatically (the planes after a `terminated` / `truncated` step belong
//! to the first decision of the next episode).

use fow_core::bitboard::squares_of;
use fow_core::encode::{action_to_move, legal_action_mask, orient};
use fow_core::rng::Rng;
use fow_core::{Color, DrawReason, Game, Move, Observation, Outcome, NUM_ACTIONS};
use fow_data::datagen::outcome_code;
use fow_engine::{mix_seed, Agent, Limits};
use rayon::prelude::*;

use crate::encoder::{InputKind, ObsEncoding, RawBatch, SeatEncoder};

/// Builds an engine from a registry spec (the Python bindings pass their
/// own `build_agent`, so one function decides which engines exist).
pub type AgentFactory = fn(&str) -> Result<Box<dyn Agent>, String>;

/// [`fow_agents::make_agent`]: every honest engine (E0–E5).
pub fn default_agent_factory(spec: &str) -> Result<Box<dyn Agent>, String> {
    fow_agents::make_agent(spec)
}

/// The learner's colour per episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LearnerColor {
    /// White in episode `k` of env `i` iff `i + k` is even: balanced over
    /// envs and over time.
    Alternate,
    White,
    Black,
    /// Drawn per episode from the episode's seed.
    Random,
}

impl LearnerColor {
    fn pick(self, env: usize, episode: u64, rng: &mut Rng) -> Color {
        match self {
            LearnerColor::Alternate => {
                if (env as u64 + episode).is_multiple_of(2) {
                    Color::White
                } else {
                    Color::Black
                }
            }
            LearnerColor::White => Color::White,
            LearnerColor::Black => Color::Black,
            LearnerColor::Random => {
                if rng.chance(0.5) {
                    Color::White
                } else {
                    Color::Black
                }
            }
        }
    }

    /// `"alternate"`, `"white"` / `"0"`, `"black"` / `"1"`, `"random"`.
    pub fn parse(s: &str) -> Result<LearnerColor, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "alternate" | "alt" => Ok(LearnerColor::Alternate),
            "white" | "w" | "0" => Ok(LearnerColor::White),
            "black" | "b" | "1" => Ok(LearnerColor::Black),
            "random" => Ok(LearnerColor::Random),
            o => Err(format!("learner colour must be alternate, white, black or random, got {o:?}")),
        }
    }
}

/// Who plays the opponent seat of an episode.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OpponentKind {
    /// A registry engine spec, played inside the env.
    Engine(String),
    /// Moves supplied by the caller ([`VecEnv::step_external`]); the label
    /// tells the caller which policy to use (e.g. a league snapshot).
    External(String),
}

impl OpponentKind {
    /// `"external"` / `"external:<label>"` → [`OpponentKind::External`];
    /// anything else is an engine spec.
    pub fn parse(s: &str) -> OpponentKind {
        let t = s.trim();
        if t == "external" {
            OpponentKind::External(String::new())
        } else if let Some(label) = t.strip_prefix("external:") {
            OpponentKind::External(label.to_string())
        } else {
            OpponentKind::Engine(t.to_string())
        }
    }

    /// The canonical name (accepted back by [`OpponentKind::parse`]).
    pub fn name(&self) -> String {
        match self {
            OpponentKind::Engine(s) => s.clone(),
            OpponentKind::External(l) if l.is_empty() => "external".to_string(),
            OpponentKind::External(l) => format!("external:{l}"),
        }
    }

    pub fn is_external(&self) -> bool {
        matches!(self, OpponentKind::External(_))
    }
}

/// Settings of a [`VecEnv`].
#[derive(Clone, Debug)]
pub struct VecEnvConfig {
    pub num_envs: usize,
    pub seed: u64,
    /// Threads of the env's private rayon pool (0 = all cores). Results do
    /// not depend on it.
    pub threads: usize,
    /// Ply cap: reaching it ends the episode as a draw, reported as
    /// `truncated`. At least 2 (every episode then has a learner decision).
    pub max_plies: u32,
    pub learner_color: LearnerColor,
    /// Input encoder of both seats (default: v2 feature planes).
    pub encoding: ObsEncoding,
    /// Limits handed to engine opponents.
    pub limits: Limits,
}

impl Default for VecEnvConfig {
    fn default() -> Self {
        VecEnvConfig {
            num_envs: 1,
            seed: 0,
            threads: 1,
            max_plies: 300,
            learner_color: LearnerColor::Alternate,
            encoding: ObsEncoding::default(),
            limits: Limits::NONE,
        }
    }
}

/// Which seat an env is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Waiting {
    Learner,
    External,
}

/// A finished episode (learner's point of view).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EpisodeRecord {
    pub env: usize,
    /// Episode number within the env (0-based).
    pub episode: u64,
    pub learner_color: Color,
    /// Index into [`VecEnv::opponent_names`].
    pub opponent: usize,
    /// `+1` learner won, `0` draw, `−1` lost.
    pub result: i8,
    /// [`fow_data::datagen::outcome_code`]: 1/2 White/Black captured the
    /// king, 3 fifty-move, 4 repetition, 5 no legal moves, 6 max plies.
    pub reason: u8,
    pub plies: u32,
    pub learner_moves: u32,
}

/// Work done since construction (or the last [`VecEnv::reset`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCounters {
    pub learner_moves: u64,
    pub engine_moves: u64,
    pub external_moves: u64,
    pub episodes: u64,
}

impl StepCounters {
    fn add(&mut self, o: &StepCounters) {
        self.learner_moves += o.learner_moves;
        self.engine_moves += o.engine_moves;
        self.external_moves += o.external_moves;
        self.episodes += o.episodes;
    }
}

/// Immutable context of a parallel pass.
struct Ctx<'a> {
    cfg: &'a VecEnvConfig,
    table: &'a [OpponentKind],
    mix: &'a [(usize, f64)],
    factory: AgentFactory,
}

/// One game and both seats' private state.
struct Slot {
    index: usize,
    /// `mix_seed(seed, index)`: the env's seed stream.
    stream: u64,
    /// Number of the current episode.
    episode: u64,
    game: Game,
    learner: Color,
    opponent: usize,
    /// Engine opponent (cached between episodes against the same spec;
    /// `new_game` resets it).
    engine: Option<(usize, Box<dyn Agent>)>,
    /// The learner's encoder: fed the learner's observations only.
    enc: Box<dyn SeatEncoder>,
    /// The learner's latest observation (decoding, masks).
    learner_last: Option<Observation>,
    /// External opponents: their own encoder (their observations only)
    /// and latest observation.
    opp_enc: Option<Box<dyn SeatEncoder>>,
    opp_last: Option<Observation>,
    learner_moves: u32,
    /// Results of the current learner step.
    reward: f32,
    terminated: bool,
    truncated: bool,
    finished: Vec<EpisodeRecord>,
    counters: StepCounters,
    scratch: Vec<f32>,
}

fn pick_weighted(mix: &[(usize, f64)], rng: &mut Rng) -> usize {
    if mix.len() == 1 {
        return mix[0].0;
    }
    let total: f64 = mix.iter().map(|x| x.1).sum();
    let mut r = rng.next_f64() * total;
    for &(id, w) in mix {
        if r < w {
            return id;
        }
        r -= w;
    }
    mix.iter().rev().find(|x| x.1 > 0.0).map_or(mix[0].0, |x| x.0)
}

/// Decodes `action` for the observer of `obs` (who must be to move) and
/// checks it is legal.
fn decode(action: usize, obs: &Observation) -> Result<Move, String> {
    if !obs.is_my_turn() || obs.outcome.is_some() {
        return Err("no decision pending for this seat".into());
    }
    let m = action_to_move(action, obs).ok_or_else(|| format!("action {action} is not a move"))?;
    if !obs.legal_moves().contains(&m) {
        return Err(format!("action {action} ({m}) is illegal"));
    }
    Ok(m)
}

impl Slot {
    fn new(index: usize, cfg: &VecEnvConfig) -> Slot {
        Slot {
            index,
            stream: mix_seed(cfg.seed, index as u64),
            episode: 0,
            game: Game::new(),
            learner: Color::White,
            opponent: 0,
            engine: None,
            enc: cfg.encoding.build(Color::White),
            learner_last: None,
            opp_enc: None,
            opp_last: None,
            learner_moves: 0,
            reward: 0.0,
            terminated: false,
            truncated: false,
            finished: Vec::new(),
            counters: StepCounters::default(),
            scratch: Vec::new(),
        }
    }

    fn external(&self, ctx: &Ctx) -> bool {
        ctx.table[self.opponent].is_external()
    }

    fn waiting(&self) -> Waiting {
        if self.game.side_to_move() == self.learner {
            Waiting::Learner
        } else {
            Waiting::External
        }
    }

    fn clear_results(&mut self) {
        self.reward = 0.0;
        self.terminated = false;
        self.truncated = false;
        self.finished.clear();
    }

    fn start_episode(&mut self, ctx: &Ctx) -> Result<(), String> {
        let eseed = mix_seed(self.stream, self.episode);
        let mut rng = Rng::new(mix_seed(eseed, 0));
        self.opponent = pick_weighted(ctx.mix, &mut rng);
        self.learner = ctx.cfg.learner_color.pick(self.index, self.episode, &mut rng);
        let opp = !self.learner;
        self.game = Game::new().with_max_plies(ctx.cfg.max_plies);
        self.learner_moves = 0;
        self.enc.reset(self.learner);
        let lobs = self.game.observation(self.learner);
        self.enc.observe(&lobs);
        self.learner_last = Some(lobs);
        self.opp_last = None;
        let oobs = self.game.observation(opp);
        match &ctx.table[self.opponent] {
            OpponentKind::Engine(spec) => {
                if self.engine.as_ref().map(|e| e.0) != Some(self.opponent) {
                    self.engine = Some((self.opponent, (ctx.factory)(spec)?));
                }
                let agent = &mut self.engine.as_mut().expect("just set").1;
                agent.new_game(opp, mix_seed(eseed, 1));
                agent.observe(&oobs);
            }
            OpponentKind::External(_) => {
                let e = self.opp_enc.get_or_insert_with(|| ctx.cfg.encoding.build(opp));
                e.reset(opp);
                e.observe(&oobs);
                self.opp_last = Some(oobs);
            }
        }
        Ok(())
    }

    /// Gives each seat its own observation of the current state. Final
    /// observations are skipped: no decision follows them.
    fn feed(&mut self, ctx: &Ctx) {
        if self.game.is_over() {
            return;
        }
        let opp = !self.learner;
        let lobs = self.game.observation(self.learner);
        self.enc.observe(&lobs);
        self.learner_last = Some(lobs);
        let oobs = self.game.observation(opp);
        if self.external(ctx) {
            self.opp_enc.as_mut().expect("external encoder").observe(&oobs);
            self.opp_last = Some(oobs);
        } else {
            self.engine.as_mut().expect("engine opponent").1.observe(&oobs);
        }
    }

    fn finish(&mut self, o: Outcome) {
        let result = match o.winner() {
            Some(c) if c == self.learner => 1i8,
            Some(_) => -1,
            None => 0,
        };
        let truncated = matches!(o, Outcome::Draw(DrawReason::MaxPlies));
        self.reward = result as f32;
        self.truncated = truncated;
        self.terminated = !truncated;
        self.finished.push(EpisodeRecord {
            env: self.index,
            episode: self.episode,
            learner_color: self.learner,
            opponent: self.opponent,
            result,
            reason: outcome_code(o),
            plies: self.game.ply(),
            learner_moves: self.learner_moves,
        });
        self.counters.episodes += 1;
    }

    /// Plays engine moves until the learner or an external opponent must
    /// act; finishes and restarts episodes on the way.
    fn advance(&mut self, ctx: &Ctx) -> Result<(), String> {
        let mut restarts = 0;
        loop {
            if let Some(o) = self.game.outcome() {
                self.finish(o);
                restarts += 1;
                if restarts > 1 {
                    return Err("an episode ended before the learner's first move".into());
                }
                self.episode += 1;
                self.start_episode(ctx)?;
                continue;
            }
            if self.waiting() == Waiting::Learner || self.external(ctx) {
                return Ok(());
            }
            let limits = ctx.cfg.limits;
            let agent = &mut self.engine.as_mut().expect("engine opponent").1;
            let m = agent.choose_move(&limits);
            self.game
                .push(m)
                .map_err(|e| format!("env {}: engine {} played {e}", self.index, agent.name()))?;
            self.counters.engine_moves += 1;
            self.feed(ctx);
        }
    }

    fn learner_move(&mut self, ctx: &Ctx, m: Move) -> Result<(), String> {
        self.clear_results();
        self.enc.decided();
        self.game.push(m).map_err(|e| format!("env {}: learner played {e}", self.index))?;
        self.learner_moves += 1;
        self.counters.learner_moves += 1;
        self.feed(ctx);
        self.advance(ctx)
    }

    fn external_move(&mut self, ctx: &Ctx, m: Move) -> Result<(), String> {
        self.opp_enc.as_mut().expect("external encoder").decided();
        self.game
            .push(m)
            .map_err(|e| format!("env {}: external opponent played {e}", self.index))?;
        self.counters.external_moves += 1;
        self.feed(ctx);
        self.advance(ctx)
    }

    fn learner_obs(&self) -> &Observation {
        self.learner_last.as_ref().expect("episode started")
    }

    fn opp_obs(&self) -> Option<&Observation> {
        self.opp_last.as_ref()
    }

    fn write_inputs(
        enc: &dyn SeatEncoder,
        obs: &Observation,
        scratch: &mut Vec<f32>,
        tensor: &mut [u8],
        mask: &mut [bool],
    ) {
        if !tensor.is_empty() {
            enc.write_tensor(scratch, tensor);
        }
        legal_action_mask(obs, mask);
    }
}

/// `N` learner-vs-opponent games (see the crate docs).
pub struct VecEnv {
    cfg: VecEnvConfig,
    factory: AgentFactory,
    /// Every opponent ever registered (ids stay valid; append-only).
    table: Vec<OpponentKind>,
    /// The current mix: (table id, weight), weights > 0.
    mix: Vec<(usize, f64)>,
    slots: Vec<Slot>,
    pool: rayon::ThreadPool,
    /// Counters of slots dropped by [`VecEnv::reset`].
    past: StepCounters,
}

impl VecEnv {
    /// `opponents`: (name, weight) — engine specs or `"external[:label]"`.
    pub fn new(cfg: VecEnvConfig, opponents: &[(String, f64)]) -> Result<VecEnv, String> {
        VecEnv::with_factory(cfg, opponents, default_agent_factory)
    }

    /// [`VecEnv::new`] with an explicit engine factory.
    pub fn with_factory(
        cfg: VecEnvConfig,
        opponents: &[(String, f64)],
        factory: AgentFactory,
    ) -> Result<VecEnv, String> {
        if cfg.num_envs == 0 {
            return Err("num_envs must be at least 1".into());
        }
        if cfg.max_plies < 2 {
            return Err(format!("max_plies must be at least 2, got {}", cfg.max_plies));
        }
        cfg.encoding.validate()?;
        let threads = if cfg.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            cfg.threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("fow-rl-{i}"))
            .build()
            .map_err(|e| format!("rayon pool: {e}"))?;
        let mut env = VecEnv {
            cfg,
            factory,
            table: Vec::new(),
            mix: Vec::new(),
            slots: Vec::new(),
            pool,
            past: StepCounters::default(),
        };
        env.set_opponents(opponents)?;
        env.reset(None)?;
        Ok(env)
    }

    /// Restarts every env at episode 0 (with `seed`, else the configured
    /// one); afterwards env `i` behaves exactly like env `i` of a freshly
    /// built `VecEnv` with that seed and the current opponent mix.
    pub fn reset(&mut self, seed: Option<u64>) -> Result<(), String> {
        if let Some(s) = seed {
            self.cfg.seed = s;
        }
        for s in &self.slots {
            self.past.add(&s.counters);
        }
        let cfg = &self.cfg;
        let mut slots: Vec<Slot> = (0..cfg.num_envs).map(|i| Slot::new(i, cfg)).collect();
        let ctx = Ctx {
            cfg,
            table: &self.table,
            mix: &self.mix,
            factory: self.factory,
        };
        let errors: Vec<String> = self.pool.install(|| {
            slots
                .par_iter_mut()
                .filter_map(|s| s.start_episode(&ctx).and_then(|_| s.advance(&ctx)).err())
                .collect()
        });
        self.slots = slots;
        match errors.into_iter().next() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Replaces the opponent mix for episodes that start from now on
    /// (running episodes keep their opponent). Returns the opponent ids
    /// ([`VecEnv::opponent_names`] indices) of the entries. Weights must be
    /// finite and `>= 0` with a positive sum; zero-weight entries are
    /// registered but never drawn. Engine specs are validated.
    pub fn set_opponents(&mut self, opponents: &[(String, f64)]) -> Result<Vec<usize>, String> {
        if opponents.is_empty() {
            return Err("at least one opponent is required".into());
        }
        let mut ids = Vec::with_capacity(opponents.len());
        let mut mix = Vec::new();
        for (name, w) in opponents {
            if !(w.is_finite() && *w >= 0.0) {
                return Err(format!("opponent {name:?}: weight must be finite and >= 0, got {w}"));
            }
            let kind = OpponentKind::parse(name);
            if let OpponentKind::Engine(spec) = &kind {
                (self.factory)(spec).map_err(|e| format!("opponent {spec:?}: {e}"))?;
            }
            let id = match self.table.iter().position(|k| *k == kind) {
                Some(i) => i,
                None => {
                    self.table.push(kind);
                    self.table.len() - 1
                }
            };
            ids.push(id);
            if *w > 0.0 {
                match mix.iter_mut().find(|x: &&mut (usize, f64)| x.0 == id) {
                    Some(x) => x.1 += *w,
                    None => mix.push((id, *w)),
                }
            }
        }
        if mix.is_empty() {
            return Err("opponent weights sum to zero".into());
        }
        self.mix = mix;
        Ok(ids)
    }

    pub fn config(&self) -> &VecEnvConfig {
        &self.cfg
    }

    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    /// What a decision's input is.
    pub fn input_kind(&self) -> InputKind {
        self.slots[0].enc.kind()
    }

    /// Bytes of a decision's tensor input (0 for raw streams).
    pub fn tensor_bytes(&self) -> usize {
        match self.input_kind() {
            InputKind::Tensor { bytes } => bytes,
            InputKind::Raw => 0,
        }
    }

    /// Feature planes per seat (0 unless the encoding is feature planes).
    pub fn num_planes(&self) -> usize {
        self.cfg.encoding.features().map_or(0, |f| f.num_planes())
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Names of every opponent registered so far (index = opponent id).
    pub fn opponent_names(&self) -> Vec<String> {
        self.table.iter().map(OpponentKind::name).collect()
    }

    pub fn opponent_kinds(&self) -> &[OpponentKind] {
        &self.table
    }

    /// The current mix as (opponent id, weight).
    pub fn mix(&self) -> &[(usize, f64)] {
        &self.mix
    }

    /// Envs waiting for an external opponent's move (ascending).
    pub fn pending_external(&self) -> Vec<usize> {
        self.slots
            .iter()
            .filter(|s| s.waiting() == Waiting::External)
            .map(|s| s.index)
            .collect()
    }

    /// Whether every env waits for the learner.
    pub fn ready(&self) -> bool {
        self.slots.iter().all(|s| s.waiting() == Waiting::Learner)
    }

    /// Who env `i` waits for.
    pub fn waiting(&self, i: usize) -> Waiting {
        self.slots[i].waiting()
    }

    /// Runs `f` on every slot (with its action, if any) in the pool and
    /// returns the first error (in env order).
    fn par_pass(
        &mut self,
        actions: Vec<Option<Move>>,
        f: fn(&mut Slot, &Ctx, Move) -> Result<(), String>,
    ) -> Result<(), String> {
        let ctx = Ctx {
            cfg: &self.cfg,
            table: &self.table,
            mix: &self.mix,
            factory: self.factory,
        };
        let slots = &mut self.slots;
        let mut errors: Vec<(usize, String)> = self.pool.install(|| {
            slots
                .par_iter_mut()
                .zip(actions.into_par_iter())
                .filter_map(|(s, a)| a.and_then(|m| f(s, &ctx, m).err().map(|e| (s.index, e))))
                .collect()
        });
        errors.sort_by_key(|e| e.0);
        match errors.into_iter().next() {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }

    /// One learner action per env (all envs must wait for the learner).
    /// Validates every action first: on an error nothing has moved. Engine
    /// opponents reply inside the call; afterwards some envs may wait for
    /// an external opponent.
    pub fn step(&mut self, actions: &[usize]) -> Result<(), String> {
        if actions.len() != self.slots.len() {
            return Err(format!("expected {} actions, got {}", self.slots.len(), actions.len()));
        }
        let mut moves = Vec::with_capacity(actions.len());
        for (s, &a) in self.slots.iter().zip(actions) {
            if s.waiting() != Waiting::Learner {
                return Err(format!("env {} waits for its external opponent, not the learner", s.index));
            }
            moves.push(Some(decode(a, s.learner_obs()).map_err(|e| format!("env {}: {e}", s.index))?));
        }
        self.par_pass(moves, Slot::learner_move)
    }

    /// Moves of external opponents: `actions[j]` for env `envs[j]`, which
    /// must wait for its external opponent. Validates first (nothing moves
    /// on an error).
    pub fn step_external(&mut self, envs: &[usize], actions: &[usize]) -> Result<(), String> {
        if envs.len() != actions.len() {
            return Err(format!("{} envs but {} actions", envs.len(), actions.len()));
        }
        let mut moves: Vec<Option<Move>> = vec![None; self.slots.len()];
        for (&i, &a) in envs.iter().zip(actions) {
            let s = self.slots.get(i).ok_or_else(|| format!("no env {i}"))?;
            if s.waiting() != Waiting::External {
                return Err(format!("env {i} does not wait for an external opponent"));
            }
            if moves[i].is_some() {
                return Err(format!("env {i} given twice"));
            }
            let obs = s.opp_obs().ok_or("no external observation")?;
            moves[i] = Some(decode(a, obs).map_err(|e| format!("env {i}: {e}"))?);
        }
        self.par_pass(moves, Slot::external_move)
    }

    /// The learner's tensor inputs (`N × tensor_bytes()`, e.g. planes
    /// `(N, C, 64)` as `round(255·v)`; empty for raw streams) and legal
    /// masks `(N, 4672)` of the current decisions (all envs must wait for
    /// the learner).
    pub fn write_learner_inputs(&mut self, tensors: &mut [u8], masks: &mut [bool]) -> Result<(), String> {
        let n = self.slots.len();
        let c = self.tensor_bytes();
        if tensors.len() != n * c || masks.len() != n * NUM_ACTIONS {
            return Err("write_learner_inputs: wrong buffer sizes".into());
        }
        if !self.ready() {
            return Err("some envs wait for an external opponent".into());
        }
        let slots = &mut self.slots;
        let mut chunks: Vec<&mut [u8]> = if c == 0 {
            (0..n).map(|_| &mut [][..]).collect()
        } else {
            tensors.chunks_mut(c).collect()
        };
        self.pool.install(|| {
            slots
                .par_iter_mut()
                .zip(chunks.par_iter_mut())
                .zip(masks.par_chunks_mut(NUM_ACTIONS))
                .for_each(|((s, p), m)| {
                    let obs = s.learner_last.as_ref().expect("episode started");
                    Slot::write_inputs(s.enc.as_ref(), obs, &mut s.scratch, p, m)
                });
        });
        Ok(())
    }

    /// Raw streams: the learner's new observations since its previous
    /// decision, one row per env (all envs must wait for the learner).
    pub fn learner_raw(&self) -> Result<RawBatch, String> {
        if !self.ready() {
            return Err("some envs wait for an external opponent".into());
        }
        let mut b = RawBatch::new();
        for s in &self.slots {
            b.push_row(s.enc.new_observations());
        }
        Ok(b)
    }

    /// Raw streams of the external opponents of `envs` (their own
    /// observations since their previous decision).
    pub fn external_raw(&self, envs: &[usize]) -> Result<RawBatch, String> {
        let mut b = RawBatch::new();
        for &i in envs {
            let s = self.slots.get(i).ok_or_else(|| format!("no env {i}"))?;
            if s.waiting() != Waiting::External {
                return Err(format!("env {i} does not wait for an external opponent"));
            }
            b.push_row(s.opp_enc.as_ref().expect("external encoder").new_observations());
        }
        Ok(b)
    }

    /// Tensor inputs and masks of the external opponents of `envs` (each
    /// must wait for its external opponent): computed by their own
    /// encoders from their own observations.
    pub fn write_external_inputs(&mut self, envs: &[usize], tensors: &mut [u8], masks: &mut [bool]) -> Result<(), String> {
        let c = self.tensor_bytes();
        if tensors.len() != envs.len() * c || masks.len() != envs.len() * NUM_ACTIONS {
            return Err("write_external_inputs: wrong buffer sizes".into());
        }
        let mut want: Vec<Option<usize>> = vec![None; self.slots.len()];
        for (j, &i) in envs.iter().enumerate() {
            let s = self.slots.get(i).ok_or_else(|| format!("no env {i}"))?;
            if s.waiting() != Waiting::External {
                return Err(format!("env {i} does not wait for an external opponent"));
            }
            if want[i].is_some() {
                return Err(format!("env {i} given twice"));
            }
            want[i] = Some(j);
        }
        let mut tchunks: Vec<Option<&mut [u8]>> = if c == 0 {
            (0..envs.len()).map(|_| Some(&mut [][..])).collect()
        } else {
            tensors.chunks_mut(c).map(Some).collect()
        };
        let mut mchunks: Vec<Option<&mut [bool]>> = masks.chunks_mut(NUM_ACTIONS).map(Some).collect();
        let mut out: Vec<Option<(&mut [u8], &mut [bool])>> = (0..self.slots.len()).map(|_| None).collect();
        for (i, w) in want.iter().enumerate() {
            if let Some(j) = *w {
                out[i] = Some((tchunks[j].take().expect("unique"), mchunks[j].take().expect("unique")));
            }
        }
        let slots = &mut self.slots;
        self.pool.install(|| {
            slots.par_iter_mut().zip(out.into_par_iter()).for_each(|(s, o)| {
                if let Some((p, m)) = o {
                    let enc = s.opp_enc.as_deref().expect("external encoder");
                    let obs = s.opp_last.as_ref().expect("external observation");
                    Slot::write_inputs(enc, obs, &mut s.scratch, p, m);
                }
            });
        });
        Ok(())
    }

    /// Results of the last learner step (see [`VecEnv::step`]), one entry
    /// per env: learner reward, terminated, truncated; plus the episodes
    /// finished during it (env order).
    pub fn results(&self) -> (Vec<f32>, Vec<bool>, Vec<bool>, Vec<EpisodeRecord>) {
        let r = self.slots.iter().map(|s| s.reward).collect();
        let te = self.slots.iter().map(|s| s.terminated).collect();
        let tr = self.slots.iter().map(|s| s.truncated).collect();
        let ep = self.slots.iter().flat_map(|s| s.finished.iter().cloned()).collect();
        (r, te, tr, ep)
    }

    /// **Labels, not inputs.** The TRUE board at each env's current learner
    /// decision, in the learner's orientation: `labels[i*64 + sq']` = 0
    /// empty or own piece, 1–6 enemy P, N, B, R, Q, K; `hidden[i]` bit `sq'`
    /// set iff that square is not visible to the learner (the squares the
    /// belief loss is computed on). Same format as the imitation data
    /// (`hidden_label`, `hidden_mask`). For an auxiliary belief loss only —
    /// never feed it to a network or a policy.
    pub fn write_belief_targets(&self, labels: &mut [u8], hidden: &mut [u64]) -> Result<(), String> {
        let n = self.slots.len();
        if labels.len() != n * 64 || hidden.len() != n {
            return Err("write_belief_targets: wrong buffer sizes".into());
        }
        for (s, (lab, h)) in self.slots.iter().zip(labels.chunks_mut(64).zip(hidden.iter_mut())) {
            let me = s.learner;
            let pos = s.game.position();
            lab.fill(0);
            for sq in 0..64u8 {
                if let Some(p) = pos.piece_at(sq) {
                    if p.color != me {
                        lab[orient(sq, me) as usize] = 1 + p.kind.index() as u8;
                    }
                }
            }
            *h = squares_of(!s.learner_obs().visible).fold(0u64, |a, sq| a | (1u64 << orient(sq, me)));
        }
        Ok(())
    }

    /// **REFEREE ONLY** — env `i`'s true game. For tests and evaluation
    /// harnesses; never derive a learner input from it.
    pub fn referee(&self, i: usize) -> &Game {
        &self.slots[i].game
    }

    /// Per env: learner colour of the current episode.
    pub fn learner_colors(&self) -> Vec<Color> {
        self.slots.iter().map(|s| s.learner).collect()
    }

    /// Per env: opponent id of the current episode.
    pub fn opponents(&self) -> Vec<usize> {
        self.slots.iter().map(|s| s.opponent).collect()
    }

    /// Per env: number of the current episode.
    pub fn episodes(&self) -> Vec<u64> {
        self.slots.iter().map(|s| s.episode).collect()
    }

    /// Per env: plies played in the current episode.
    pub fn plies(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.game.ply()).collect()
    }

    /// The learner's current observation in env `i` (its own view).
    pub fn learner_observation(&self, i: usize) -> &Observation {
        self.slots[i].learner_obs()
    }

    /// The external opponent's current observation in env `i`, if the
    /// episode's opponent is external.
    pub fn external_observation(&self, i: usize) -> Option<&Observation> {
        let s = &self.slots[i];
        if self.table[s.opponent].is_external() {
            s.opp_obs()
        } else {
            None
        }
    }

    /// Work done since construction.
    pub fn counters(&self) -> StepCounters {
        let mut c = self.past;
        for s in &self.slots {
            c.add(&s.counters);
        }
        c
    }
}

impl std::fmt::Debug for VecEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VecEnv")
            .field("num_envs", &self.slots.len())
            .field("threads", &self.threads())
            .field("encoding", &self.cfg.encoding.describe())
            .field("opponents", &self.opponent_names())
            .field("mix", &self.mix)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_data::FeatureConfig;

    fn opps(v: &[(&str, f64)]) -> Vec<(String, f64)> {
        v.iter().map(|(s, w)| (s.to_string(), *w)).collect()
    }

    fn cfg(n: usize) -> VecEnvConfig {
        VecEnvConfig {
            num_envs: n,
            seed: 5,
            threads: 2,
            max_plies: 80,
            encoding: ObsEncoding::Planes(FeatureConfig::v1()),
            ..VecEnvConfig::default()
        }
    }

    fn first_legal(env: &mut VecEnv) -> Vec<usize> {
        let n = env.num_envs();
        let mut p = vec![0u8; n * env.tensor_bytes()];
        let mut m = vec![false; n * NUM_ACTIONS];
        env.write_learner_inputs(&mut p, &mut m).unwrap();
        m.chunks(NUM_ACTIONS).map(|c| c.iter().position(|&x| x).unwrap()).collect()
    }

    #[test]
    fn parse_and_validate() {
        assert_eq!(OpponentKind::parse("external"), OpponentKind::External(String::new()));
        assert_eq!(OpponentKind::parse("external:snap3").name(), "external:snap3");
        assert_eq!(OpponentKind::parse(" guardian ").name(), "guardian");
        assert_eq!(LearnerColor::parse("Black").unwrap(), LearnerColor::Black);
        assert!(LearnerColor::parse("green").is_err());
        assert!(VecEnv::new(cfg(2), &opps(&[("nosuch", 1.0)])).is_err());
        assert!(VecEnv::new(cfg(2), &opps(&[("random", 0.0)])).is_err());
        assert!(VecEnv::new(cfg(2), &opps(&[("random", -1.0)])).is_err());
        assert!(VecEnv::new(cfg(0), &opps(&[("random", 1.0)])).is_err());
        assert!(VecEnv::new(VecEnvConfig { max_plies: 1, ..cfg(1) }, &opps(&[("random", 1.0)])).is_err());
        let mut e = VecEnv::new(cfg(3), &opps(&[("random", 1.0), ("greedy", 0.0)])).unwrap();
        assert_eq!(e.opponent_names(), vec!["random", "greedy"]);
        assert_eq!(e.set_opponents(&opps(&[("external:a", 1.0), ("random", 2.0)])).unwrap(), vec![2, 0]);
        assert_eq!(e.mix(), &[(2, 1.0), (0, 2.0)]);
        assert!(e.step(&[0, 0]).is_err());
        assert!(e.step(&[9999, 9999, 9999]).is_err());
    }

    #[test]
    fn engine_episodes_run_and_reset() {
        let mut e = VecEnv::new(cfg(4), &opps(&[("random", 1.0), ("greedy", 1.0)])).unwrap();
        assert!(e.ready());
        // Alternating colours: env i starts as White iff i is even.
        assert_eq!(e.learner_colors(), vec![Color::White, Color::Black, Color::White, Color::Black]);
        let mut episodes = 0;
        for _ in 0..200 {
            let a = first_legal(&mut e);
            e.step(&a).unwrap();
            assert!(e.ready());
            let (r, te, tr, ep) = e.results();
            for i in 0..4 {
                assert_eq!(te[i] || tr[i], ep.iter().any(|x| x.env == i));
                if !(te[i] || tr[i]) {
                    assert_eq!(r[i], 0.0);
                }
            }
            for x in &ep {
                assert_eq!(r[x.env], x.result as f32);
                assert_eq!(tr[x.env], x.reason == 6);
                assert!(x.learner_moves >= 1);
                // The next episode alternates the colour.
                assert_ne!(e.learner_colors()[x.env], x.learner_color);
                assert_eq!(e.episodes()[x.env], x.episode + 1);
            }
            episodes += ep.len();
            for i in 0..4 {
                let o = e.learner_observation(i);
                assert!(o.is_my_turn() && o.outcome.is_none());
                assert_eq!(e.referee(i).side_to_move(), e.learner_colors()[i]);
            }
        }
        assert!(episodes > 4, "{episodes}");
        let c = e.counters();
        assert_eq!(c.learner_moves, 800);
        assert_eq!(c.episodes as usize, episodes);
        assert_eq!(c.external_moves, 0);
    }

    #[test]
    fn external_opponents_wait_for_the_caller() {
        let mut e = VecEnv::new(cfg(2), &opps(&[("external:self", 1.0)])).unwrap();
        // Env 1: learner Black, the external opponent (White) moves first.
        assert_eq!(e.pending_external(), vec![1]);
        assert!(!e.ready());
        let mut p = vec![0u8; e.tensor_bytes()];
        let mut m = vec![false; NUM_ACTIONS];
        e.write_external_inputs(&[1], &mut p, &mut m).unwrap();
        assert_eq!(m.iter().filter(|&&x| x).count(), 20);
        assert_eq!(e.external_observation(1).unwrap().observer, Color::White);
        assert!(e.step(&[0, 0]).is_err());
        assert!(e.step_external(&[0], &[0]).is_err());
        let a = m.iter().position(|&x| x).unwrap();
        e.step_external(&[1], &[a]).unwrap();
        assert!(e.ready());
        let acts = first_legal(&mut e);
        e.step(&acts).unwrap();
        assert_eq!(e.pending_external(), vec![0, 1]);
        assert_eq!(e.counters().external_moves, 1);
    }

    #[test]
    fn belief_targets_match_the_referee() {
        let mut e = VecEnv::new(cfg(3), &opps(&[("random", 1.0)])).unwrap();
        for _ in 0..6 {
            let a = first_legal(&mut e);
            e.step(&a).unwrap();
        }
        let mut lab = vec![0u8; 3 * 64];
        let mut hid = vec![0u64; 3];
        e.write_belief_targets(&mut lab, &mut hid).unwrap();
        for i in 0..3 {
            let me = e.learner_colors()[i];
            let pos = e.referee(i).position();
            let obs = e.learner_observation(i);
            for sq in 0..64u8 {
                let o = orient(sq, me) as usize;
                let want = match pos.piece_at(sq) {
                    Some(p) if p.color != me => 1 + p.kind.index() as u8,
                    _ => 0,
                };
                assert_eq!(lab[i * 64 + o], want);
                assert_eq!(hid[i] >> o & 1 == 1, obs.visible >> sq & 1 == 0);
            }
        }
    }

    #[test]
    fn raw_streams_hold_every_observation_since_the_last_decision() {
        let c = VecEnvConfig {
            encoding: ObsEncoding::Raw,
            ..cfg(4)
        };
        let mut e = VecEnv::new(c, &opps(&[("greedy", 1.0), ("external:x", 1.0)])).unwrap();
        assert_eq!(e.input_kind(), InputKind::Raw);
        assert_eq!(e.tensor_bytes(), 0);
        // Reference: every observation of each seat, rebuilt from the referee.
        for _ in 0..60 {
            loop {
                let ids = e.pending_external();
                if ids.is_empty() {
                    break;
                }
                let raw = e.external_raw(&ids).unwrap();
                assert_eq!(raw.rows(), ids.len());
                for (r, &i) in ids.iter().enumerate() {
                    let last = raw.observation(raw.offsets[r + 1] as usize - 1);
                    assert_eq!(&last, e.external_observation(i).unwrap());
                }
                let mut m = vec![false; ids.len() * NUM_ACTIONS];
                e.write_external_inputs(&ids, &mut [], &mut m).unwrap();
                let a: Vec<usize> = m.chunks(NUM_ACTIONS).map(|c| c.iter().position(|&x| x).unwrap()).collect();
                e.step_external(&ids, &a).unwrap();
            }
            let raw = e.learner_raw().unwrap();
            assert_eq!(raw.rows(), 4);
            for i in 0..4 {
                let (s, t) = (raw.offsets[i] as usize, raw.offsets[i + 1] as usize);
                let obs: Vec<Observation> = (s..t).map(|k| raw.observation(k)).collect();
                let me = e.learner_colors()[i];
                let g = e.referee(i);
                // The last one is the current decision; all are the learner's.
                assert_eq!(obs.last().unwrap(), &g.observation(me));
                assert!(obs.iter().all(|o| o.observer == me && o.outcome.is_none()));
                let start = g.ply() == 0 || (g.ply() == 1 && me == Color::Black);
                if start {
                    assert_eq!(obs[0].ply, 0);
                    assert_eq!(obs.len() as u32, g.ply() + 1);
                } else {
                    // After the learner's own move, then the opponent's reply.
                    assert_eq!(obs.len(), 2);
                    assert!(obs[0].last_own_move.is_some() && obs[1].last_own_move.is_none());
                    assert_eq!(obs[0].ply + 1, obs[1].ply);
                }
            }
            let a = first_legal(&mut e);
            e.step(&a).unwrap();
        }
    }
}
