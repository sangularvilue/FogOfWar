//! # fow-engine — Fog of War agents
//!
//! The agent framework of DESIGN.md §5–§7:
//!
//! * [`Agent`]: the only interface through which arenas, data generators and
//!   the Python bindings drive a player. An agent receives nothing but the
//!   referee's [`Observation`]s.
//! * [`memory::ObsMemory`]: reusable observation-history tracker (last-seen
//!   enemy pieces, captures, material upper bounds, revealed squares).
//! * [`policy`]: softmax / sampling helpers with deterministic tie-breaking.
//! * [`engines`]: E0 `random`, E1 `greedy`, E2 `scout`, E3 `guardian`, plus
//!   the cheating reference `oracle-greedy` (an [`Oracle`], never an
//!   [`Agent`]).
//! * [`registry`]: `make_agent("greedy:temp=0.3")`, [`agent_specs_help`].
//! * [`anticheat`]: the information-isolation harness (§5).
//!
//! ## Adding an engine
//!
//! 1. Write a config struct with [`engine_config!`] (gives `Default`,
//!    spec parsing and the `name()` label for free).
//! 2. Implement [`Agent`] for your agent type and
//!    [`registry::FromConfig`] (`fn from_config(cfg) -> Self`).
//! 3. Add one line to [`registry::ENGINES`]:
//!    `agent_entry!("mine", "E9", "what it does", MyConfig, MyAgent)`.
//!
//! The anti-cheat test in `tests/anticheat.rs` iterates over every registered
//! agent, so the new engine is checked automatically. Full-information
//! reference players implement [`Oracle`] instead and are registered with
//! `oracle_entry!`; the arena drives both kinds through [`Player`].
//!
//! ## Determinism contract
//!
//! An agent's `policy` must be a pure function of (config, seed passed to
//! `new_game`, observation stream, node/depth limits): no wall-clock
//! dependence unless `time_ms` is set, no `HashMap` iteration order, no
//! global state. `choose_move` samples the policy with the agent's own RNG
//! (seeded in `new_game`), so the chosen moves are deterministic too.

pub mod anticheat;
pub mod engines;
pub mod eval;
pub mod known;
pub mod memory;
pub mod policy;
pub mod registry;
pub mod spec;

use fow_core::rng::{Rng, SplitMix64};
use fow_core::{Color, Game, Move, Observation};

pub use engines::{
    GreedyAgent, GreedyConfig, GuardianAgent, GuardianConfig, OracleGreedy, OracleGreedyConfig,
    RandomAgent, RandomConfig, ScoutAgent, ScoutConfig,
};
pub use memory::ObsMemory;
pub use registry::{
    agent_names, agent_names_in, agent_specs_help, agent_specs_help_in, find_in, make_agent,
    make_agent_in, make_oracle, make_oracle_in, make_player, make_player_in, EngineEntry, ENGINES,
};
pub use spec::{EngineConfig, Spec};

/// Search / thinking limits handed to every decision. Heuristic engines
/// ignore them. Evaluation matches should use `nodes`/`depth` only: results
/// that depend on `time_ms` are not reproducible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Limits {
    pub nodes: Option<u64>,
    pub depth: Option<u32>,
    pub time_ms: Option<u64>,
}

impl Limits {
    /// No limits (each engine uses its own defaults).
    pub const NONE: Limits = Limits {
        nodes: None,
        depth: None,
        time_ms: None,
    };

    /// Whether results are reproducible under these limits (no wall clock).
    pub fn is_deterministic(&self) -> bool {
        self.time_ms.is_none()
    }
}

/// Optional diagnostics about the last decision (for logging / training).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AgentInfo {
    /// Expected score in `[0, 1]` for the agent, if the engine estimates one.
    pub value: Option<f32>,
    /// Size of the belief state (information set), if tracked.
    pub belief_size: Option<usize>,
    /// Free-form notes.
    pub notes: String,
}

/// A Fog of War player that sees only observations (DESIGN.md §5).
pub trait Agent: Send {
    /// Engine name including its full configuration, e.g.
    /// `"greedy(temp=0.3,...)"`. [`make_agent`] accepts it back.
    fn name(&self) -> String;

    /// Starts a new game as `color`; (re)seeds the agent's RNG and clears
    /// all per-game state.
    fn new_game(&mut self, color: Color, seed: u64);

    /// Receives every observation, in order: the start observation and one
    /// after every ply (own and opponent's).
    fn observe(&mut self, obs: &Observation);

    /// Probability distribution over the legal moves of the current
    /// observation (sums to 1, canonical move order). Empty if it is not the
    /// agent's turn. Pure: calling it twice gives the same result.
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)>;

    /// The agent's own RNG, seeded in [`Agent::new_game`]; used by the
    /// default [`Agent::choose_move`].
    fn rng(&mut self) -> &mut Rng;

    /// Default: sample [`Agent::policy`] with the agent's seeded RNG.
    /// Panics if there is no legal move (the referee never asks then).
    fn choose_move(&mut self, limits: &Limits) -> Move {
        let p = self.policy(limits);
        policy::sample(&p, self.rng()).expect("choose_move: no legal moves")
    }

    /// Diagnostics about the last `policy` call.
    fn last_info(&self) -> Option<AgentInfo> {
        None
    }
}

/// A full-information reference player. **It cheats**: it is handed the
/// referee's [`Game`]. It never implements [`Agent`], and every report
/// labels it as cheating (DESIGN.md §5).
pub trait Oracle: Send {
    fn name(&self) -> String;
    fn new_game(&mut self, color: Color, seed: u64);
    /// Chooses a move for the side to move of `game`.
    fn choose_move(&mut self, game: &Game, limits: &Limits) -> Move;
    fn last_info(&self) -> Option<AgentInfo> {
        None
    }
}

/// Anything the arena can seat at the board: an honest [`Agent`] or a
/// cheating [`Oracle`]. Only `Player::Oracle` ever looks at the referee.
pub enum Player {
    Agent(Box<dyn Agent>),
    Oracle(Box<dyn Oracle>),
}

impl Player {
    pub fn name(&self) -> String {
        match self {
            Player::Agent(a) => a.name(),
            Player::Oracle(o) => format!("{} [CHEATS]", o.name()),
        }
    }

    /// Whether this player sees the true position.
    pub fn is_cheating(&self) -> bool {
        matches!(self, Player::Oracle(_))
    }

    pub fn new_game(&mut self, color: Color, seed: u64) {
        match self {
            Player::Agent(a) => a.new_game(color, seed),
            Player::Oracle(o) => o.new_game(color, seed),
        }
    }

    /// Forwards an observation (agents only; oracles read the referee).
    pub fn observe(&mut self, obs: &Observation) {
        if let Player::Agent(a) = self {
            a.observe(obs);
        }
    }

    /// Chooses a move. An agent decides from the observations it has been
    /// fed; `game` is passed on only to oracles.
    pub fn choose_move(&mut self, game: &Game, limits: &Limits) -> Move {
        match self {
            Player::Agent(a) => a.choose_move(limits),
            Player::Oracle(o) => o.choose_move(game, limits),
        }
    }

    pub fn last_info(&self) -> Option<AgentInfo> {
        match self {
            Player::Agent(a) => a.last_info(),
            Player::Oracle(o) => o.last_info(),
        }
    }
}

/// Derives an independent 64-bit seed from `base` and a stream index.
pub fn mix_seed(base: u64, stream: u64) -> u64 {
    let a = SplitMix64::new(base).next_u64();
    SplitMix64::new(a ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03)).next_u64()
}
