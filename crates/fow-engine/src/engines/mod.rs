//! The engine family (DESIGN.md §6).
//!
//! | id | spec | type |
//! |---|---|---|
//! | E0 | `random` | [`RandomAgent`] |
//! | E1 | `greedy` | [`GreedyAgent`] |
//! | E2 | `scout` | [`ScoutAgent`] |
//! | E3 | `guardian` | [`GuardianAgent`] |
//! | oracle | `oracle-greedy` | [`OracleGreedy`] — CHEATS, reference only |
//!
//! E1–E3 share [`HeuristicAgent`]: the greedy score of [`crate::eval`] plus an
//! engine-specific term ([`Heuristic::extra`]).

mod greedy;
mod guardian;
mod oracle;
mod random;
mod scout;

pub use greedy::GreedyConfig;
pub use guardian::{king_exposure, GuardianConfig};
pub use oracle::{OracleGreedy, OracleGreedyConfig};
pub use random::{RandomAgent, RandomConfig};
pub use scout::{info_gain, ScoutConfig};

use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation};

use crate::eval::{decide, Ctx, MoveEval};
use crate::memory::ObsMemory;
use crate::policy::sorted_moves;
use crate::registry::FromConfig;
use crate::spec::EngineConfig;
use crate::{Agent, AgentInfo, Limits};

/// A heuristic engine configuration: greedy weights plus an extra term.
pub trait Heuristic: EngineConfig + Send + 'static {
    /// The greedy weights (temperature, risk, ...).
    fn base(&self) -> &GreedyConfig;
    /// Extra score of a move on top of the greedy score; `None` forbids it.
    fn extra(&self, ctx: &Ctx, ev: &MoveEval) -> Option<f32>;
}

/// One-ply heuristic agent built only from observations + [`ObsMemory`].
#[derive(Clone, Debug)]
pub struct HeuristicAgent<C: Heuristic> {
    cfg: C,
    color: Color,
    rng: Rng,
    mem: ObsMemory,
    info: Option<AgentInfo>,
}

/// E1.
pub type GreedyAgent = HeuristicAgent<GreedyConfig>;
/// E2.
pub type ScoutAgent = HeuristicAgent<ScoutConfig>;
/// E3.
pub type GuardianAgent = HeuristicAgent<GuardianConfig>;

impl<C: Heuristic> HeuristicAgent<C> {
    pub fn new(cfg: C) -> Self {
        HeuristicAgent {
            cfg,
            color: Color::White,
            rng: Rng::new(0),
            mem: ObsMemory::new(Color::White),
            info: None,
        }
    }

    pub fn config(&self) -> &C {
        &self.cfg
    }

    pub fn memory(&self) -> &ObsMemory {
        &self.mem
    }
}

impl<C: Heuristic> FromConfig for HeuristicAgent<C> {
    type Config = C;
    fn from_config(cfg: C) -> Self {
        HeuristicAgent::new(cfg)
    }
}

impl<C: Heuristic> Agent for HeuristicAgent<C> {
    fn name(&self) -> String {
        self.cfg.label()
    }

    fn new_game(&mut self, color: Color, seed: u64) {
        self.color = color;
        self.rng = Rng::new(seed);
        self.mem.reset(color);
        self.info = None;
    }

    fn observe(&mut self, obs: &Observation) {
        self.mem.update(obs);
    }

    fn policy(&mut self, _limits: &Limits) -> Vec<(Move, f32)> {
        let Some(obs) = self.mem.current() else {
            return Vec::new();
        };
        if !obs.is_my_turn() || obs.outcome.is_some() {
            return Vec::new();
        }
        let moves = sorted_moves(obs);
        let ctx = Ctx::from_memory(&self.mem).expect("has an observation");
        let cfg = &self.cfg;
        let d = decide(&ctx, &moves, cfg.base(), &|c, e| cfg.extra(c, e));
        self.info = Some(d.info);
        d.policy
    }

    fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }

    fn last_info(&self) -> Option<AgentInfo> {
        self.info.clone()
    }
}
