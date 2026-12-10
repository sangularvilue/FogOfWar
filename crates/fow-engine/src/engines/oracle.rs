//! `oracle-greedy` — the E1 heuristic on the **true** position.
//!
//! **CHEATS.** It is an [`Oracle`], not an [`crate::Agent`]: the arena hands
//! it the referee's game. It exists only as an upper-bound reference ("how
//! much is perfect information worth to a one-ply greedy player") and to
//! exercise the oracle path of the arena until the alpha-beta oracle lands.

use fow_core::rng::Rng;
use fow_core::{Color, Game, Move};

use crate::engine_config;
use crate::engines::GreedyConfig;
use crate::eval::{decide, Ctx};
use crate::policy::sample;
use crate::registry::FromConfig;
use crate::spec::EngineConfig;
use crate::{AgentInfo, Limits, Oracle};

engine_config! {
    /// Same weights as [`GreedyConfig`].
    pub struct OracleGreedyConfig: "oracle-greedy" extends GreedyConfig {}
}

/// Greedy with full information. CHEATS.
#[derive(Clone, Debug)]
pub struct OracleGreedy {
    cfg: OracleGreedyConfig,
    rng: Rng,
    info: Option<AgentInfo>,
}

impl FromConfig for OracleGreedy {
    type Config = OracleGreedyConfig;
    fn from_config(cfg: OracleGreedyConfig) -> Self {
        OracleGreedy {
            cfg,
            rng: Rng::new(0),
            info: None,
        }
    }
}

impl Oracle for OracleGreedy {
    fn name(&self) -> String {
        self.cfg.label()
    }

    fn new_game(&mut self, _color: Color, seed: u64) {
        self.rng = Rng::new(seed);
        self.info = None;
    }

    fn choose_move(&mut self, game: &Game, _limits: &Limits) -> Move {
        let pos = game.position();
        let ctx = Ctx::full_information(pos);
        let mut moves = pos.legal_moves().to_vec();
        moves.sort_unstable();
        let d = decide(&ctx, &moves, &self.cfg.base, &|_, _| Some(0.0));
        self.info = Some(d.info);
        sample(&d.policy, &mut self.rng).expect("oracle-greedy: no legal moves")
    }

    fn last_info(&self) -> Option<AgentInfo> {
        self.info.clone()
    }
}
