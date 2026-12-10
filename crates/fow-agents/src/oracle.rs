//! `oracle-search` — **CHEATS**: full-information alpha-beta.
//!
//! An [`Oracle`] (never an [`fow_engine::Agent`]): the arena hands it the
//! referee's game and it searches the **true** position. It is E5 `search`
//! with a perfect belief — exactly one world, the real one — using the same
//! exact root scores, win-probability conversion and softmax, so
//! `oracle-search` vs `search` at equal depth measures what the fog costs.
//! Reference ceiling only; every report labels it as cheating.

use fow_core::rng::Rng;
use fow_core::{Color, Game, Move};
use fow_engine::policy::sample;
use fow_engine::registry::FromConfig;
use fow_engine::{engine_config, AgentInfo, EngineConfig, Limits, Oracle};
use fow_search::{SearchConfig as AbConfig, Searcher};

use crate::common::{argmax, make_policy, one_hot};
use crate::search::world_probs;

engine_config! {
    /// `oracle-search` configuration (same meaning as in `search`).
    pub struct OracleSearchConfig: "oracle-search" {
        depth: u32 = 3, "alpha-beta depth on the true position (plies, + quiescence)";
        temp: f32 = 0.0, "softmax temperature over win probabilities (0 = uniform over the best)";
        scale: f64 = 400.0, "win-probability logistic scale";
        mix: f32 = 0.0, "uniform mixing weight";
        ttmb: usize = 4, "transposition table MiB";
    }
}

/// Full-information alpha-beta. CHEATS.
pub struct OracleSearch {
    cfg: OracleSearchConfig,
    rng: Rng,
    searcher: Option<Searcher>,
    info: Option<AgentInfo>,
}

impl FromConfig for OracleSearch {
    type Config = OracleSearchConfig;
    fn from_config(cfg: OracleSearchConfig) -> Self {
        OracleSearch {
            cfg,
            rng: Rng::new(0),
            searcher: None,
            info: None,
        }
    }
}

impl Oracle for OracleSearch {
    fn name(&self) -> String {
        self.cfg.label()
    }

    fn new_game(&mut self, _color: Color, seed: u64) {
        self.rng = Rng::new(seed);
        self.info = None;
    }

    fn choose_move(&mut self, game: &Game, limits: &Limits) -> Move {
        let pos = game.position();
        let mut moves = pos.legal_moves().to_vec();
        moves.sort_unstable();
        assert!(!moves.is_empty(), "oracle-search: no legal moves");
        let policy = if let Some(&m) = moves.iter().find(|&&m| pos.captures_king(m)) {
            self.info = Some(AgentInfo {
                value: Some(1.0),
                belief_size: None,
                notes: format!("king capture {m} [CHEATS]"),
            });
            one_hot(&moves, m)
        } else {
            let depth = limits.depth.unwrap_or(self.cfg.depth).max(1);
            let ttmb = self.cfg.ttmb.max(1);
            let s = self.searcher.get_or_insert_with(|| {
                Searcher::new(AbConfig {
                    tt_mb: ttmb,
                    ..AbConfig::default()
                })
            });
            let (p, nodes) = world_probs(s, pos, &moves, depth, self.cfg.scale);
            let best = argmax(&p);
            self.info = Some(AgentInfo {
                value: Some(p[best] as f32),
                belief_size: None,
                notes: format!(
                    "best {} p={:.3} depth={depth} nodes={nodes} [CHEATS]",
                    moves[best], p[best]
                ),
            });
            make_policy(&moves, &p, self.cfg.temp, self.cfg.mix)
        };
        sample(&policy, &mut self.rng).expect("oracle-search: no legal moves")
    }

    fn last_info(&self) -> Option<AgentInfo> {
        self.info.clone()
    }
}
