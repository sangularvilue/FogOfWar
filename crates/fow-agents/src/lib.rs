//! # fow-agents — strong Fog of War agents and the full engine registry
//!
//! * E4 [`bayes`] — belief tracker + one-ply expected objective
//!   (E[quiescence value] − P(king capturable) + information gain).
//! * E5 [`search`] — belief tracker + PIMC: exact alpha-beta root scores in
//!   posterior-sampled worlds, averaged in win-probability space.
//! * [`oracle`] `oracle-search` — **CHEATS**: the same search on the true
//!   position (reference ceiling only; an [`Oracle`], never an [`Agent`]).
//! * [`presets`] — opponent-model presets for the belief (`prior=fitted`).
//! * The registry: [`make_agent`], [`make_player`], [`make_oracle`],
//!   [`agent_names`], [`agent_specs_help`] cover **every** engine (fow-engine's
//!   E0–E3 and oracle-greedy, plus E4, E5 and oracle-search). Drop-in
//!   replacements for the fow-engine functions of the same names.
//!
//! The belief agents see nothing but [`fow_core::Observation`]s: their only
//! game input is `Agent::observe`. Decisions are deterministic functions of
//! (config, seed, observation stream, node/depth limits), independent of the
//! thread count; see `tests/anticheat.rs`.
//!
//! ```
//! let mut a = fow_agents::make_agent("search:worlds=8,depth=2").unwrap();
//! assert!(a.name().starts_with("search(worlds=8,depth=2,"));
//! assert!(fow_agents::agent_names().contains(&"bayes"));
//! assert!(fow_agents::make_player("oracle-search").unwrap().is_cheating());
//! assert!(fow_agents::make_agent("oracle-search").is_err());
//! ```

pub mod bayes;
pub mod common;
pub mod isgame;
pub mod issearch;
pub mod kingsafe;
pub mod oracle;
pub mod presets;
pub mod search;

use std::sync::OnceLock;

pub use bayes::{BayesAgent, BayesConfig};
pub use common::PriorChoice;
pub use fow_engine::{Agent, AgentInfo, EngineEntry, Limits, Oracle, Player};
pub use issearch::{IsSearchAgent, IsSearchConfig};
pub use oracle::{OracleSearch, OracleSearchConfig};
pub use search::{SearchAgent, SearchConfig};

use fow_engine::{agent_entry, oracle_entry};

/// Every registered engine: fow-engine's agents, then E4 and E5, then the
/// cheating oracles.
pub fn engines() -> &'static [EngineEntry] {
    static REGISTRY: OnceLock<Vec<EngineEntry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let base = fow_engine::ENGINES;
        let mut v: Vec<EngineEntry> = base.iter().filter(|e| !e.is_oracle()).copied().collect();
        v.push(agent_entry!(
            "bayes",
            "E4",
            "belief + one-ply expectation: E[qsearch win prob] - P(king capturable) + info gain",
            BayesAgent
        ));
        v.push(agent_entry!(
            "search",
            "E5",
            "belief + PIMC: exact alpha-beta in posterior-sampled worlds, mean win probability",
            SearchAgent
        ));
        v.push(agent_entry!(
            "issearch",
            "E6",
            "belief + PIMC + observation-grouped subgames at the root (no strategy fusion at our next move), exact king safety over P",
            IsSearchAgent
        ));
        v.extend(base.iter().filter(|e| e.is_oracle()).copied());
        v.push(oracle_entry!(
            "oracle-search",
            "oracle",
            "CHEATS: alpha-beta on the true position (E5 with a perfect belief; ceiling only)",
            OracleSearch
        ));
        v
    })
}

/// Builds an honest agent from a spec (`"search:worlds=32,depth=2"`,
/// `"bayes(info=0.01)"`, `"guardian"`, ...). Oracles are refused.
pub fn make_agent(spec: &str) -> Result<Box<dyn Agent>, String> {
    fow_engine::make_agent_in(engines(), spec)
}

/// Builds a cheating oracle (`"oracle-search:depth=3"`, `"oracle-greedy"`).
pub fn make_oracle(spec: &str) -> Result<Box<dyn Oracle>, String> {
    fow_engine::make_oracle_in(engines(), spec)
}

/// Builds an agent or an oracle, for the arena.
pub fn make_player(spec: &str) -> Result<Player, String> {
    fow_engine::make_player_in(engines(), spec)
}

/// Names of every honest agent.
pub fn agent_names() -> Vec<&'static str> {
    fow_engine::agent_names_in(engines())
}

/// Names of the cheating oracles.
pub fn oracle_names() -> Vec<&'static str> {
    engines()
        .iter()
        .filter(|e| e.is_oracle())
        .map(|e| e.name)
        .collect()
}

/// Help text: spec syntax and every engine's parameters.
pub fn agent_specs_help() -> String {
    fow_engine::agent_specs_help_in(engines())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_covers_everything() {
        assert_eq!(
            agent_names(),
            vec!["random", "greedy", "scout", "guardian", "bayes", "search", "issearch"]
        );
        assert_eq!(oracle_names(), vec!["oracle-greedy", "oracle-search"]);
        for name in agent_names() {
            let a = make_agent(name).unwrap();
            let b = make_agent(&a.name()).unwrap();
            assert_eq!(a.name(), b.name());
            assert!(!make_player(name).unwrap().is_cheating());
        }
        for name in oracle_names() {
            assert!(make_agent(name).is_err());
            let o = make_oracle(name).unwrap();
            assert!(make_oracle(&o.name()).is_ok());
            assert!(make_player(name).unwrap().is_cheating());
            assert!(make_player(name).unwrap().name().contains("CHEATS"));
        }
        assert!(make_agent("search:nope=1").is_err());
        assert!(make_agent("search:prior=bogus").is_err());
        assert!(make_agent("search:prior=fitted,worlds=8").is_ok());
        for p in ["refit", "rich", "adapt"] {
            for e in ["bayes", "search", "issearch"] {
                let a = make_agent(&format!("{e}:prior={p}")).unwrap();
                assert!(a.name().contains(&format!("prior={p}")), "{}", a.name());
                assert_eq!(make_agent(&a.name()).unwrap().name(), a.name());
            }
        }
        let h = agent_specs_help();
        for e in engines() {
            assert!(h.contains(e.name));
        }
        assert!(h.contains("kcworlds"));
    }
}
