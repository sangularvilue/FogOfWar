//! Engine registry: spec strings → agents / oracles.
//!
//! To register an engine add one line to [`ENGINES`]:
//!
//! ```ignore
//! agent_entry!("bayes", "E4", "belief tracker + one-ply expectation", BayesAgent),
//! oracle_entry!("oracle", "oracle", "CHEATS: alpha-beta on the true position", AlphaBetaOracle),
//! ```
//!
//! where the type implements [`Agent`] (or [`Oracle`]) and [`FromConfig`]
//! with a config declared by [`crate::engine_config!`].

use std::fmt::Write as _;

use crate::engines::{GreedyAgent, GuardianAgent, OracleGreedy, RandomAgent, ScoutAgent};
use crate::spec::{EngineConfig, ParamHelp, Spec};
use crate::{Agent, Oracle, Player};

/// Construction of an engine from its config.
pub trait FromConfig {
    type Config: EngineConfig;
    fn from_config(cfg: Self::Config) -> Self;
}

/// How to build a registered engine.
#[derive(Clone, Copy)]
pub enum Builder {
    Agent(fn(&Spec) -> Result<Box<dyn Agent>, String>),
    /// Cheating full-information reference player.
    Oracle(fn(&Spec) -> Result<Box<dyn Oracle>, String>),
}

/// One registered engine.
#[derive(Clone, Copy)]
pub struct EngineEntry {
    /// Spec name (`"greedy"`).
    pub name: &'static str,
    /// Roadmap id (`"E1"`, `"oracle"`).
    pub id: &'static str,
    pub summary: &'static str,
    pub help: fn() -> Vec<ParamHelp>,
    pub builder: Builder,
}

impl EngineEntry {
    pub fn is_oracle(&self) -> bool {
        matches!(self.builder, Builder::Oracle(_))
    }
}

/// Builds an agent of type `A` from a parsed spec.
pub fn build_agent<A: Agent + FromConfig + 'static>(spec: &Spec) -> Result<Box<dyn Agent>, String> {
    Ok(Box::new(A::from_config(A::Config::from_params(&spec.params)?)))
}

/// Builds an oracle of type `O` from a parsed spec.
pub fn build_oracle<O: Oracle + FromConfig + 'static>(
    spec: &Spec,
) -> Result<Box<dyn Oracle>, String> {
    Ok(Box::new(O::from_config(O::Config::from_params(&spec.params)?)))
}

/// Registry line for an [`Agent`] type.
#[macro_export]
macro_rules! agent_entry {
    ($name:literal, $id:literal, $summary:literal, $ty:ty) => {
        $crate::registry::EngineEntry {
            name: $name,
            id: $id,
            summary: $summary,
            help: <<$ty as $crate::registry::FromConfig>::Config as $crate::spec::ParamSet>::help,
            builder: $crate::registry::Builder::Agent($crate::registry::build_agent::<$ty>),
        }
    };
}

/// Registry line for an [`Oracle`] type.
#[macro_export]
macro_rules! oracle_entry {
    ($name:literal, $id:literal, $summary:literal, $ty:ty) => {
        $crate::registry::EngineEntry {
            name: $name,
            id: $id,
            summary: $summary,
            help: <<$ty as $crate::registry::FromConfig>::Config as $crate::spec::ParamSet>::help,
            builder: $crate::registry::Builder::Oracle($crate::registry::build_oracle::<$ty>),
        }
    };
}

/// Every registered engine.
pub static ENGINES: &[EngineEntry] = &[
    agent_entry!("random", "E0", "uniform over the legal moves", RandomAgent),
    agent_entry!(
        "greedy",
        "E1",
        "king capture > material/risk/threats on the known board > development; softmax",
        GreedyAgent
    ),
    agent_entry!(
        "scout",
        "E2",
        "greedy + reward for revealing fogged squares (near our king / enemy half)",
        ScoutAgent
    ),
    agent_entry!(
        "guardian",
        "E3",
        "greedy + king safety: fogged lines to the king, remembered threats",
        GuardianAgent
    ),
    oracle_entry!(
        "oracle-greedy",
        "oracle",
        "CHEATS: greedy on the true position (reference ceiling only)",
        OracleGreedy
    ),
];

fn find(spec: &str) -> Result<(Spec, &'static EngineEntry), String> {
    find_in(ENGINES, spec)
}

/// Looks `spec`'s engine up in `entries` (any registry, e.g. a wider one
/// built by a downstream crate that extends [`ENGINES`]).
pub fn find_in<'a>(entries: &'a [EngineEntry], spec: &str) -> Result<(Spec, &'a EngineEntry), String> {
    let s = Spec::parse(spec)?;
    let e = entries.iter().find(|e| e.name == s.engine).ok_or_else(|| {
        format!(
            "unknown engine {:?} (known: {})",
            s.engine,
            entries.iter().map(|e| e.name).collect::<Vec<_>>().join(", ")
        )
    })?;
    Ok((s, e))
}

/// Builds an honest agent from a spec such as `"greedy:temp=0.3"` or
/// `"greedy(temp=0.3)"`. Oracles are refused.
pub fn make_agent(spec: &str) -> Result<Box<dyn Agent>, String> {
    make_agent_in(ENGINES, spec)
}

/// [`make_agent`] over an explicit registry.
pub fn make_agent_in(entries: &[EngineEntry], spec: &str) -> Result<Box<dyn Agent>, String> {
    let (s, e) = find_in(entries, spec)?;
    match e.builder {
        Builder::Agent(f) => f(&s),
        Builder::Oracle(_) => Err(format!(
            "{:?} is a cheating oracle, not an Agent (use make_player)",
            e.name
        )),
    }
}

/// Builds a cheating oracle from a spec.
pub fn make_oracle(spec: &str) -> Result<Box<dyn Oracle>, String> {
    make_oracle_in(ENGINES, spec)
}

/// [`make_oracle`] over an explicit registry.
pub fn make_oracle_in(entries: &[EngineEntry], spec: &str) -> Result<Box<dyn Oracle>, String> {
    let (s, e) = find_in(entries, spec)?;
    match e.builder {
        Builder::Oracle(f) => f(&s),
        Builder::Agent(_) => Err(format!("{:?} is an agent, not an oracle", e.name)),
    }
}

/// Builds whatever the spec names (agents and oracles) for the arena.
pub fn make_player(spec: &str) -> Result<Player, String> {
    make_player_in(ENGINES, spec)
}

/// [`make_player`] over an explicit registry.
pub fn make_player_in(entries: &[EngineEntry], spec: &str) -> Result<Player, String> {
    let (s, e) = find_in(entries, spec)?;
    Ok(match e.builder {
        Builder::Agent(f) => Player::Agent(f(&s)?),
        Builder::Oracle(f) => Player::Oracle(f(&s)?),
    })
}

/// Names of the registered honest agents.
pub fn agent_names() -> Vec<&'static str> {
    agent_names_in(ENGINES)
}

/// [`agent_names`] over an explicit registry.
pub fn agent_names_in(entries: &[EngineEntry]) -> Vec<&'static str> {
    entries
        .iter()
        .filter(|e| !e.is_oracle())
        .map(|e| e.name)
        .collect()
}

/// Human-readable list of engines and their parameters.
pub fn agent_specs_help() -> String {
    agent_specs_help_in(ENGINES)
}

/// [`agent_specs_help`] over an explicit registry.
pub fn agent_specs_help_in(entries: &[EngineEntry]) -> String {
    let mut s = String::from(
        "Engine specs: NAME, NAME:key=value,... or NAME(key=value,...)\n",
    );
    for (i, e) in entries.iter().enumerate() {
        let _ = writeln!(s, "\n  {:<14} [{}] {}", e.name, e.id, e.summary);
        let params = (e.help)();
        // Configs that extend an earlier engine's config list only their
        // own parameters.
        let base = entries[..i]
            .iter()
            .map(|b| (b, (b.help)()))
            .filter(|(_, bp)| !bp.is_empty() && params.starts_with(bp))
            .max_by_key(|(_, bp)| bp.len());
        let skip = match base {
            Some((b, bp)) => {
                let _ = writeln!(s, "      (all {} parameters, plus:)", b.name);
                bp.len()
            }
            None => 0,
        };
        for (k, d, h) in &params[skip..] {
            let _ = writeln!(s, "      {k:<8} = {d:<6} {h}");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::{GreedyConfig, GuardianConfig, OracleGreedyConfig, RandomConfig, ScoutConfig};

    #[test]
    fn entry_names_match_configs() {
        let names: Vec<&str> = ENGINES.iter().map(|e| e.name).collect();
        assert_eq!(
            names,
            vec![
                RandomConfig::ENGINE,
                GreedyConfig::ENGINE,
                ScoutConfig::ENGINE,
                GuardianConfig::ENGINE,
                OracleGreedyConfig::ENGINE
            ]
        );
        assert_eq!(agent_names(), vec!["random", "greedy", "scout", "guardian"]);
    }

    #[test]
    fn make_agent_round_trips_names() {
        for name in agent_names() {
            let a = make_agent(name).unwrap();
            let b = make_agent(&a.name()).unwrap();
            assert_eq!(a.name(), b.name());
        }
        let a = make_agent("greedy:temp=0.7,risk=2").unwrap();
        assert!(a.name().starts_with("greedy(temp=0.7,"));
        assert!(a.name().contains("risk=2"));
        assert!(make_agent("greedy:nope=1").is_err());
        assert!(make_agent("nosuch").is_err());
        assert!(make_agent("oracle-greedy").is_err());
        assert!(make_oracle("oracle-greedy").is_ok());
        assert!(make_oracle("greedy").is_err());
        assert!(make_player("oracle-greedy").unwrap().is_cheating());
        assert!(!make_player("scout:info=0.1").unwrap().is_cheating());
        assert!(make_player("oracle-greedy").unwrap().name().contains("CHEATS"));
        let h = agent_specs_help();
        for e in ENGINES {
            assert!(h.contains(e.name));
        }
        assert!(h.contains("safety"));
    }
}
