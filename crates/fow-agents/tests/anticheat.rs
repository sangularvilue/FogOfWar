//! Information-isolation tests (DESIGN.md §5) for the belief agents, run
//! through fow-engine's harness with this crate's registry: two instances
//! of the tested agent play observation-equivalent games with different
//! hidden states and must produce bit-identical policies.
//!
//! Small worlds / depth / belief caps keep the run time reasonable; the
//! code paths are the same as with the defaults (including belief
//! resampling, which the small caps trigger).

use fow_agents::make_agent;
use fow_engine::anticheat::{check_with_opponent, AntiCheatConfig, AntiCheatReport, Branch};
use fow_engine::Limits;

fn run(spec_a: &str, spec_b: &str, cfg: &AntiCheatConfig) -> AntiCheatReport {
    let (a, b) = (spec_a.to_string(), spec_b.to_string());
    let mut make = move |br: Branch| match br {
        Branch::A => make_agent(&a).unwrap(),
        Branch::B => make_agent(&b).unwrap(),
    };
    let opp = cfg.opponent.clone();
    let mut make_opp = move || make_agent(&opp);
    check_with_opponent(spec_a, &mut make, &mut make_opp, cfg, &mut |_, _| {})
}

fn cfg(pairs: usize, seed: u64, opponent: &str) -> AntiCheatConfig {
    AntiCheatConfig {
        pairs,
        seed,
        max_plies: 120,
        opponent: opponent.to_string(),
        ..AntiCheatConfig::default()
    }
}

fn check(r: &AntiCheatReport, min_pairs: usize, min_decisions: usize) {
    println!("{}", r.summary());
    assert!(r.passed(), "{}", r.summary());
    assert!(r.pairs_diverged >= min_pairs, "{}", r.summary());
    assert!(r.decisions_diverged >= min_decisions, "{}", r.summary());
}

#[test]
fn search_passes() {
    let s = "search:worlds=8,depth=2,kcworlds=32,states=20000";
    let r = run(s, s, &cfg(100, 7, "greedy:temp=1"));
    check(&r, 60, 150);
}

#[test]
fn search_is_thread_count_independent() {
    // Branch A searches with 1 worker, branch B with 3: policies must still
    // be bit-identical (and the hidden states differ, as usual).
    let a = "search:worlds=12,depth=2,kcworlds=24,states=5000,threads=1";
    let b = "search:worlds=12,depth=2,kcworlds=24,states=5000,threads=3";
    let r = run(a, b, &cfg(40, 11, "guardian:temp=0.5"));
    check(&r, 20, 40);
}

#[test]
fn search_with_node_limit_passes() {
    let s = "search:worlds=24,depth=3,kcworlds=24,states=5000,threads=2,temp=0.02";
    let c = AntiCheatConfig {
        limits: Limits {
            nodes: Some(20_000),
            depth: Some(2),
            time_ms: None,
        },
        ..cfg(30, 5, "random")
    };
    let r = run(s, s, &c);
    check(&r, 15, 30);
}

#[test]
fn bayes_passes() {
    let s = "bayes:worlds=32,states=20000,info=0.01,temp=0.02";
    let r = run(s, s, &cfg(100, 9, "greedy:temp=1"));
    check(&r, 60, 150);
    let s = "bayes:worlds=16,states=5000,qs=false,info=0.005,prior=fitted";
    let r = run(s, s, &cfg(30, 21, "search:worlds=4,depth=1,states=2000"));
    check(&r, 10, 20);
}
