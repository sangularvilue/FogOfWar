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
fn issearch_passes() {
    let s =
        "issearch:worlds=8,depth=2,gworlds=6,cands=2,maxcands=3,solver=cfr,iters=16,kcworlds=256,states=20000";
    let r = run(s, s, &cfg(60, 13, "greedy:temp=1"));
    check(&r, 35, 90);
    // Fixed-reply solver, subgame value replacing PIMC.
    let s = "issearch:worlds=6,depth=1,gworlds=5,cands=2,solver=fixed,gmode=replace,kcflat=0.5,\
             kcworlds=64,states=5000,temp=0.02";
    let r = run(s, s, &cfg(30, 17, "guardian:temp=0.5"));
    check(&r, 15, 30);
}

#[test]
fn issearch_is_thread_count_independent() {
    // Branch A with 1 worker, branch B with 3: bit-identical policies.
    let a = "issearch:worlds=10,depth=2,gworlds=8,cands=2,maxcands=4,solver=cfr,iters=12,\
             kcworlds=64,states=5000,soft=0.2,threads=1";
    let b = "issearch:worlds=10,depth=2,gworlds=8,cands=2,maxcands=4,solver=cfr,iters=12,\
             kcworlds=64,states=5000,soft=0.2,threads=3";
    let r = run(a, b, &cfg(30, 19, "guardian:temp=0.5"));
    check(&r, 15, 30);
}

#[test]
fn issearch_with_node_limit_passes() {
    let s = "issearch:worlds=24,depth=3,gworlds=8,cands=3,iters=8,kcworlds=64,states=5000,\
             threads=2,temp=0.02";
    let c = AntiCheatConfig {
        limits: Limits {
            nodes: Some(30_000),
            depth: Some(2),
            time_ms: None,
        },
        ..cfg(20, 23, "random")
    };
    let r = run(s, s, &c);
    check(&r, 10, 20);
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

/// The refit / rich priors and the online mixture (`prior=adapt`, whose
/// weights are updated from the belief's own observation likelihoods):
/// identical observation streams must give bit-identical policies, also
/// with a different number of belief threads (the mixture's per-component
/// masses are summed in a fixed order).
#[test]
fn new_priors_pass() {
    for p in ["refit", "rich", "adapt"] {
        let s = format!("search:worlds=8,depth=2,kcworlds=32,states=20000,parents=5000,prior={p}");
        let r = run(&s, &s, &cfg(40, 31, "greedy:temp=1"));
        check(&r, 20, 50);
    }
    let s = "bayes:worlds=16,states=5000,info=0.005,prior=adapt";
    let r = run(s, s, &cfg(30, 37, "search:worlds=4,depth=1,states=2000"));
    check(&r, 10, 20);
    let s = "issearch:worlds=8,depth=2,gworlds=6,cands=2,maxcands=3,kcworlds=256,states=20000,\
             prior=adapt";
    let r = run(s, s, &cfg(20, 41, "greedy:temp=1"));
    check(&r, 10, 20);
}

#[test]
fn adapt_is_thread_count_independent() {
    let a = "search:worlds=12,depth=2,kcworlds=24,states=5000,threads=1,prior=adapt";
    let b = "search:worlds=12,depth=2,kcworlds=24,states=5000,threads=3,prior=adapt";
    let r = run(a, b, &cfg(30, 43, "guardian:temp=0.5"));
    check(&r, 15, 30);
}

// ---------------------------------------------------------------------
// Power check: a PIMC agent that leaks the true position as one extra
// world (weight 1/(K+1)) — the kind of bug a belief/search integration can
// have — must be caught.

use std::sync::{Arc, Mutex};

use fow_agents::search::SearchAgent;
use fow_agents::{PriorChoice, SearchConfig};
use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, Position};
use fow_engine::anticheat::check_with;
use fow_engine::{Agent, EngineConfig};
use fow_search::{score_to_win_prob, Searcher};

type Truth = Arc<Mutex<Option<Position>>>;

struct LeakyWorld {
    inner: SearchAgent,
    truth: Truth,
    searcher: Searcher,
}

impl Agent for LeakyWorld {
    fn name(&self) -> String {
        "leaky-world".into()
    }
    fn new_game(&mut self, c: Color, seed: u64) {
        self.inner.new_game(c, seed);
    }
    fn observe(&mut self, obs: &Observation) {
        self.inner.observe(obs);
    }
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        let p = self.inner.policy(limits);
        let Some(d) = self.inner.last_decision().cloned() else {
            return p;
        };
        let Some(pos) = self.truth.lock().unwrap().clone() else {
            return p;
        };
        if d.forced || d.q.is_empty() {
            return p;
        }
        let k = self.inner.config().worlds as f64;
        let mut true_p = vec![0.5; d.moves.len()];
        self.searcher.clear();
        for (m, cp) in self
            .searcher
            .score_root_moves(&pos, self.inner.config().depth)
        {
            if let Ok(i) = d.moves.binary_search(&m) {
                true_p[i] = score_to_win_prob(cp);
            }
        }
        let q: Vec<f64> =
            d.q.iter()
                .zip(&true_p)
                .map(|(a, b)| (a * k + b) / (k + 1.0))
                .collect();
        fow_agents::common::make_policy(&d.moves, &q, 0.0, 0.0)
    }
    fn rng(&mut self) -> &mut Rng {
        self.inner.rng()
    }
}

#[test]
fn leaking_one_true_world_is_caught() {
    let truths: [Truth; 2] = [Arc::default(), Arc::default()];
    let cfg_s = SearchConfig {
        worlds: 8,
        depth: 2,
        kcworlds: 16,
        states: 5000,
        prior: PriorChoice::Fitted,
        ..SearchConfig::default()
    };
    assert!(cfg_s.label().starts_with("search("));
    let mut make = |b: Branch| -> Box<dyn Agent> {
        Box::new(LeakyWorld {
            inner: SearchAgent::new(cfg_s.clone()),
            truth: truths[b as usize].clone(),
            searcher: Searcher::default(),
        })
    };
    let mut hook = |b: Branch, g: &Game| {
        *truths[b as usize].lock().unwrap() = Some(g.position().clone());
    };
    let r = check_with(
        "leaky-world",
        &mut make,
        &cfg(40, 3, "greedy:temp=1"),
        &mut hook,
    );
    println!("{}", r.summary());
    assert!(!r.passed(), "{}", r.summary());
    assert!(r.mismatches > 0, "{}", r.summary());
}
