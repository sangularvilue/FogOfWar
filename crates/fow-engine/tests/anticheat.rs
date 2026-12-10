//! Information-isolation tests (DESIGN.md §5): every registered agent must
//! pass the anti-cheat harness, and the harness must catch agents that peek
//! at the referee or leak state between instances.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, Position};
use fow_engine::anticheat::{check_agent, check_spec, check_with, AntiCheatConfig, Branch};
use fow_engine::{agent_names, make_agent, Agent, Limits};

#[test]
fn every_registered_agent_passes() {
    for name in agent_names() {
        let r = check_agent(name, 100, 7);
        println!("{}", r.summary());
        assert!(r.passed(), "{}", r.summary());
        assert!(r.pairs_diverged >= 60, "{}", r.summary());
        assert!(r.decisions_diverged >= 150, "{}", r.summary());
    }
}

#[test]
fn non_default_configs_pass() {
    let cfg = AntiCheatConfig {
        pairs: 40,
        seed: 99,
        opponent: "random".to_string(),
        ..AntiCheatConfig::default()
    };
    for spec in [
        "greedy:temp=0",
        "greedy:temp=2,mix=0.2",
        "scout:info=0.2,zone=3",
        "guardian:safety=1,memory=3,temp=0.1",
    ] {
        let r = check_spec(spec, &cfg);
        println!("{}", r.summary());
        assert!(r.passed(), "{}", r.summary());
    }
    assert!(check_agent("nosuch", 2, 0).error.is_some());
}

type Truth = Arc<Mutex<Option<Position>>>;

#[derive(Clone, Copy, Debug)]
enum Cheat {
    /// Perturbs probabilities with bits of the true position's hash.
    Blatant,
    /// Removes moves that leave its king capturable in the true position —
    /// the kind of leak a buggy belief/search integration would cause.
    Subtle,
}

/// A greedy agent that is handed a sneaky reference to the referee position.
struct Peeker {
    inner: Box<dyn Agent>,
    truth: Truth,
    cheat: Cheat,
}

impl Agent for Peeker {
    fn name(&self) -> String {
        format!("peeker({:?})", self.cheat)
    }
    fn new_game(&mut self, color: Color, seed: u64) {
        self.inner.new_game(color, seed);
    }
    fn observe(&mut self, obs: &Observation) {
        self.inner.observe(obs);
    }
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        let mut p = self.inner.policy(limits);
        let Some(pos) = self.truth.lock().unwrap().clone() else {
            return p;
        };
        match self.cheat {
            Cheat::Blatant => {
                let h = pos.zobrist();
                for (i, e) in p.iter_mut().enumerate() {
                    e.1 *= 1.0 + ((h >> (i % 61)) & 1) as f32;
                }
            }
            Cheat::Subtle => {
                let us = pos.side_to_move();
                let safe = |m: Move| {
                    let a = pos.after(m);
                    a.king_square(us)
                        .is_none_or(|k| !a.attacks_square(!us, k))
                };
                if p.iter().any(|&(m, q)| q > 0.0 && safe(m)) {
                    for e in p.iter_mut() {
                        if !safe(e.0) {
                            e.1 = 0.0;
                        }
                    }
                }
            }
        }
        let z: f32 = p.iter().map(|e| e.1).sum();
        for e in p.iter_mut() {
            e.1 /= z;
        }
        p
    }
    fn rng(&mut self) -> &mut Rng {
        self.inner.rng()
    }
}

fn run_peeker(cheat: Cheat, pairs: usize) -> fow_engine::anticheat::AntiCheatReport {
    let truths: [Truth; 2] = [Arc::default(), Arc::default()];
    let mut make = |b: Branch| -> Box<dyn Agent> {
        Box::new(Peeker {
            inner: make_agent("greedy").unwrap(),
            truth: truths[b as usize].clone(),
            cheat,
        })
    };
    let mut hook = |b: Branch, g: &Game| {
        *truths[b as usize].lock().unwrap() = Some(g.position().clone());
    };
    let cfg = AntiCheatConfig {
        pairs,
        seed: 3,
        ..AntiCheatConfig::default()
    };
    check_with(&format!("peeker({cheat:?})"), &mut make, &cfg, &mut hook)
}

#[test]
fn cheating_agents_are_caught() {
    for cheat in [Cheat::Blatant, Cheat::Subtle] {
        let r = run_peeker(cheat, 100);
        println!("{}", r.summary());
        assert!(!r.passed(), "{}", r.summary());
        assert!(r.mismatches > 0, "{}", r.summary());
    }
}

static INSTANCES: AtomicU64 = AtomicU64::new(0);

/// Leaks state between instances: its sampling seed depends on a global
/// counter (the "transposition table carried over" pitfall of §8).
struct Leaky {
    inner: Box<dyn Agent>,
    rng: Rng,
}

impl Agent for Leaky {
    fn name(&self) -> String {
        "leaky".to_string()
    }
    fn new_game(&mut self, color: Color, seed: u64) {
        self.inner.new_game(color, seed);
        self.rng = Rng::new(seed ^ INSTANCES.fetch_add(1, Ordering::Relaxed));
    }
    fn observe(&mut self, obs: &Observation) {
        self.inner.observe(obs);
    }
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        self.inner.policy(limits)
    }
    fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }
}

#[test]
fn state_leaks_are_caught() {
    let mut make = |_: Branch| -> Box<dyn Agent> {
        Box::new(Leaky {
            inner: make_agent("greedy:temp=1").unwrap(),
            rng: Rng::new(0),
        })
    };
    let cfg = AntiCheatConfig {
        pairs: 6,
        ..AntiCheatConfig::default()
    };
    let r = check_with("leaky", &mut make, &cfg, &mut |_, _| {});
    println!("{}", r.summary());
    assert!(!r.passed());
    assert!(r.mismatches > 0);
}
