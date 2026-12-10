//! Information isolation of the feature encoder (DESIGN.md §5): an agent
//! whose policy is a hash of its feature planes must pass the anti-cheat
//! harness — i.e. the planes are identical whenever the player's observation
//! streams are, even though the hidden states differ. A deliberately
//! cheating extra-plane provider must be caught.

use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation, Position};
use fow_data::{ExtraPlanes, FeatureEncoder};
use fow_engine::anticheat::{check_with, AntiCheatConfig, Branch};
use fow_engine::{make_agent, Agent, Limits};

/// Greedy agent whose probabilities are perturbed by a hash of the
/// feature planes: any dependence of the planes on hidden information shows
/// up as a policy mismatch.
struct FeatureHashAgent {
    base: Box<dyn Agent>,
    enc: FeatureEncoder,
    make_enc: Box<dyn Fn(Color) -> FeatureEncoder + Send>,
}

impl FeatureHashAgent {
    fn new(make_enc: Box<dyn Fn(Color) -> FeatureEncoder + Send>) -> Self {
        FeatureHashAgent {
            base: make_agent("greedy:temp=1").unwrap(),
            enc: make_enc(Color::White),
            make_enc,
        }
    }
}

impl Agent for FeatureHashAgent {
    fn name(&self) -> String {
        format!("feature-hash({})", self.enc.version_id())
    }
    fn new_game(&mut self, color: Color, seed: u64) {
        self.base.new_game(color, seed);
        self.enc = (self.make_enc)(color);
    }
    fn observe(&mut self, obs: &Observation) {
        self.base.observe(obs);
        self.enc.observe(obs);
    }
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for x in self.enc.planes() {
            x.to_bits().hash(&mut h);
        }
        let mut rng = Rng::new(h.finish());
        let mut p = self.base.policy(limits);
        let mut z = 0.0;
        for (_, w) in p.iter_mut() {
            *w = (*w + 0.05) * (1.0 + rng.next_f64() as f32);
            z += *w;
        }
        for (_, w) in p.iter_mut() {
            *w /= z;
        }
        p
    }
    fn rng(&mut self) -> &mut Rng {
        self.base.rng()
    }
}

fn config() -> AntiCheatConfig {
    AntiCheatConfig {
        pairs: 60,
        seed: 3,
        opponent: "greedy:temp=1".to_string(),
        ..AntiCheatConfig::default()
    }
}

#[test]
fn feature_planes_depend_only_on_the_observation_stream() {
    let mut make = |_: Branch| -> Box<dyn Agent> {
        Box::new(FeatureHashAgent::new(Box::new(FeatureEncoder::new)))
    };
    let r = check_with("feature-hash", &mut make, &config(), &mut |_, _| {});
    println!("{}", r.summary());
    assert!(r.passed(), "{}", r.summary());
    assert!(r.decisions_diverged >= 50, "{}", r.summary());
}

type Truth = Arc<Mutex<Option<Position>>>;

/// Cheats: writes a plane from the true position (set by the harness hook).
struct Peek(Truth);

impl ExtraPlanes for Peek {
    fn id(&self) -> String {
        "peek".into()
    }
    fn num_planes(&self) -> usize {
        1
    }
    fn reset(&mut self, _: Color) {}
    fn observe(&mut self, _: &Observation) {}
    fn write_planes(&self, out: &mut [f32]) {
        out.fill(0.0);
        if let Some(pos) = self.0.lock().unwrap().as_ref() {
            for sq in 0..64u8 {
                if pos.piece_at(sq).is_some() {
                    out[sq as usize] = 1.0;
                }
            }
        }
    }
}

#[test]
fn harness_catches_a_peeking_extra_plane() {
    let truths: [Truth; 2] = [Arc::default(), Arc::default()];
    let t = truths.clone();
    let mut make = move |b: Branch| -> Box<dyn Agent> {
        let truth = t[b as usize].clone();
        Box::new(FeatureHashAgent::new(Box::new(move |c| {
            FeatureEncoder::new(c).with_extra(Box::new(Peek(truth.clone())))
        })))
    };
    let mut hook = |b: Branch, g: &fow_core::Game| {
        *truths[b as usize].lock().unwrap() = Some(g.position().clone());
    };
    let r = check_with("peek", &mut make, &config(), &mut hook);
    println!("{}", r.summary());
    assert!(r.mismatches > 0, "cheating features not detected: {}", r.summary());
}
