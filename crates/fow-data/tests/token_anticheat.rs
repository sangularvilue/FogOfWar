//! Information isolation of the sequence-model tokens (DESIGN.md §5): an
//! agent whose policy is perturbed by a hash of its whole token stream
//! must pass the anti-cheat harness — the tokens are identical whenever the
//! player's observation streams are, although the hidden states differ. A
//! deliberately peeking token source (one extra token from the true board)
//! must be caught. Mirrors `anticheat.rs` (the feature planes).

use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation, Position};
use fow_data::tokens::Token;
use fow_data::Tokenizer;
use fow_engine::anticheat::{check_with, AntiCheatConfig, Branch};
use fow_engine::{make_agent, Agent, Limits};

type Truth = Arc<Mutex<Option<Position>>>;

/// Greedy agent whose probabilities are perturbed by a hash of every token
/// it has produced so far.
struct TokenHashAgent {
    base: Box<dyn Agent>,
    tok: Tokenizer,
    tokens: Vec<Token>,
    /// Cheating variant: after each observation, one extra token from the
    /// true board (set by the harness hook).
    peek: Option<Truth>,
}

impl TokenHashAgent {
    fn new(peek: Option<Truth>) -> Self {
        TokenHashAgent {
            base: make_agent("greedy:temp=1").unwrap(),
            tok: Tokenizer::new(Color::White),
            tokens: Vec::new(),
            peek,
        }
    }
}

impl Agent for TokenHashAgent {
    fn name(&self) -> String {
        "token-hash".into()
    }
    fn new_game(&mut self, color: Color, seed: u64) {
        self.base.new_game(color, seed);
        self.tok.reset(color);
        self.tokens.clear();
    }
    fn observe(&mut self, obs: &Observation) {
        self.base.observe(obs);
        self.tok.observe(obs, &mut self.tokens);
        if let Some(truth) = &self.peek {
            if let Some(pos) = truth.lock().unwrap().as_ref() {
                let key: u32 = (0..64u8)
                    .filter_map(|s| {
                        pos.piece_at(s)
                            .map(|p| s as u32 * (1 + p.kind.index() as u32))
                    })
                    .sum();
                self.tokens.push(Token::Square {
                    ply: obs.ply,
                    sq: (key % 64) as u8,
                    content: 0,
                });
            }
        }
    }
    fn policy(&mut self, limits: &Limits) -> Vec<(Move, f32)> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.tokens.hash(&mut h);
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
        pairs: 80,
        seed: 5,
        opponent: "greedy:temp=1".to_string(),
        ..AntiCheatConfig::default()
    }
}

#[test]
fn tokens_depend_only_on_the_observation_stream() {
    let mut make = |_: Branch| -> Box<dyn Agent> { Box::new(TokenHashAgent::new(None)) };
    let r = check_with("token-hash", &mut make, &config(), &mut |_, _| {});
    println!("{}", r.summary());
    assert!(r.passed(), "{}", r.summary());
    assert!(r.decisions_diverged >= 50, "{}", r.summary());
}

#[test]
fn harness_catches_a_peeking_token() {
    let truths: [Truth; 2] = [Arc::default(), Arc::default()];
    let t = truths.clone();
    let mut make = move |b: Branch| -> Box<dyn Agent> {
        Box::new(TokenHashAgent::new(Some(t[b as usize].clone())))
    };
    let mut hook = |b: Branch, g: &fow_core::Game| {
        *truths[b as usize].lock().unwrap() = Some(g.position().clone());
    };
    let r = check_with("token-peek", &mut make, &config(), &mut hook);
    println!("{}", r.summary());
    assert!(
        r.mismatches > 0,
        "peeking tokens not detected: {}",
        r.summary()
    );
}
