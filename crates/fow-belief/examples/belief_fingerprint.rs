//! Fingerprint of belief trajectories (regression check: two builds, or two
//! code paths, must print identical lines for identical configurations).
//!
//! ```text
//! cargo run --release -p fow-belief --example belief_fingerprint -- \
//!     [--games N] [--max-states M] [--max-parents K] [--replays R] [--uniform]
//! ```
//!
//! Plays `N` random games (seeded), keeps a belief for both players and
//! hashes, after every update, the FEN of every state, every weight's bit
//! pattern, the status and |P|. Prints one hash per game and a total.

use fow_belief::{Belief, BeliefConfig, BeliefStatus, PriorConfig};
use fow_core::rng::{Rng, SplitMix64};
use fow_core::{Color, Game};

fn mix(h: u64, x: u64) -> u64 {
    SplitMix64::new(h ^ x).step().0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str, d: u64| -> u64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(|v| v.parse().unwrap())
            .unwrap_or(d)
    };
    let games = get("--games", 8);
    let max_states = get("--max-states", 2000) as usize;
    let max_parents = get("--max-parents", 0) as usize;
    let replays = get("--replays", 2) as u32;
    let uniform = args.iter().any(|a| a == "--uniform");
    let mut total = 0u64;
    for g in 0..games {
        let cfg = BeliefConfig {
            max_states,
            max_parents: (max_parents > 0).then_some(max_parents),
            replay_attempts: replays.min(2),
            max_total_replays: replays,
            recovery_samples: 256,
            seed: 1000 + g,
            prior: if uniform {
                PriorConfig::uniform()
            } else {
                PriorConfig::default()
            },
            ..BeliefConfig::default()
        };
        let mut rng = Rng::new(g);
        let mut game = Game::new().with_max_plies(120);
        let mut bs = [Color::White, Color::Black].map(|c| Belief::new(c, cfg.clone()));
        for b in bs.iter_mut() {
            b.update(&game.observation(b.me()));
        }
        let mut h = 0u64;
        while !game.is_over() {
            let moves = game.legal_moves();
            game.push(moves[rng.below(moves.len())]).unwrap();
            for b in bs.iter_mut() {
                b.update(&game.observation(b.me()));
                h = mix(h, b.len() as u64);
                h = mix(
                    h,
                    match b.status() {
                        BeliefStatus::Exact => 1,
                        BeliefStatus::Sampled => 2,
                        BeliefStatus::Approximate => 3,
                    },
                );
                for (s, w) in b.states().iter().zip(b.weights()) {
                    for byte in s.to_fen().bytes() {
                        h = mix(h, byte as u64);
                    }
                    h = mix(h, w.to_bits());
                }
            }
        }
        let st = [bs[0].stats(), bs[1].stats()];
        println!(
            "game {g}: plies {} hash {h:016x} resamples {}/{} replays {}/{} constraint {}/{}",
            game.ply(),
            st[0].resamples,
            st[1].resamples,
            st[0].replay_recoveries + st[0].failed_replays,
            st[1].replay_recoveries + st[1].failed_replays,
            st[0].constraint_recoveries,
            st[1].constraint_recoveries
        );
        total = mix(total, h);
    }
    println!("total {total:016x}");
}
