//! VecEnv throughput: learner env-steps per second (one learner action plus
//! the opponent's reply, planes + masks written every step) for each
//! opponent and thread count. The learner (and external opponents) play
//! uniformly random legal actions, so this measures the env alone.
//!
//! ```text
//! cargo run --release -p fow-rl --example throughput -- \
//!     [--envs 64] [--seconds 10] [--threads 1,2] [--features 2|1|0 (0 = raw)] [--belief-states 20000] \
//!     [--opponents random guardian bayes:states=30000 external]
//! ```

use std::time::Instant;

use fow_core::rng::Rng;
use fow_core::NUM_ACTIONS;
use fow_data::FeatureConfig;
use fow_rl::{ObsEncoding, VecEnv, VecEnvConfig};

fn random_actions(masks: &[bool], rng: &mut Rng) -> Vec<usize> {
    masks
        .chunks(NUM_ACTIONS)
        .map(|m| {
            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| m[a]).collect();
            legal[rng.below(legal.len())]
        })
        .collect()
}

fn main() {
    let mut envs = 64usize;
    let mut seconds = 10.0f64;
    let mut threads = vec![1usize, 2];
    let mut version = 2u32;
    let mut belief_states = fow_data::DEFAULT_BELIEF_STATES;
    let mut opponents: Vec<String> = ["random", "guardian", "bayes:states=30000", "external"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--envs" => envs = v.parse().unwrap(),
            "--seconds" => seconds = v.parse().unwrap(),
            "--threads" => threads = v.split(',').map(|x| x.parse().unwrap()).collect(),
            "--features" => version = v.parse().unwrap(),
            "--belief-states" => belief_states = v.parse().unwrap(),
            "--opponents" => {
                opponents.clear();
                while i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    opponents.push(args[i + 1].clone());
                    i += 1;
                }
                i += 1;
                continue;
            }
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }
    let encoding = if version == 0 {
        ObsEncoding::Raw
    } else {
        ObsEncoding::Planes(FeatureConfig::new(Some(version), Some(belief_states)).unwrap())
    };
    println!(
        "| opponent | threads | envs | learner steps/s | plies/s | episodes/s | {} |",
        encoding.describe()
    );
    println!("|---|---|---|---|---|---|---|");
    for opp in &opponents {
        for &t in &threads {
            let cfg = VecEnvConfig {
                num_envs: envs,
                seed: 1,
                threads: t,
                max_plies: 300,
                encoding: encoding.clone(),
                ..VecEnvConfig::default()
            };
            let mut env = VecEnv::new(cfg, &[(opp.clone(), 1.0)]).unwrap();
            let c = env.tensor_bytes();
            let mut rng = Rng::new(7);
            let mut planes = vec![0u8; envs * c];
            let mut masks = vec![false; envs * NUM_ACTIONS];
            let t0 = Instant::now();
            let start = env.counters();
            while t0.elapsed().as_secs_f64() < seconds {
                loop {
                    let ids = env.pending_external();
                    if ids.is_empty() {
                        break;
                    }
                    let mut p = vec![0u8; ids.len() * c];
                    let mut m = vec![false; ids.len() * NUM_ACTIONS];
                    env.write_external_inputs(&ids, &mut p, &mut m).unwrap();
                    let a = random_actions(&m, &mut rng);
                    env.step_external(&ids, &a).unwrap();
                }
                env.write_learner_inputs(&mut planes, &mut masks).unwrap();
                if c == 0 {
                    std::hint::black_box(env.learner_raw().unwrap());
                }
                let a = random_actions(&masks, &mut rng);
                env.step(&a).unwrap();
            }
            let dt = t0.elapsed().as_secs_f64();
            let n = env.counters();
            let steps = (n.learner_moves - start.learner_moves) as f64;
            let plies = (n.learner_moves + n.engine_moves + n.external_moves
                - start.learner_moves
                - start.engine_moves
                - start.external_moves) as f64;
            println!(
                "| {opp} | {t} | {envs} | {:.0} | {:.0} | {:.1} |  |",
                steps / dt,
                plies / dt,
                (n.episodes - start.episodes) as f64 / dt
            );
        }
    }
}
