//! Determinism of the VecEnv: every output is a pure function of (seed, env
//! index, opponent mix, actions) — independent of the thread count and of
//! how many other envs run next to it; `reset(seed)` equals a fresh env.

use fow_core::NUM_ACTIONS;
use fow_data::FeatureConfig;
use fow_rl::{EpisodeRecord, LearnerColor, ObsEncoding, RawBatch, VecEnv, VecEnvConfig};

/// FNV-1a over bytes: a deterministic "policy" from what a seat sees.
fn fnv(bytes: impl IntoIterator<Item = u8>, salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ salt;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn pick(planes: &[u8], mask: &[bool], salt: u64) -> usize {
    let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
    let h = fnv(planes.iter().copied().chain(legal.iter().map(|&a| a as u8)), salt);
    legal[(h % legal.len() as u64) as usize]
}

/// Everything env `i` produced, step by step.
#[derive(Default, PartialEq, Debug)]
struct Trace {
    planes: Vec<u8>,
    masks: Vec<bool>,
    rewards: Vec<u32>,
    flags: Vec<(bool, bool)>,
    episodes: Vec<EpisodeRecord>,
    external: Vec<u8>,
    labels: Vec<u8>,
    hidden: Vec<u64>,
}

fn opponents() -> Vec<(String, f64)> {
    [
        ("random", 1.0),
        ("greedy:temp=1", 1.0),
        ("guardian", 1.0),
        ("bayes:worlds=8,states=1500", 1.0),
        ("external:self", 1.5),
    ]
    .iter()
    .map(|(s, w)| (s.to_string(), *w))
    .collect()
}

fn config(n: usize, threads: usize) -> VecEnvConfig {
    VecEnvConfig {
        num_envs: n,
        seed: 42,
        threads,
        max_plies: 60,
        learner_color: LearnerColor::Alternate,
        encoding: ObsEncoding::Planes(FeatureConfig::v2(1_500)),
        ..VecEnvConfig::default()
    }
}

/// A raw batch's rows as bytes (for traces).
fn raw_rows(b: &RawBatch) -> Vec<Vec<u8>> {
    (0..b.rows())
        .map(|r| format!("{:?}", ((b.offsets[r]..b.offsets[r + 1]).map(|k| b.observation(k as usize)).collect::<Vec<_>>())).into_bytes())
        .collect()
}

/// Drives `env` for `steps` learner steps; the learner and the external
/// opponents play a hash of their own planes.
fn run(env: &mut VecEnv, steps: usize) -> Vec<Trace> {
    let n = env.num_envs();
    let c = env.tensor_bytes();
    let raw = c == 0;
    let mut traces: Vec<Trace> = (0..n).map(|_| Trace::default()).collect();
    for _ in 0..steps {
        loop {
            let ids = env.pending_external();
            if ids.is_empty() {
                break;
            }
            let mut p = vec![0u8; ids.len() * c];
            let mut m = vec![false; ids.len() * NUM_ACTIONS];
            env.write_external_inputs(&ids, &mut p, &mut m).unwrap();
            let views: Vec<Vec<u8>> = if raw {
                raw_rows(&env.external_raw(&ids).unwrap())
            } else {
                p.chunks(c.max(1)).map(|x| x.to_vec()).collect()
            };
            let acts: Vec<usize> = (0..ids.len())
                .map(|j| pick(&views[j], &m[j * NUM_ACTIONS..(j + 1) * NUM_ACTIONS], 7))
                .collect();
            for (j, &i) in ids.iter().enumerate() {
                traces[i].external.extend_from_slice(&views[j]);
            }
            env.step_external(&ids, &acts).unwrap();
        }
        let mut p = vec![0u8; n * c];
        let mut m = vec![false; n * NUM_ACTIONS];
        env.write_learner_inputs(&mut p, &mut m).unwrap();
        let rows = if raw { raw_rows(&env.learner_raw().unwrap()) } else { Vec::new() };
        let mut lab = vec![0u8; n * 64];
        let mut hid = vec![0u64; n];
        env.write_belief_targets(&mut lab, &mut hid).unwrap();
        let (r, te, tr, ep) = env.results();
        let mut acts = Vec::with_capacity(n);
        for i in 0..n {
            let mi = &m[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let pi: &[u8] = if raw { &rows[i] } else { &p[i * c..(i + 1) * c] };
            let t = &mut traces[i];
            t.planes.extend_from_slice(pi);
            t.masks.extend_from_slice(mi);
            t.rewards.push(r[i].to_bits());
            t.flags.push((te[i], tr[i]));
            t.episodes.extend(ep.iter().filter(|e| e.env == i).cloned());
            t.labels.extend_from_slice(&lab[i * 64..(i + 1) * 64]);
            t.hidden.push(hid[i]);
            acts.push(pick(pi, mi, 3));
        }
        env.step(&acts).unwrap();
    }
    traces
}

#[test]
fn independent_of_thread_count_and_of_other_envs() {
    let steps = 70;
    let a = run(&mut VecEnv::new(config(6, 1), &opponents()).unwrap(), steps);
    let b = run(&mut VecEnv::new(config(6, 3), &opponents()).unwrap(), steps);
    assert!(a == b, "outputs depend on the thread count");
    // Env i of a 3-env VecEnv is env i of the 6-env one.
    let c = run(&mut VecEnv::new(config(3, 2), &opponents()).unwrap(), steps);
    for i in 0..3 {
        assert!(a[i] == c[i], "env {i} depends on the other envs");
    }
    // The run covered episode ends and every opponent kind.
    let eps: Vec<&EpisodeRecord> = a.iter().flat_map(|t| t.episodes.iter()).collect();
    assert!(eps.len() >= 6, "{}", eps.len());
    let mut kinds: Vec<usize> = eps.iter().map(|e| e.opponent).collect();
    kinds.sort_unstable();
    kinds.dedup();
    assert!(kinds.len() >= 3, "{kinds:?}");
    assert!(a.iter().any(|t| !t.external.is_empty()));
}

#[test]
fn reset_reproduces_a_fresh_env() {
    let mut e = VecEnv::new(config(4, 2), &opponents()).unwrap();
    let first = run(&mut e, 25);
    e.reset(None).unwrap();
    assert!(run(&mut e, 25) == first, "reset() does not restart the same episodes");
    e.reset(Some(43)).unwrap();
    let other = run(&mut e, 25);
    let fresh = run(&mut VecEnv::new(VecEnvConfig { seed: 43, ..config(4, 1) }, &opponents()).unwrap(), 25);
    assert!(other == fresh, "reset(seed) differs from a fresh env with that seed");
    assert!(other != first);
}

#[test]
fn raw_streams_are_deterministic_too() {
    let raw = |n, t| VecEnvConfig {
        encoding: ObsEncoding::Raw,
        ..config(n, t)
    };
    let a = run(&mut VecEnv::new(raw(5, 1), &opponents()).unwrap(), 50);
    let b = run(&mut VecEnv::new(raw(5, 2), &opponents()).unwrap(), 50);
    assert!(a == b, "raw streams depend on the thread count");
    let c = run(&mut VecEnv::new(raw(2, 2), &opponents()).unwrap(), 50);
    assert!(a[..2] == c[..], "raw env streams depend on the other envs");
    assert!(a.iter().any(|t| !t.external.is_empty()));
    assert!(a.iter().any(|t| !t.episodes.is_empty()));
}
