//! Deterministic, seeded weighted sampling.
//!
//! * [`resample`] — unbiased reduction of a weighted set to at most `target`
//!   *distinct* states (Fearnhead–Clifford "optimal resampling" with
//!   systematic selection). States whose weight is at least the threshold
//!   `c` are kept with their weight; every other state is kept with
//!   probability `w/c` and then carries weight `c`. Hence
//!   `E[new weight] = old weight` for every state (unbiased), selection is
//!   weight-proportional, and no state is duplicated.
//! * [`sample_without_replacement`] — Efraimidis–Spirakis weighted sampling
//!   without replacement (keys `ln(u)/w`, top `k`).

use fow_core::rng::{Rng, SplitMix64};
use rayon::prelude::*;

use crate::key::PAR_MIN;

/// Mixes several words into one seed (SplitMix64 finaliser chain).
pub fn mix_seed(parts: &[u64]) -> u64 {
    let mut h = 0x5eed_0fbe_11ef_0042_u64;
    for &p in parts {
        let (v, _) = SplitMix64::new(h ^ p).step();
        h = v;
    }
    h
}

/// Unbiased resampling to at most `target` distinct states.
///
/// Returns `(index, new_weight)` pairs in increasing index order. The new
/// weights sum (up to rounding) to the sum of the input weights. If
/// `weights.len() <= target` every state is returned unchanged.
pub fn resample(weights: &[f64], target: usize, rng: &mut Rng) -> Vec<(usize, f64)> {
    let n = weights.len();
    if n <= target {
        return weights.iter().copied().enumerate().collect();
    }
    if target == 0 {
        return Vec::new();
    }
    let total: f64 = weights.iter().sum();

    // Threshold c: smallest k (number of "certain" states) such that the
    // (k+1)-th largest weight is below c_k = tail_k / (target - k).
    let mut sorted: Vec<f64> = weights.to_vec();
    if n >= PAR_MIN {
        sorted.par_sort_unstable_by(|a, b| b.total_cmp(a));
    } else {
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    }
    let mut tail = total;
    let mut c = tail / target as f64;
    for (k, &w) in sorted.iter().enumerate().take(target) {
        c = tail / (target - k) as f64;
        if w < c {
            break;
        }
        tail -= w;
    }
    drop(sorted);

    let u = rng.next_f64();
    let mut acc = 0.0f64;
    let mut next = u;
    let mut out = Vec::with_capacity(target + 1);
    for (i, &w) in weights.iter().enumerate() {
        if w >= c {
            out.push((i, w));
        } else {
            acc += w / c;
            if acc > next {
                out.push((i, c));
                next += 1.0;
            }
        }
    }
    out
}

/// Efraimidis–Spirakis weighted sampling without replacement: returns the
/// indices of `k` distinct states (all of them if `k >= len`), in order of
/// decreasing key. Deterministic given `rng`'s state. Zero or negative
/// weights are never chosen before positive ones.
pub fn sample_without_replacement(weights: &[f64], k: usize, rng: &mut Rng) -> Vec<usize> {
    let n = weights.len();
    if k == 0 || n == 0 {
        return Vec::new();
    }
    // key = ln(u) / w with u in (0, 1]; larger is better.
    let mut keyed: Vec<(f64, usize)> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let u = 1.0 - rng.next_f64(); // (0, 1]
            let key = if w > 0.0 {
                u.ln() / w
            } else {
                f64::NEG_INFINITY
            };
            (key, i)
        })
        .collect();
    let cmp = |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if k < n {
        keyed.select_nth_unstable_by(k - 1, cmp);
        keyed.truncate(k);
    }
    keyed.sort_unstable_by(cmp);
    keyed.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_is_unbiased_and_distinct() {
        let weights: Vec<f64> = (0..200)
            .map(|i| 1.0 + (i % 7) as f64 + if i == 3 { 500.0 } else { 0.0 })
            .collect();
        let total: f64 = weights.iter().sum();
        let mut acc = vec![0.0; weights.len()];
        let reps = 4000;
        for r in 0..reps {
            let mut rng = Rng::new(r);
            let out = resample(&weights, 50, &mut rng);
            assert!(out.len() <= 51 && out.len() >= 49, "{}", out.len());
            let s: f64 = out.iter().map(|x| x.1).sum();
            assert!((s - total).abs() < 1e-9 * total);
            for w in out.windows(2) {
                assert!(w[0].0 < w[1].0);
            }
            // The heavy state is always kept with its own weight.
            assert!(out.iter().any(|&(i, w)| i == 3 && w == weights[3]));
            for (i, w) in out {
                acc[i] += w;
            }
        }
        for (i, &w) in weights.iter().enumerate() {
            let mean = acc[i] / reps as f64;
            assert!(
                (mean - w).abs() < 0.15 * w + 0.05,
                "state {i}: {mean} vs {w}"
            );
        }
    }

    #[test]
    fn es_sampling_prefers_heavy() {
        let weights = [1.0, 100.0, 1.0, 1.0];
        let mut hits = 0;
        for s in 0..200 {
            let mut rng = Rng::new(s);
            let idx = sample_without_replacement(&weights, 2, &mut rng);
            assert_eq!(idx.len(), 2);
            assert_ne!(idx[0], idx[1]);
            if idx.contains(&1) {
                hits += 1;
            }
        }
        assert!(hits > 190);
        let mut rng = Rng::new(1);
        assert_eq!(sample_without_replacement(&weights, 10, &mut rng).len(), 4);
    }
}
