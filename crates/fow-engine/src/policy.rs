//! Policy helpers: softmax with temperature, uniform mixing, deterministic
//! sampling and tie-breaking.
//!
//! Policies are `Vec<(Move, f32)>` in **canonical move order** (ascending
//! [`Move`] `Ord`: from, to, promotion), so two agents that reach the same
//! decision produce bit-identical vectors and ties are always broken towards
//! the first move in that order.

use fow_core::rng::Rng;
use fow_core::{Move, Observation};

/// The observer's legal moves in canonical (sorted) order.
pub fn sorted_moves(obs: &Observation) -> Vec<Move> {
    let mut v = obs.legal_moves().to_vec();
    v.sort_unstable();
    v
}

/// Softmax of `scores / temp`.
///
/// * `temp <= 0` (or not finite): uniform over the arg-max set (exact
///   equality of scores).
/// * Non-finite scores (e.g. `-inf` for forbidden moves) get probability 0,
///   unless every score is non-finite, in which case the result is uniform.
///
/// Computed in `f64`; the result sums to 1 up to `f32` rounding.
pub fn softmax(scores: &[f32], temp: f32) -> Vec<f32> {
    let n = scores.len();
    if n == 0 {
        return Vec::new();
    }
    let max = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![1.0 / n as f32; n];
    }
    if !(temp > 0.0 && temp.is_finite()) {
        let k = scores.iter().filter(|&&s| s == max).count();
        return scores
            .iter()
            .map(|&s| if s == max { 1.0 / k as f32 } else { 0.0 })
            .collect();
    }
    let t = temp as f64;
    let w: Vec<f64> = scores
        .iter()
        .map(|&s| {
            if s.is_finite() {
                ((s as f64 - max as f64) / t).exp()
            } else {
                0.0
            }
        })
        .collect();
    let z: f64 = w.iter().sum();
    w.iter().map(|&x| (x / z) as f32).collect()
}

/// `p <- (1 - mix) * p + mix / n` (exploration / strategic mixing floor).
/// `mix` is clamped to `[0, 1]`; `mix = 0` leaves `probs` untouched.
pub fn mix_uniform(probs: &mut [f32], mix: f32) {
    let mix = mix.clamp(0.0, 1.0);
    if mix == 0.0 || probs.is_empty() {
        return;
    }
    let u = mix / probs.len() as f32;
    for p in probs.iter_mut() {
        *p = (1.0 - mix) * *p + u;
    }
}

/// Uniform policy over `moves`.
pub fn uniform_policy(moves: &[Move]) -> Vec<(Move, f32)> {
    let p = 1.0 / moves.len().max(1) as f32;
    moves.iter().map(|&m| (m, p)).collect()
}

/// Samples an index from (unnormalised, non-negative) weights with one draw
/// of `rng`. Deterministic given the RNG state. Falls back to the last
/// positive entry against rounding; `None` if no weight is positive.
pub fn sample_index(weights: &[f32], rng: &mut Rng) -> Option<usize> {
    let total: f64 = weights.iter().filter(|w| **w > 0.0).map(|&w| w as f64).sum();
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let u = rng.next_f64() * total;
    let mut acc = 0.0;
    let mut last = None;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            acc += w as f64;
            last = Some(i);
            if u < acc {
                return Some(i);
            }
        }
    }
    last
}

/// Samples a move from a policy. If no probability is positive, picks
/// uniformly (still one RNG draw). `None` only for an empty policy.
pub fn sample(policy: &[(Move, f32)], rng: &mut Rng) -> Option<Move> {
    if policy.is_empty() {
        return None;
    }
    let w: Vec<f32> = policy.iter().map(|&(_, p)| p).collect();
    let i = sample_index(&w, rng).unwrap_or_else(|| rng.below(policy.len()));
    Some(policy[i].0)
}

/// Highest-probability move; ties go to the first in policy order.
pub fn best_move(policy: &[(Move, f32)]) -> Option<(Move, f32)> {
    let mut best: Option<(Move, f32)> = None;
    for &(m, p) in policy {
        if best.is_none_or(|(_, bp)| p > bp) {
            best = Some((m, p));
        }
    }
    best
}

/// Shannon entropy (nats) of a policy.
pub fn entropy(policy: &[(Move, f32)]) -> f32 {
    policy
        .iter()
        .filter(|(_, p)| *p > 0.0)
        .map(|&(_, p)| -(p as f64) * (p as f64).ln())
        .sum::<f64>() as f32
}

/// Bit-exact equality of two policies (moves and `f32` bit patterns).
pub fn bit_identical(a: &[(Move, f32)], b: &[(Move, f32)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn softmax_basics() {
        let p = softmax(&[1.0, 2.0, 3.0], 1.0);
        assert!(close(p.iter().sum(), 1.0));
        assert!(p[0] < p[1] && p[1] < p[2]);
        // Temperature 0: uniform over the arg-max set.
        assert_eq!(softmax(&[1.0, 3.0, 3.0, 2.0], 0.0), vec![0.0, 0.5, 0.5, 0.0]);
        // Forbidden moves.
        let p = softmax(&[f32::NEG_INFINITY, 0.0, 0.0], 0.5);
        assert_eq!(p[0], 0.0);
        assert!(close(p[1], 0.5));
        // All forbidden -> uniform.
        assert_eq!(softmax(&[f32::NEG_INFINITY; 4], 1.0), vec![0.25; 4]);
        // Large spread does not overflow.
        let p = softmax(&[1000.0, 0.0], 0.01);
        assert_eq!(p, vec![1.0, 0.0]);
        assert!(softmax(&[], 1.0).is_empty());
    }

    #[test]
    fn mixing_and_sampling() {
        let mut p = vec![1.0, 0.0, 0.0, 0.0];
        mix_uniform(&mut p, 0.2);
        assert!(close(p[0], 0.85) && close(p[1], 0.05));
        let moves = [Move::new(8, 16), Move::new(9, 17), Move::new(10, 18)];
        let pol: Vec<(Move, f32)> = moves.iter().map(|&m| (m, 0.0)).collect();
        let mut rng = Rng::new(1);
        // All-zero policy still samples a legal move.
        assert!(moves.contains(&sample(&pol, &mut rng).unwrap()));
        let pol = vec![(moves[0], 0.0), (moves[1], 1.0), (moves[2], 0.0)];
        for _ in 0..100 {
            assert_eq!(sample(&pol, &mut rng), Some(moves[1]));
        }
        // Frequencies follow probabilities, deterministically.
        let pol = vec![(moves[0], 0.25), (moves[1], 0.75)];
        let count = |seed| {
            let mut r = Rng::new(seed);
            (0..4000)
                .filter(|_| sample(&pol, &mut r) == Some(moves[1]))
                .count()
        };
        let c = count(7);
        assert_eq!(c, count(7));
        assert!((2800..3200).contains(&c), "{c}");
        assert_eq!(best_move(&[(moves[0], 0.5), (moves[1], 0.5)]).unwrap().0, moves[0]);
        assert!(bit_identical(&pol, &pol.clone()));
        assert!(!bit_identical(&pol, &[(moves[0], 0.25), (moves[1], 0.7500001)]));
        assert!(close(entropy(&uniform_policy(&moves)), (3.0f32).ln()));
    }
}
