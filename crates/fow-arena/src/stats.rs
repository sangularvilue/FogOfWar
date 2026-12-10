//! Match statistics.
//!
//! **Score CI.** Games come in colour-swapped pairs with the same seed, so
//! the unit of observation is a pair: `x_p = (score of A in game 1 + score
//! of A in game 2) / 2 ∈ {0, ¼, ½, ¾, 1}` (draws are half points). The
//! score is the mean of `x_p`; its 95% CI is `mean ± 1.96·sd(x)/√pairs`
//! (normal approximation; pairing removes the colour and opening variance
//! and makes the interval slightly conservative-to-exact compared with a
//! per-game trinomial).
//!
//! **Elo.** `Elo(s) = −400·log10(1/s − 1)`; the CI maps the score CI bounds
//! through the same function. Scores of exactly 0 or 1 are clamped to
//! `½/games` from the edge and reported as bounds.
//!
//! **Bradley–Terry.** Ratings maximise `Σ_ij w_ij·log p_ij` with
//! `p_ij = 1/(1 + 10^((R_j − R_i)/400))`, `w_ij` = points of i vs j (draws =
//! ½), solved by the MM algorithm (Hunter 2004). One virtual draw per
//! played pairing regularises perfect scores (otherwise ratings diverge).

/// Wins / draws / losses from one side's point of view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wdl {
    pub w: u32,
    pub d: u32,
    pub l: u32,
}

impl Wdl {
    pub fn add(&mut self, score: f32) {
        if score > 0.75 {
            self.w += 1;
        } else if score < 0.25 {
            self.l += 1;
        } else {
            self.d += 1;
        }
    }

    pub fn games(&self) -> u32 {
        self.w + self.d + self.l
    }

    pub fn points(&self) -> f64 {
        self.w as f64 + 0.5 * self.d as f64
    }

    /// Score fraction (NaN with no games).
    pub fn score(&self) -> f64 {
        self.points() / self.games() as f64
    }
}

/// Mean and 95% CI half-width (`1.96·sd/√n`, sample sd). NaN half-width
/// for fewer than 2 samples.
pub fn mean_ci95(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mean = xs.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (mean, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    (mean, 1.96 * (var / n as f64).sqrt())
}

/// Elo difference for an expected score `s` (clamped into `[eps, 1-eps]`).
pub fn elo(s: f64, eps: f64) -> f64 {
    let s = s.clamp(eps, 1.0 - eps);
    -400.0 * (1.0 / s - 1.0).log10()
}

/// Elo estimate with 95% CI from a score and its CI half-width; `games`
/// sets the clamping epsilon. Returns `(elo, lo, hi, clamped)`.
pub fn elo_ci(score: f64, half: f64, games: usize) -> (f64, f64, f64, bool) {
    let eps = 0.5 / games.max(1) as f64;
    let clamped = score <= eps || score >= 1.0 - eps;
    let h = if half.is_finite() { half } else { 0.0 };
    (
        elo(score, eps),
        elo(score - h, eps),
        elo(score + h, eps),
        clamped,
    )
}

/// Bradley–Terry ratings (Elo scale, mean 0) from `points[i][j]` (points of
/// i against j) and `games[i][j]`, with `prior` virtual draws added to every
/// pairing that has games.
pub fn bradley_terry(points: &[Vec<f64>], games: &[Vec<f64>], prior: f64) -> Vec<f64> {
    let n = points.len();
    let mut w = vec![vec![0.0; n]; n];
    let mut g = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j && games[i][j] > 0.0 {
                w[i][j] = points[i][j] + 0.5 * prior;
                g[i][j] = games[i][j] + prior;
            }
        }
    }
    let mut gamma = vec![1.0f64; n];
    for _ in 0..100_000 {
        let mut next = vec![0.0; n];
        for i in 0..n {
            let wins: f64 = w[i].iter().sum();
            let denom: f64 = (0..n)
                .filter(|&j| j != i && g[i][j] > 0.0)
                .map(|j| g[i][j] / (gamma[i] + gamma[j]))
                .sum();
            next[i] = if denom > 0.0 { wins / denom } else { gamma[i] };
        }
        // Normalise (geometric mean 1).
        let lg = next.iter().map(|x: &f64| x.max(1e-300).ln()).sum::<f64>() / n as f64;
        for x in next.iter_mut() {
            *x = (*x / lg.exp()).max(1e-300);
        }
        let delta = next
            .iter()
            .zip(&gamma)
            .map(|(a, b)| (a.ln() - b.ln()).abs())
            .fold(0.0, f64::max);
        gamma = next;
        if delta < 1e-12 {
            break;
        }
    }
    gamma.iter().map(|x| 400.0 * x.log10()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elo_and_ci() {
        assert!((elo(0.5, 1e-9)).abs() < 1e-9);
        assert!((elo(0.75, 1e-9) - 190.848).abs() < 0.01);
        let (m, h) = mean_ci95(&[0.0, 1.0, 0.5, 0.5]);
        assert!((m - 0.5).abs() < 1e-12);
        assert!((h - 1.96 * (1.0f64 / 6.0).sqrt() / 2.0).abs() < 1e-9);
        let (e, lo, hi, cl) = elo_ci(1.0, 0.0, 100);
        assert!(cl && e > 900.0 && lo == hi);
        let mut x = Wdl::default();
        for s in [1.0, 0.5, 0.0, 1.0] {
            x.add(s);
        }
        assert_eq!((x.w, x.d, x.l), (2, 1, 1));
        assert!((x.score() - 0.625).abs() < 1e-12);
    }

    #[test]
    fn bradley_terry_recovers_ratings() {
        // Expected points from true ratings 0, 200, 400 with 1000 games each.
        let r = [0.0, 200.0, 400.0];
        let n = 3;
        let mut p = vec![vec![0.0; n]; n];
        let mut g = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    g[i][j] = 1000.0;
                    p[i][j] = 1000.0 / (1.0 + 10f64.powf((r[j] - r[i]) / 400.0));
                }
            }
        }
        let e = bradley_terry(&p, &g, 0.0);
        for i in 0..n {
            assert!(((e[i] - e[0]) - r[i]).abs() < 1e-6, "{e:?}");
        }
        // Perfect scores stay finite with the prior.
        let p = vec![vec![0.0, 0.0], vec![10.0, 0.0]];
        let g = vec![vec![0.0, 10.0], vec![10.0, 0.0]];
        let e = bradley_terry(&p, &g, 1.0);
        assert!(e.iter().all(|x| x.is_finite()) && e[1] > e[0] + 300.0);
    }
}
