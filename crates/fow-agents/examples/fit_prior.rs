//! Offline maximum-likelihood fit of the belief's opponent move model.
//!
//! ```text
//! cargo run --release -p fow-agents --example fit_prior -- \
//!     [--reg X] [--seed S] [--belief-games N] [--out runs/fow_agents/fit_prior.json]
//! ```
//!
//! 1. **Data.** Plays engine-vs-engine games through the referee (a mix of
//!    guardian / greedy / search / random pairings, colour-balanced) and
//!    records every decision: the feature vectors
//!    ([`SoftmaxPrior::features`]) of all legal moves in the **true**
//!    position and the move played. Using the true position is fine here:
//!    this is offline training of the opponent model, not play. Games are
//!    split 80/20 (by game) into train / held-out test.
//! 2. **Model.** π(m) = (1-ε)·softmax(w·f(m) / T) + ε/n — the
//!    [`SoftmaxPrior`] of fow-belief. Fitted by L-BFGS (hand-written, with
//!    Armijo backtracking) on the mean negative log-likelihood plus an L2
//!    penalty on w:
//!    * `hand+T,ε`: the hand-set weights with fitted temperature and ε;
//!    * `fitted`: all 11 weights and ε (T = 1, the scale is in w).
//! 3. **Report.** Held-out mean log-loss per decision (nats) for uniform,
//!    hand-set, hand+T,ε and fitted, overall and per mover engine.
//! 4. **Belief check.** Plays fresh games and tracks, for both players, one
//!    belief per prior (uniform / hand-set / fitted), reporting the mean
//!    log-probability of the true state (evaluation only, like
//!    fow-belief's `belief_eval`), its survival rate and |P|.
//!
//! Prints the fitted constants for `src/presets.rs`.

use std::time::Instant;

use fow_agents::make_agent;
use fow_belief::{
    eval as beval, Belief, BeliefConfig, FeatureWeights, PriorConfig, PriorKind, SoftmaxPrior,
    FEATURE_NAMES, NUM_FEATURES,
};
use fow_core::{Color, Game, Move, Position};
use fow_engine::mix_seed;
use rayon::prelude::*;

const NF: usize = NUM_FEATURES;

/// One opponent decision.
struct Decision {
    /// Offset into the feature array (in moves).
    start: usize,
    n: usize,
    chosen: usize,
    mover: usize,
    game: usize,
}

#[derive(Default)]
struct Data {
    feats: Vec<f32>,
    decs: Vec<Decision>,
}

/// Pairings used for the fit: (white spec, black spec, games). Both colour
/// assignments are played.
const PAIRINGS: &[(&str, &str, usize)] = &[
    ("guardian", "guardian", 120),
    ("guardian", "greedy", 120),
    ("greedy", "greedy", 40),
    ("search:worlds=16,depth=2", "guardian", 100),
    ("search:worlds=16,depth=2", "greedy", 60),
    ("search:worlds=16,depth=2", "search:worlds=16,depth=2", 40),
    ("search", "guardian", 24),
    ("random", "guardian", 24),
];

/// Engine label of a spec (for the per-mover breakdown).
fn mover_label(spec: &str) -> &'static str {
    if spec.starts_with("search") {
        "search"
    } else if spec.starts_with("guardian") {
        "guardian"
    } else if spec.starts_with("greedy") {
        "greedy"
    } else {
        "random"
    }
}

const MOVERS: [&str; 4] = ["guardian", "greedy", "search", "random"];

/// Plays one game and returns (position, legal moves, chosen index, mover
/// label index) for every decision.
fn play(
    white: &str,
    black: &str,
    seed: u64,
    max_plies: u32,
) -> Vec<(Position, Vec<Move>, usize, usize)> {
    let specs = [white, black];
    let mut agents = [make_agent(white).unwrap(), make_agent(black).unwrap()];
    let mut game = Game::new().with_max_plies(max_plies);
    for c in Color::ALL {
        agents[c.index()].new_game(c, mix_seed(seed, c.index() as u64));
        agents[c.index()].observe(&game.observation(c));
    }
    let limits = fow_engine::Limits::NONE;
    let mut out = Vec::new();
    while !game.is_over() {
        let c = game.side_to_move();
        let m = agents[c.index()].choose_move(&limits);
        let pos = game.position().clone();
        let moves = pos.legal_moves().to_vec();
        let chosen = moves.iter().position(|&x| x == m).expect("legal");
        let label = MOVERS
            .iter()
            .position(|&l| l == mover_label(specs[c.index()]))
            .unwrap();
        out.push((pos, moves, chosen, label));
        game.push(m).unwrap();
        for c in Color::ALL {
            agents[c.index()].observe(&game.observation(c));
        }
    }
    out
}

fn generate(seed: u64) -> Data {
    let mut jobs: Vec<(String, String, u64)> = Vec::new();
    for (k, &(a, b, n)) in PAIRINGS.iter().enumerate() {
        for g in 0..n {
            let s = mix_seed(mix_seed(seed, k as u64), g as u64);
            let (w, bl) = if g % 2 == 0 { (a, b) } else { (b, a) };
            jobs.push((w.to_string(), bl.to_string(), s));
        }
    }
    let games: Vec<_> = jobs
        .par_iter()
        .map(|(w, b, s)| play(w, b, *s, 300))
        .collect();
    let mut d = Data::default();
    for (gi, g) in games.into_iter().enumerate() {
        for (pos, moves, chosen, mover) in g {
            let f = SoftmaxPrior::features(&pos, &moves);
            let start = d.feats.len() / NF;
            for v in &f {
                d.feats.extend(v.iter().map(|&x| x as f32));
            }
            d.decs.push(Decision {
                start,
                n: moves.len(),
                chosen,
                mover,
                game: gi,
            });
        }
    }
    d
}

/// Model parameters.
#[derive(Clone, Copy, Debug)]
enum Model {
    /// Hand-set weights, fitted log T and logit ε: params [log_t, u].
    HandTemp,
    /// All weights + logit ε (T = 1): params [w0..w10, u].
    Full,
}

fn sigmoid(u: f64) -> f64 {
    1.0 / (1.0 + (-u).exp())
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Weights, temperature and ε of a parameter vector.
fn unpack(model: Model, th: &[f64]) -> ([f64; NF], f64, f64) {
    match model {
        Model::HandTemp => (
            FeatureWeights::default().to_array(),
            th[0].exp(),
            sigmoid(th[1]),
        ),
        Model::Full => {
            let mut w = [0.0; NF];
            w.copy_from_slice(&th[..NF]);
            (w, 1.0, sigmoid(th[NF]))
        }
    }
}

/// Mean log-likelihood and its gradient over the selected decisions.
fn loglik(model: Model, th: &[f64], d: &Data, sel: &[usize]) -> (f64, Vec<f64>) {
    let (w, t, eps) = unpack(model, th);
    let np = th.len();
    const CH: usize = 2048;
    let parts: Vec<(f64, Vec<f64>)> = sel
        .par_chunks(CH)
        .map(|chunk| {
            let mut ll = 0.0;
            let mut g = vec![0.0; np];
            let mut s = Vec::new();
            for &di in chunk {
                let dec = &d.decs[di];
                let n = dec.n;
                s.clear();
                let mut max = f64::NEG_INFINITY;
                for j in 0..n {
                    let f = &d.feats[(dec.start + j) * NF..(dec.start + j + 1) * NF];
                    let v: f64 = w.iter().zip(f).map(|(a, &b)| a * b as f64).sum::<f64>() / t;
                    max = max.max(v);
                    s.push(v);
                }
                let mut z = 0.0;
                let q: Vec<f64> = s
                    .iter()
                    .map(|&v| {
                        let e = (v - max).exp();
                        z += e;
                        e
                    })
                    .collect();
                let qc = q[dec.chosen] / z;
                let pc = (1.0 - eps) * qc + eps / n as f64;
                ll += pc.ln();
                // d log pc / d s_j = (1-eps) qc (delta_jc - q_j) / pc
                let a = (1.0 - eps) * qc / pc;
                match model {
                    Model::Full => {
                        for (j, &qj) in q.iter().enumerate() {
                            let coef = a * ((j == dec.chosen) as u8 as f64 - qj / z);
                            if coef == 0.0 {
                                continue;
                            }
                            let f = &d.feats[(dec.start + j) * NF..(dec.start + j + 1) * NF];
                            for k in 0..NF {
                                g[k] += coef * f[k] as f64;
                            }
                        }
                        g[NF] += (1.0 / n as f64 - qc) / pc * eps * (1.0 - eps);
                    }
                    Model::HandTemp => {
                        // s_j = w.f_j / T; ds_j/dlogT = -s_j.
                        let mean_s: f64 = (0..n).map(|j| q[j] / z * s[j]).sum();
                        g[0] += a * (-(s[dec.chosen]) + mean_s);
                        g[1] += (1.0 / n as f64 - qc) / pc * eps * (1.0 - eps);
                    }
                }
            }
            (ll, g)
        })
        .collect();
    let mut ll = 0.0;
    let mut g = vec![0.0; np];
    for (l, gg) in parts {
        ll += l;
        for (a, b) in g.iter_mut().zip(gg) {
            *a += b;
        }
    }
    let n = sel.len().max(1) as f64;
    (ll / n, g.into_iter().map(|x| x / n).collect())
}

/// Objective to minimise: −mean log-likelihood + reg/2·|w|².
fn objective(model: Model, th: &[f64], d: &Data, sel: &[usize], reg: f64) -> (f64, Vec<f64>) {
    let (ll, g) = loglik(model, th, d, sel);
    let mut f = -ll;
    let mut grad: Vec<f64> = g.iter().map(|x| -x).collect();
    if let Model::Full = model {
        for k in 0..NF {
            f += 0.5 * reg * th[k] * th[k];
            grad[k] += reg * th[k];
        }
    }
    (f, grad)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// L-BFGS with Armijo backtracking.
fn lbfgs(
    model: Model,
    mut x: Vec<f64>,
    d: &Data,
    sel: &[usize],
    reg: f64,
    iters: usize,
) -> (Vec<f64>, f64) {
    let m = 10;
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let (mut f, mut g) = objective(model, &x, d, sel, reg);
    for it in 0..iters {
        // Two-loop recursion.
        let mut q = g.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            alpha[i] = rho * dot(&s_hist[i], &q);
            for (qj, yj) in q.iter_mut().zip(&y_hist[i]) {
                *qj -= alpha[i] * yj;
            }
        }
        let gamma = if k > 0 {
            dot(&s_hist[k - 1], &y_hist[k - 1]) / dot(&y_hist[k - 1], &y_hist[k - 1])
        } else {
            1.0 / dot(&g, &g).sqrt().max(1e-12)
        };
        for qj in q.iter_mut() {
            *qj *= gamma;
        }
        for i in 0..k {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            let beta = rho * dot(&y_hist[i], &q);
            for (qj, sj) in q.iter_mut().zip(&s_hist[i]) {
                *qj += (alpha[i] - beta) * sj;
            }
        }
        let dir: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut slope = dot(&dir, &g);
        let dir = if slope >= 0.0 {
            // Not a descent direction: reset to steepest descent.
            s_hist.clear();
            y_hist.clear();
            let d: Vec<f64> = g.iter().map(|v| -v).collect();
            slope = dot(&d, &g);
            d
        } else {
            dir
        };
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let xn: Vec<f64> = x.iter().zip(&dir).map(|(a, b)| a + step * b).collect();
            let (fnew, gnew) = objective(model, &xn, d, sel, reg);
            if fnew.is_finite() && fnew <= f + 1e-4 * step * slope {
                accepted = Some((xn, fnew, gnew));
                break;
            }
            step *= 0.5;
        }
        let Some((xn, fnew, gnew)) = accepted else {
            break;
        };
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gnew.iter().zip(&g).map(|(a, b)| a - b).collect();
        if dot(&s, &y) > 1e-12 {
            s_hist.push(s);
            y_hist.push(y);
            if s_hist.len() > m {
                s_hist.remove(0);
                y_hist.remove(0);
            }
        }
        let improvement = f - fnew;
        x = xn;
        f = fnew;
        g = gnew;
        let gn = dot(&g, &g).sqrt();
        if it % 10 == 0 {
            eprintln!("  iter {it:>3}: objective {f:.6}, |grad| {gn:.2e}");
        }
        if gn < 1e-7 || improvement.abs() < 1e-10 {
            break;
        }
    }
    (x, f)
}

/// Mean log-loss (nats) of a prior config over the selected decisions.
fn logloss(cfg: &PriorConfig, d: &Data, sel: &[usize]) -> f64 {
    let model = Model::Full;
    let mut th = vec![0.0; NF + 1];
    let scaled: Vec<f64> = cfg
        .weights
        .to_array()
        .iter()
        .map(|w| w / cfg.temperature)
        .collect();
    th[..NF].copy_from_slice(&scaled);
    th[NF] = logit(cfg.epsilon.clamp(1e-12, 1.0 - 1e-12));
    -loglik(model, &th, d, sel).0
}

fn uniform_logloss(d: &Data, sel: &[usize]) -> f64 {
    sel.iter().map(|&i| (d.decs[i].n as f64).ln()).sum::<f64>() / sel.len().max(1) as f64
}

/// Mean log-loss and 95% CI half-width, by game (games are the
/// independent units).
fn per_game_stats(cfg: Option<&PriorConfig>, d: &Data, sel: &[usize]) -> (f64, f64) {
    use std::collections::BTreeMap;
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &i in sel {
        by.entry(d.decs[i].game).or_default().push(i);
    }
    // Per-decision losses, then a cluster-robust (by game) standard error.
    let mut total = 0.0;
    let mut n = 0usize;
    let mut sums = Vec::new();
    for idx in by.values() {
        let l = match cfg {
            Some(c) => logloss(c, d, idx),
            None => uniform_logloss(d, idx),
        };
        sums.push((l * idx.len() as f64, idx.len()));
        total += l * idx.len() as f64;
        n += idx.len();
    }
    let mean = total / n.max(1) as f64;
    let g = sums.len() as f64;
    let var: f64 = sums
        .iter()
        .map(|&(s, k)| (s - mean * k as f64).powi(2))
        .sum::<f64>()
        / (g - 1.0).max(1.0);
    let se = (var * g).sqrt() / n as f64;
    (mean, 1.96 * se)
}

/// Belief-quality check with each prior.
fn belief_check(priors: &[(&str, PriorConfig)], games: usize, seed: u64) -> Vec<String> {
    let pairs = [
        ("guardian", "guardian"),
        ("search:worlds=16,depth=2", "guardian"),
        ("guardian", "search:worlds=16,depth=2"),
        ("greedy", "guardian"),
    ];
    let np = priors.len();
    struct Acc {
        // per prior: sum lp over samples where all priors contain the truth
        lp: Vec<f64>,
        contained: Vec<usize>,
        len: Vec<f64>,
        common: usize,
        samples: usize,
        exact: usize,
    }
    let results: Vec<Acc> = (0..games)
        .into_par_iter()
        .map(|g| {
            let (w, b) = pairs[g % pairs.len()];
            let s = mix_seed(seed ^ 0xBE1E, g as u64);
            let mut agents = [make_agent(w).unwrap(), make_agent(b).unwrap()];
            let mut game = Game::new().with_max_plies(300);
            let mut beliefs: Vec<Belief> = Vec::new();
            for c in Color::ALL {
                for (_, p) in priors {
                    let cfg = BeliefConfig {
                        max_states: 200_000,
                        seed: mix_seed(s, c.index() as u64),
                        prior: *p,
                        ..BeliefConfig::default()
                    };
                    beliefs.push(Belief::new(c, cfg));
                }
            }
            for c in Color::ALL {
                agents[c.index()].new_game(c, mix_seed(s, 10 + c.index() as u64));
                agents[c.index()].observe(&game.observation(c));
            }
            for bl in beliefs.iter_mut() {
                bl.update(&game.observation(bl.me()));
            }
            let mut acc = Acc {
                lp: vec![0.0; np],
                contained: vec![0; np],
                len: vec![0.0; np],
                common: 0,
                samples: 0,
                exact: 0,
            };
            while !game.is_over() {
                let c = game.side_to_move();
                let m = agents[c.index()].choose_move(&fow_engine::Limits::NONE);
                game.push(m).unwrap();
                for c in Color::ALL {
                    agents[c.index()].observe(&game.observation(c));
                }
                if game.is_over() {
                    break;
                }
                for c in Color::ALL {
                    let obs = game.observation(c);
                    let bs = &mut beliefs[c.index() * np..(c.index() + 1) * np];
                    for bl in bs.iter_mut() {
                        bl.update(&obs);
                    }
                    let truth = game.position();
                    let lps: Vec<Option<f64>> =
                        bs.iter().map(|bl| beval::log_prob(bl, truth)).collect();
                    acc.samples += 1;
                    if bs.iter().all(|bl| bl.is_exact()) {
                        acc.exact += 1;
                    }
                    for (k, lp) in lps.iter().enumerate() {
                        if lp.is_some() {
                            acc.contained[k] += 1;
                        }
                        acc.len[k] += bs[k].len() as f64;
                    }
                    if lps.iter().all(|x| x.is_some()) {
                        acc.common += 1;
                        for (k, lp) in lps.iter().enumerate() {
                            acc.lp[k] += lp.unwrap();
                        }
                    }
                }
            }
            acc
        })
        .collect();
    let mut tot_lp = vec![0.0; np];
    let mut tot_c = vec![0usize; np];
    let mut tot_len = vec![0.0; np];
    let (mut common, mut samples, mut exact) = (0usize, 0usize, 0usize);
    let mut per_game_diff: Vec<Vec<f64>> = vec![Vec::new(); np];
    for a in &results {
        for k in 0..np {
            tot_lp[k] += a.lp[k];
            tot_c[k] += a.contained[k];
            tot_len[k] += a.len[k];
            if a.common > 0 {
                per_game_diff[k].push((a.lp[k] - a.lp[0]) / a.common as f64);
            }
        }
        common += a.common;
        samples += a.samples;
        exact += a.exact;
    }
    let mut lines = vec![format!(
        "belief check: {games} games, {samples} belief samples ({:.1}% exact for all priors), \
         {common} with the truth in P under every prior",
        100.0 * exact as f64 / samples.max(1) as f64
    )];
    lines.push(format!(
        "  {:<10} {:>14} {:>22} {:>10} {:>10}",
        "prior", "mean ln p(true)", "vs uniform (per game)", "survival", "mean |P|"
    ));
    for k in 0..np {
        let diffs = &per_game_diff[k];
        let m = diffs.iter().sum::<f64>() / diffs.len().max(1) as f64;
        let sd = (diffs.iter().map(|x| (x - m).powi(2)).sum::<f64>()
            / (diffs.len().max(2) - 1) as f64)
            .sqrt();
        lines.push(format!(
            "  {:<10} {:>14.3} {:>+14.3} ± {:<6.3} {:>9.2}% {:>10.0}",
            priors[k].0,
            tot_lp[k] / common.max(1) as f64,
            m,
            1.96 * sd / (diffs.len().max(1) as f64).sqrt(),
            100.0 * tot_c[k] as f64 / samples.max(1) as f64,
            tot_len[k] / samples.max(1) as f64
        ));
    }
    lines
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seed = 2026u64;
    let mut reg = 1e-3;
    let mut belief_games = 80usize;
    let mut out = Some("runs/fow_agents/fit_prior.json".to_string());
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--seed" => seed = v.parse().expect("--seed S"),
            "--reg" => reg = v.parse().expect("--reg X"),
            "--belief-games" => belief_games = v.parse().expect("--belief-games N"),
            "--out" => out = if v == "-" { None } else { Some(v) },
            _ => panic!("unknown argument {}", args[i]),
        }
        i += 2;
    }
    let t0 = Instant::now();
    eprintln!("generating games...");
    let data = generate(seed);
    let ngames = data.decs.iter().map(|d| d.game).max().unwrap_or(0) + 1;
    let train: Vec<usize> = (0..data.decs.len())
        .filter(|&i| !data.decs[i].game.is_multiple_of(5))
        .collect();
    let test: Vec<usize> = (0..data.decs.len())
        .filter(|&i| data.decs[i].game.is_multiple_of(5))
        .collect();
    println!(
        "data: {ngames} games, {} decisions ({} train / {} test), mean {:.1} legal moves; {:.1} s",
        data.decs.len(),
        train.len(),
        test.len(),
        data.decs.iter().map(|d| d.n as f64).sum::<f64>() / data.decs.len() as f64,
        t0.elapsed().as_secs_f64()
    );

    let hand = PriorConfig::default();
    eprintln!("fitting hand-set weights + T, eps ...");
    let (th_t, _) = lbfgs(
        Model::HandTemp,
        vec![0.0, logit(0.04)],
        &data,
        &train,
        reg,
        200,
    );
    let (_, t_fit, eps_t) = unpack(Model::HandTemp, &th_t);
    let hand_t = PriorConfig {
        temperature: t_fit,
        epsilon: eps_t,
        ..hand
    };
    eprintln!("fitting all weights + eps ...");
    let mut th0 = FeatureWeights::default().to_array().to_vec();
    th0.push(logit(0.04));
    let (th_f, _) = lbfgs(Model::Full, th0, &data, &train, reg, 500);
    let (w_fit, _, eps_fit) = unpack(Model::Full, &th_f);
    let fitted = PriorConfig {
        kind: PriorKind::Softmax,
        temperature: 1.0,
        epsilon: eps_fit,
        weights: FeatureWeights::from_array(w_fit),
        ..PriorConfig::default()
    };

    println!("\nfitted hand+T,eps: T = {t_fit:.4}, eps = {eps_t:.5}");
    println!("fitted (T = 1): eps = {eps_fit:.5}");
    println!("  {:<16} {:>9} {:>9}", "feature", "hand-set", "fitted");
    let hw = FeatureWeights::default().to_array();
    for k in 0..NF {
        println!(
            "  {:<16} {:>9.3} {:>9.3}",
            FEATURE_NAMES[k], hw[k], w_fit[k]
        );
    }

    let models: Vec<(&str, Option<PriorConfig>)> = vec![
        ("uniform", None),
        ("hand-set", Some(hand)),
        ("hand+T,eps", Some(hand_t)),
        ("fitted", Some(fitted)),
    ];
    println!("\nmean move log-loss (nats/decision; lower is better; 95% CI clustered by game)");
    println!("  {:<12} {:>10} {:>18}", "model", "train", "held-out test");
    let mut json_models = Vec::new();
    for (name, cfg) in &models {
        let tr = match cfg {
            Some(c) => logloss(c, &data, &train),
            None => uniform_logloss(&data, &train),
        };
        let (te, ci) = per_game_stats(cfg.as_ref(), &data, &test);
        println!("  {name:<12} {tr:>10.4} {te:>10.4} ± {ci:.4}");
        json_models.push(format!(
            "{{\"model\": \"{name}\", \"train\": {tr:.5}, \"test\": {te:.5}, \"test_ci95\": {ci:.5}}}"
        ));
    }
    println!("\nheld-out log-loss by mover engine");
    print!("  {:<10} {:>7}", "mover", "n");
    for (name, _) in &models {
        print!(" {name:>11}");
    }
    println!();
    for (mi, mname) in MOVERS.iter().enumerate() {
        let sel: Vec<usize> = test
            .iter()
            .copied()
            .filter(|&i| data.decs[i].mover == mi)
            .collect();
        if sel.is_empty() {
            continue;
        }
        print!("  {mname:<10} {:>7}", sel.len());
        for (_, cfg) in &models {
            let l = match cfg {
                Some(c) => logloss(c, &data, &sel),
                None => uniform_logloss(&data, &sel),
            };
            print!(" {l:>11.4}");
        }
        println!();
    }

    println!("\n// ---- paste into crates/fow-agents/src/presets.rs ----");
    println!(
        "pub const FITTED_WEIGHTS: [f64; fow_belief::NUM_FEATURES] = [{}];",
        w_fit
            .iter()
            .map(|w| format!("{w:.4}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("pub const FITTED_EPSILON: f64 = {eps_fit:.5};");

    let mut belief_lines = Vec::new();
    if belief_games > 0 {
        eprintln!("belief check...");
        let tb = Instant::now();
        let priors = [
            ("uniform", PriorConfig::uniform()),
            ("hand-set", hand),
            ("hand+T,eps", hand_t),
            ("fitted", fitted),
        ];
        belief_lines = belief_check(&priors, belief_games, seed);
        println!();
        for l in &belief_lines {
            println!("{l}");
        }
        println!("  ({:.1} s)", tb.elapsed().as_secs_f64());
    }
    if let Some(path) = out {
        let j = format!(
            "{{\n  \"games\": {ngames},\n  \"decisions\": {},\n  \"train\": {},\n  \"test\": {},\n  \
             \"reg\": {reg},\n  \"hand_t\": {{\"temperature\": {t_fit:.6}, \"epsilon\": {eps_t:.6}}},\n  \
             \"fitted\": {{\"epsilon\": {eps_fit:.6}, \"weights\": {{{}}}}},\n  \"logloss\": [{}],\n  \
             \"belief_check\": [{}]\n}}\n",
            data.decs.len(),
            train.len(),
            test.len(),
            FEATURE_NAMES
                .iter()
                .zip(w_fit)
                .map(|(n, w)| format!("\"{n}\": {w:.6}"))
                .collect::<Vec<_>>()
                .join(", "),
            json_models.join(", "),
            belief_lines
                .iter()
                .map(|l| format!("{:?}", l))
                .collect::<Vec<_>>()
                .join(", ")
        );
        std::fs::write(&path, j).expect("write output");
        println!("wrote {path}");
    }
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}
