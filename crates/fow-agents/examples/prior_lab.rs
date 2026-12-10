//! Opponent-model lab: fit the belief's move prior on recorded games and
//! measure belief calibration on a fixed corpus (offline; evaluation and
//! training only — the referee's true positions are used here, never by a
//! playing agent).
//!
//! ```text
//! # fit (conditional logit, L-BFGS) on human + engine games, held-out by game
//! cargo run --release -p fow-agents --example prior_lab -- fit \
//!     --human runs/human/chesscom_fow.jsonl --arena a.json --arena b.json \
//!     [--train mix|engine|human] [--human-weight W] [--reg X] [--threads T] \
//!     [--cross]
//!
//! # calibration of beliefs with several priors on identical observation streams
//! cargo run --release -p fow-agents --example prior_lab -- calib \
//!     --arena a.json [--arena b.json ...] --priors fitted,rich [--threads T] \
//!     [--max-games N] [--coef FILE]
//! ```
//!
//! **fit.** Every game is replayed through the referee. Each decision gives
//! the [`RichPrior::features`] of all legal moves of the true position and
//! the move played (the first 11 features are [`SoftmaxPrior`]'s). Games
//! are split 80/20 by game (every 5th game held out). Models:
//! `fitted` (the current preset, not refit), `refit11` (the 11 old features
//! refit), `rich` (all [`NUM_RICH`] features), each with a fitted uniform
//! floor ε; the objective is the (source-weighted) mean negative
//! log-likelihood + L2/2·|w|². Held-out log-loss is reported per mover
//! (human, and each engine family of the arena files) with a 95% CI
//! clustered by game. `--cross` also fits one rich model per mover family
//! (the components of `prior=adapt`). The fitted coefficients are printed
//! for `src/presets.rs`, and as `coef line` rows that `calib --coef FILE`
//! accepts as prior names. Human records carry no player names; nothing of them
//! is written out except aggregate numbers.
//!
//! **calib.** Replays arena games; for both players, beliefs with the
//! E5 belief settings (`search` defaults) and each prior are fed the same
//! observations. At every decision of the tracked player: whether the
//! truth is in P, ln w(true), and for the move actually played the exact
//! P_kc over P (posterior probability that our king is capturable right
//! after it) against the truth. Reports Σ P_kc vs the number of events,
//! the Brier and log score of P_kc, and ln w(true), with paired per-game
//! differences against the first prior. Two choice-free checks do not
//! depend on the move the player chose (which favours moves the belief
//! thinks safe): the probability that our king is attacked before our
//! move, and P_kc of every legal move, each against the truth.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fow_agents::common::{belief_seed, king_capturable, sample_worlds, PriorChoice};
use fow_agents::kingsafe::KingTest;
use fow_agents::search::SearchConfig;
use fow_belief::{
    eval as beval, Belief, PriorConfig, RichPrior, NUM_FEATURES, NUM_RICH, RICH_NAMES,
};
use fow_core::{Color, Game, Move};
use fow_engine::{mix_seed, EngineConfig};

const NF: usize = NUM_RICH;

// ------------------------------------------------------------------ JSON

/// Minimal JSON value (enough for arena output and the human JSONL).
#[derive(Debug, Clone)]
enum J {
    Null,
    Bool,
    Num,
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[J]> {
        match self {
            J::Arr(v) => Some(v),
            _ => None,
        }
    }
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn value(&mut self) -> Result<J, String> {
        self.ws();
        let c = *self.s.get(self.i).ok_or("unexpected end")?;
        match c {
            b'{' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = match self.value()? {
                        J::Str(s) => s,
                        _ => return Err("object key".into()),
                    };
                    self.ws();
                    if self.s[self.i] != b':' {
                        return Err("expected :".into());
                    }
                    self.i += 1;
                    let x = self.value()?;
                    v.push((k, x));
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Ok(J::Obj(v))
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    v.push(self.value()?);
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Ok(J::Arr(v))
            }
            b'"' => {
                self.i += 1;
                let mut out = String::new();
                while self.s[self.i] != b'"' {
                    if self.s[self.i] == b'\\' {
                        self.i += 1;
                        let e = self.s[self.i];
                        out.push(match e {
                            b'n' => '\n',
                            b't' => '\t',
                            b'u' => {
                                self.i += 4;
                                '?'
                            }
                            x => x as char,
                        });
                        self.i += 1;
                    } else {
                        let start = self.i;
                        while self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                            self.i += 1;
                        }
                        out.push_str(std::str::from_utf8(&self.s[start..self.i]).unwrap());
                    }
                }
                self.i += 1;
                Ok(J::Str(out))
            }
            b't' => {
                self.i += 4;
                Ok(J::Bool)
            }
            b'f' => {
                self.i += 5;
                Ok(J::Bool)
            }
            b'n' => {
                self.i += 4;
                Ok(J::Null)
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(
                        self.s[self.i],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[start..self.i]).unwrap();
                t.parse::<f64>()
                    .map(|_| J::Num)
                    .map_err(|e| format!("number {t:?}: {e}"))
            }
        }
    }
}

fn parse_json(s: &str) -> Result<J, String> {
    P {
        s: s.as_bytes(),
        i: 0,
    }
    .value()
}

// ----------------------------------------------------------------- games

/// A recorded game: UCI moves from the start and the mover label of each
/// colour (`human`, or the engine family of an arena spec).
struct Rec {
    moves: Vec<Move>,
    label: [String; 2],
}

fn family(spec: &str) -> String {
    let name: String = spec
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect();
    name
}

fn parse_moves(a: &[J]) -> Vec<Move> {
    a.iter()
        .map(|m| Move::from_uci(m.as_str().expect("uci string")).expect("uci move"))
        .collect()
}

fn load_human(path: &str, max: usize) -> Vec<Rec> {
    let text = std::fs::read_to_string(path).expect("read human games");
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let j = parse_json(line).expect("human game json");
        let moves = parse_moves(j.get("moves").and_then(J::as_arr).expect("moves"));
        out.push(Rec {
            moves,
            label: ["human".into(), "human".into()],
        });
        if out.len() >= max {
            break;
        }
    }
    out
}

fn load_arena(path: &str) -> Vec<Rec> {
    let text = std::fs::read_to_string(path).expect("read arena json");
    let j = parse_json(&text).expect("arena json");
    let a = j.get("a").and_then(J::as_str).expect("a").to_string();
    let b = j.get("b").and_then(J::as_str).expect("b").to_string();
    let mut out = Vec::new();
    for g in j.get("games").and_then(J::as_arr).expect("games") {
        let moves = parse_moves(g.get("moves").and_then(J::as_arr).expect("moves"));
        let white_is_a = g.get("white").and_then(J::as_str) == Some("A");
        let (w, bl) = if white_is_a { (&a, &b) } else { (&b, &a) };
        out.push(Rec {
            moves,
            label: [family(w), family(bl)],
        });
    }
    out
}

// ------------------------------------------------------------------- fit

struct Decision {
    start: usize,
    n: usize,
    chosen: usize,
    label: usize,
    game: usize,
}

#[derive(Default)]
struct Data {
    feats: Vec<f32>,
    decs: Vec<Decision>,
    labels: Vec<String>,
}

fn build_data(games: &[Rec], threads: usize) -> Data {
    let mut labels: Vec<String> = Vec::new();
    for g in games {
        for l in &g.label {
            if !labels.contains(l) {
                labels.push(l.clone());
            }
        }
    }
    labels.sort();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    use rayon::prelude::*;
    let per_game: Vec<GameFeatures> = pool.install(|| {
        games
            .par_iter()
            .map(|g| {
                let mut game = Game::new().with_max_plies(100_000);
                let mut feats = Vec::new();
                let mut decs = Vec::new();
                for &m in &g.moves {
                    if game.is_over() {
                        break;
                    }
                    let pos = game.position();
                    let c = pos.side_to_move();
                    let moves = pos.legal_moves().to_vec();
                    let Some(chosen) = moves.iter().position(|&x| x == m) else {
                        panic!("illegal recorded move {m}");
                    };
                    let f = RichPrior::features(pos, &moves);
                    for v in &f {
                        feats.extend(v.iter().map(|&x| x as f32));
                    }
                    let label = labels
                        .iter()
                        .position(|l| *l == g.label[c.index()])
                        .unwrap();
                    decs.push((moves.len(), chosen, label));
                    game.push(m).unwrap();
                }
                (feats, decs)
            })
            .collect()
    });
    let mut d = Data {
        labels,
        ..Data::default()
    };
    for (gi, (f, decs)) in per_game.into_iter().enumerate() {
        let mut start = d.feats.len() / NF;
        d.feats.extend_from_slice(&f);
        for (n, chosen, label) in decs {
            d.decs.push(Decision {
                start,
                n,
                chosen,
                label,
                game: gi,
            });
            start += n;
        }
    }
    d
}

fn sigmoid(u: f64) -> f64 {
    1.0 / (1.0 + (-u).exp())
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Parameters: w[0..NF] (masked entries stay 0), then logit ε.
/// Returns (weighted mean log-lik, gradient) over `sel` with per-decision
/// weights `wt`.
fn loglik(th: &[f64], mask: &[bool; NF], d: &Data, sel: &[(usize, f64)]) -> (f64, Vec<f64>) {
    use rayon::prelude::*;
    let eps = sigmoid(th[NF]);
    let w: Vec<f64> = (0..NF).map(|k| if mask[k] { th[k] } else { 0.0 }).collect();
    let parts: Vec<(f64, f64, Vec<f64>)> = sel
        .par_chunks(4096)
        .map(|chunk| {
            let mut ll = 0.0;
            let mut tw = 0.0;
            let mut g = vec![0.0; NF + 1];
            let mut s = Vec::new();
            for &(di, wt) in chunk {
                let dec = &d.decs[di];
                let n = dec.n;
                s.clear();
                let mut max = f64::NEG_INFINITY;
                for j in 0..n {
                    let f = &d.feats[(dec.start + j) * NF..(dec.start + j + 1) * NF];
                    let v: f64 = w.iter().zip(f).map(|(a, &b)| a * b as f64).sum();
                    max = max.max(v);
                    s.push(v);
                }
                let mut z = 0.0;
                for v in s.iter_mut() {
                    *v = (*v - max).exp();
                    z += *v;
                }
                let qc = s[dec.chosen] / z;
                let pc = (1.0 - eps) * qc + eps / n as f64;
                ll += wt * pc.ln();
                tw += wt;
                let a = wt * (1.0 - eps) * qc / pc;
                for (j, &e) in s.iter().enumerate() {
                    let coef = a * ((j == dec.chosen) as u8 as f64 - e / z);
                    if coef == 0.0 {
                        continue;
                    }
                    let f = &d.feats[(dec.start + j) * NF..(dec.start + j + 1) * NF];
                    for k in 0..NF {
                        g[k] += coef * f[k] as f64;
                    }
                }
                g[NF] += wt * (1.0 / n as f64 - qc) / pc * eps * (1.0 - eps);
            }
            (ll, tw, g)
        })
        .collect();
    let mut ll = 0.0;
    let mut tw = 0.0;
    let mut g = vec![0.0; NF + 1];
    for (l, t, gg) in parts {
        ll += l;
        tw += t;
        for (a, b) in g.iter_mut().zip(gg) {
            *a += b;
        }
    }
    let tw = tw.max(1e-300);
    for (k, x) in g.iter_mut().enumerate() {
        if k < NF && !mask[k] {
            *x = 0.0;
        } else {
            *x /= tw;
        }
    }
    (ll / tw, g)
}

fn objective(
    th: &[f64],
    mask: &[bool; NF],
    d: &Data,
    sel: &[(usize, f64)],
    reg: f64,
) -> (f64, Vec<f64>) {
    let (ll, g) = loglik(th, mask, d, sel);
    let mut f = -ll;
    let mut grad: Vec<f64> = g.iter().map(|x| -x).collect();
    for k in 0..NF {
        if mask[k] {
            f += 0.5 * reg * th[k] * th[k];
            grad[k] += reg * th[k];
        }
    }
    (f, grad)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// L-BFGS with Armijo backtracking (as in `fit_prior`).
fn lbfgs(
    mut x: Vec<f64>,
    mask: &[bool; NF],
    d: &Data,
    sel: &[(usize, f64)],
    reg: f64,
    iters: usize,
) -> Vec<f64> {
    let m = 10;
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let (mut f, mut g) = objective(&x, mask, d, sel, reg);
    for it in 0..iters {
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
        let mut dir: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut slope = dot(&dir, &g);
        if slope >= 0.0 {
            s_hist.clear();
            y_hist.clear();
            dir = g.iter().map(|v| -v).collect();
            slope = dot(&dir, &g);
        }
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let xn: Vec<f64> = x.iter().zip(&dir).map(|(a, b)| a + step * b).collect();
            let (fnew, gnew) = objective(&xn, mask, d, sel, reg);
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
        if it % 25 == 0 {
            eprintln!("  iter {it:>3}: objective {f:.6}, |grad| {gn:.2e}");
        }
        if gn < 1e-7 || improvement.abs() < 1e-10 {
            break;
        }
    }
    x
}

/// Parameter vector of a softmax / rich prior config (T folded into w).
fn params_of(cfg: &PriorConfig) -> (Vec<f64>, [bool; NF]) {
    let mut th = vec![0.0; NF + 1];
    let mut mask = [false; NF];
    match cfg.kind {
        fow_belief::PriorKind::Softmax => {
            for (k, w) in cfg.weights.to_array().iter().enumerate() {
                th[k] = w / cfg.temperature;
                mask[k] = true;
            }
        }
        fow_belief::PriorKind::Rich => {
            for k in 0..NF {
                th[k] = cfg.rich.0[k] / cfg.temperature;
                mask[k] = true;
            }
        }
        fow_belief::PriorKind::Uniform => {}
        fow_belief::PriorKind::Mixture => panic!("mixtures are not a single parameter vector"),
    }
    th[NF] = logit(cfg.epsilon.clamp(1e-9, 1.0 - 1e-9));
    (th, mask)
}

/// Mean log-loss with a 95% CI clustered by game.
fn clustered(th: &[f64], mask: &[bool; NF], d: &Data, sel: &[usize]) -> (f64, f64, usize) {
    let mut by: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    for &i in sel {
        by.entry(d.decs[i].game).or_default().push((i, 1.0));
    }
    let mut total = 0.0;
    let mut n = 0usize;
    let mut sums = Vec::new();
    for idx in by.values() {
        let l = -loglik(th, mask, d, idx).0;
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
    let se = (var * g).sqrt() / n.max(1) as f64;
    (mean, 1.96 * se, n)
}

fn uniform_loss(d: &Data, sel: &[usize]) -> f64 {
    sel.iter().map(|&i| (d.decs[i].n as f64).ln()).sum::<f64>() / sel.len().max(1) as f64
}

struct Args {
    human: Option<String>,
    human_max: usize,
    arena: Vec<String>,
    train: String,
    human_weight: f64,
    reg: f64,
    threads: usize,
    priors: Vec<String>,
    max_games: usize,
    coef: Vec<String>,
    /// Also fit one rich model per mover family and cross-evaluate.
    cross: bool,
}

fn parse_args(a: &[String]) -> Args {
    let mut r = Args {
        human: None,
        human_max: usize::MAX,
        arena: Vec::new(),
        train: "mix".into(),
        human_weight: 0.0,
        reg: 1e-3,
        threads: 2,
        priors: vec!["fitted".into()],
        max_games: usize::MAX,
        coef: Vec::new(),
        cross: false,
    };
    let mut i = 0;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_default();
        match a[i].as_str() {
            "--human" => r.human = Some(v),
            "--human-max" => r.human_max = v.parse().unwrap(),
            "--arena" => r.arena.push(v),
            "--train" => r.train = v,
            "--human-weight" => r.human_weight = v.parse().unwrap(),
            "--reg" => r.reg = v.parse().unwrap(),
            "--threads" => r.threads = v.parse().unwrap(),
            "--priors" => r.priors = v.split(',').map(|s| s.to_string()).collect(),
            "--max-games" => r.max_games = v.parse().unwrap(),
            "--coef" => r.coef.push(v),
            "--cross" => {
                r.cross = true;
                i += 1;
                continue;
            }
            x => panic!("unknown argument {x}"),
        }
        i += 2;
    }
    r
}

fn cmd_fit(args: &Args) {
    let t0 = Instant::now();
    let mut games: Vec<Rec> = Vec::new();
    if let Some(h) = &args.human {
        games.extend(load_human(h, args.human_max));
    }
    for a in &args.arena {
        games.extend(load_arena(a));
    }
    let data = build_data(&games, args.threads);
    drop(games);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .unwrap();
    let is_test = |i: usize| data.decs[i].game.is_multiple_of(5);
    let human = data.labels.iter().position(|l| l == "human");
    let all_test: Vec<usize> = (0..data.decs.len()).filter(|&i| is_test(i)).collect();
    // Training selection and per-decision weights.
    let n_h = (0..data.decs.len())
        .filter(|&i| !is_test(i) && Some(data.decs[i].label) == human)
        .count();
    let n_e = (0..data.decs.len())
        .filter(|&i| !is_test(i) && Some(data.decs[i].label) != human)
        .count();
    let hw = if args.human_weight > 0.0 {
        args.human_weight
    } else if n_h > 0 && n_e > 0 {
        // Equal total weight for the two sources.
        n_e as f64 / n_h as f64
    } else {
        1.0
    };
    let train: Vec<(usize, f64)> = (0..data.decs.len())
        .filter(|&i| !is_test(i))
        .filter_map(|i| {
            let h = Some(data.decs[i].label) == human;
            match args.train.as_str() {
                "human" if h => Some((i, 1.0)),
                "engine" if !h => Some((i, 1.0)),
                "mix" => Some((i, if h { hw } else { 1.0 })),
                _ => None,
            }
        })
        .collect();
    println!(
        "data: {} games, {} decisions (human {} / engine {} train decisions); labels {:?}; \
         train set {:?}: {} decisions, human weight {:.3}; {:.1} s",
        data.decs.iter().map(|d| d.game).max().map_or(0, |g| g + 1),
        data.decs.len(),
        n_h,
        n_e,
        data.labels,
        args.train,
        train.len(),
        if args.train == "mix" { hw } else { 1.0 },
        t0.elapsed().as_secs_f64()
    );
    let fitted = fow_agents::presets::fitted();
    let (th_fitted, mask_fitted) = params_of(&fitted);
    let mut mask11 = [false; NF];
    for m in mask11.iter_mut().take(NUM_FEATURES) {
        *m = true;
    }
    let mask_all = [true; NF];
    let (th_refit, th_rich) = pool.install(|| {
        eprintln!("fitting refit11 ...");
        let r11 = lbfgs(th_fitted.clone(), &mask11, &data, &train, args.reg, 400);
        eprintln!("fitting rich ...");
        let mut init = r11.clone();
        init[NF] = r11[NF];
        let rich = lbfgs(init, &mask_all, &data, &train, args.reg, 800);
        (r11, rich)
    });
    let mut models: Vec<(String, Vec<f64>, [bool; NF])> = vec![
        ("fitted".into(), th_fitted, mask_fitted),
        ("refit11".into(), th_refit.clone(), mask11),
        ("rich".into(), th_rich.clone(), mask_all),
    ];
    for path in &args.coef {
        for (name, cfg) in read_coef(path) {
            let (th, mask) = params_of(&cfg);
            models.push((name, th, mask));
        }
    }
    let mut cross_lines = Vec::new();
    if args.cross {
        for (li, l) in data.labels.iter().enumerate() {
            let sel: Vec<(usize, f64)> = (0..data.decs.len())
                .filter(|&i| !is_test(i) && data.decs[i].label == li)
                .map(|i| (i, 1.0))
                .collect();
            if sel.len() < 2000 {
                continue;
            }
            eprintln!("fitting rich on {l} only ({} decisions) ...", sel.len());
            let th = pool.install(|| lbfgs(th_rich.clone(), &mask_all, &data, &sel, args.reg, 800));
            cross_lines.push(format!(
                "rich-{l} {:.6} {}",
                sigmoid(th[NF]),
                th[..NF]
                    .iter()
                    .map(|x| format!("{x:.6}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
            models.push((format!("rich-{l}"), th, mask_all));
        }
    }
    println!("\nheld-out move log-loss (nats/decision, 95% CI clustered by game; uniform = ln n)");
    print!("  {:<10} {:>7} {:>8}", "mover", "n", "uniform");
    for (name, _, _) in &models {
        print!(" {name:>18}");
    }
    println!();
    let mut rows: Vec<(String, Vec<usize>)> = vec![("all".into(), all_test.clone())];
    for (li, l) in data.labels.iter().enumerate() {
        rows.push((
            l.clone(),
            all_test
                .iter()
                .copied()
                .filter(|&i| data.decs[i].label == li)
                .collect(),
        ));
    }
    if human.is_some() {
        rows.push((
            "engines".into(),
            all_test
                .iter()
                .copied()
                .filter(|&i| Some(data.decs[i].label) != human)
                .collect(),
        ));
    }
    pool.install(|| {
        for (name, sel) in &rows {
            if sel.is_empty() {
                continue;
            }
            print!(
                "  {name:<10} {:>7} {:>8.4}",
                sel.len(),
                uniform_loss(&data, sel)
            );
            for (_, th, mask) in &models {
                let (m, ci, _) = clustered(th, mask, &data, sel);
                print!(" {m:>9.4} ± {ci:<6.4}");
            }
            println!();
        }
    });
    let print_coef = |name: &str, th: &[f64], mask: &[bool; NF]| {
        println!(
            "\n{name}: eps = {:.5}\n  // {name}: [{}]",
            sigmoid(th[NF]),
            (0..NF)
                .filter(|&k| mask[k])
                .map(|k| format!("{:.4}", th[k]))
                .collect::<Vec<_>>()
                .join(", ")
        );
        for k in 0..NF {
            if mask[k] {
                println!("    {:<16} {:>9.4}", RICH_NAMES[k], th[k]);
            }
        }
    };
    print_coef("refit11", &th_refit, &mask11);
    print_coef("rich", &th_rich, &mask_all);
    println!(
        "\ncoef line (for --coef files): rich-{} {:.6} {}",
        args.train,
        sigmoid(th_rich[NF]),
        th_rich[..NF]
            .iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for l in &cross_lines {
        println!("coef line (for --coef files): {l}");
    }
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}

/// `--coef FILE`: lines `name eps w0 ... w29` (rich priors).
fn read_coef(path: &str) -> Vec<(String, PriorConfig)> {
    let text = std::fs::read_to_string(path).expect("read coef file");
    let mut out = Vec::new();
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() < 2 + NF || t[0].starts_with('#') {
            continue;
        }
        let eps: f64 = t[1].parse().unwrap();
        let mut w = [0.0; NF];
        for k in 0..NF {
            w[k] = t[2 + k].parse().unwrap();
        }
        out.push((t[0].to_string(), PriorConfig::rich(w, eps)));
    }
    out
}

// ----------------------------------------------------------------- calib

#[derive(Default, Clone)]
struct Cal {
    decisions: usize,
    contained: usize,
    lp_sum: f64,
    lp_n: usize,
    events: usize,
    kc_sum: f64,
    brier: f64,
    logs: f64,
    /// Σ P_kc over decisions where the truth was in P / events there.
    kc_in: f64,
    events_in: usize,
    /// Belief update seconds and updates.
    secs: f64,
    updates: u64,
    /// Choice-free calibration: P(our king attacked before our move) vs
    /// the truth; P_kc of every legal move vs the truth (sums, Brier).
    att_p: f64,
    att_true: usize,
    all_p: f64,
    all_true: usize,
    all_brier: f64,
    all_n: usize,
    /// By the modelled opponent's family: decisions, truth in P, Σ ln w,
    /// events, Σ P_kc, then the choice-free sums (P attacked, attacked,
    /// Σ P_kc over all moves, king-capturable moves).
    by_opp: BTreeMap<String, [f64; 9]>,
    /// Mixture priors: Σ of the final mixture weights and the number of
    /// beliefs, by the modelled opponent's family.
    mix: BTreeMap<String, (Vec<f64>, usize)>,
}

impl Cal {
    fn add(&mut self, o: &Cal) {
        self.decisions += o.decisions;
        self.contained += o.contained;
        self.lp_sum += o.lp_sum;
        self.lp_n += o.lp_n;
        self.events += o.events;
        self.kc_sum += o.kc_sum;
        self.brier += o.brier;
        self.logs += o.logs;
        self.kc_in += o.kc_in;
        self.events_in += o.events_in;
        self.secs += o.secs;
        self.updates += o.updates;
        self.att_p += o.att_p;
        self.att_true += o.att_true;
        self.all_p += o.all_p;
        self.all_true += o.all_true;
        self.all_brier += o.all_brier;
        self.all_n += o.all_n;
        for (k, v) in &o.by_opp {
            let e = self.by_opp.entry(k.clone()).or_insert([0.0; 9]);
            for (x, y) in e.iter_mut().zip(v) {
                *x += y;
            }
        }
        for (k, (w, n)) in &o.mix {
            let e = self.mix.entry(k.clone()).or_insert((vec![0.0; w.len()], 0));
            for (a, b) in e.0.iter_mut().zip(w) {
                *a += b;
            }
            e.1 += n;
        }
    }
}

/// Replays one game; one `Cal` per prior (both players pooled), plus the
/// per-game ln w(true) sum over decisions where every prior holds the truth.
fn calib_game(
    g: &Rec,
    gi: usize,
    cfgs: &[fow_belief::BeliefConfig],
) -> (Vec<Cal>, Vec<f64>, usize) {
    let np = cfgs.len();
    let mut beliefs: Vec<Belief> = Vec::new();
    for c in Color::ALL {
        for cfg in cfgs {
            let mut cfg = cfg.clone();
            cfg.seed = belief_seed(mix_seed(gi as u64, c.index() as u64));
            beliefs.push(Belief::new(c, cfg));
        }
    }
    let mut game = Game::new().with_max_plies(100_000);
    for b in beliefs.iter_mut() {
        b.update(&game.observation(b.me()));
    }
    let mut cal = vec![Cal::default(); np];
    let mut common_lp = vec![0.0; np];
    let mut common = 0usize;
    for &m in &g.moves {
        if game.is_over() {
            break;
        }
        let truth = game.position().clone();
        let us = truth.side_to_move();
        let kc_true = king_capturable(&truth.after(m), us);
        let mut moves = truth.legal_moves().to_vec();
        moves.sort_unstable();
        let mi = moves.binary_search(&m).expect("legal");
        let att_true = king_capturable(&truth, us);
        let kc_all: Vec<bool> = moves
            .iter()
            .map(|&x| king_capturable(&truth.after(x), us))
            .collect();
        let bs = &beliefs[us.index() * np..(us.index() + 1) * np];
        let opp_label = g.label[(!us).index()].clone();
        let mut lps = Vec::with_capacity(np);
        for (k, b) in bs.iter().enumerate() {
            let c = &mut cal[k];
            c.decisions += 1;
            let lp = beval::log_prob(b, &truth);
            if let Some(l) = lp {
                c.contained += 1;
                c.lp_sum += l;
                c.lp_n += 1;
            }
            lps.push(lp);
            let pk = if b.is_empty() {
                vec![0.0; moves.len()]
            } else {
                let all = sample_worlds(b, b.len(), 0);
                let kt = KingTest::new(&b.states()[0], &moves, us);
                kt.probs(b.states(), &all)
            };
            let p = pk[mi];
            let att_p: f64 = b
                .states()
                .iter()
                .zip(b.weights())
                .filter(|(s, _)| king_capturable(s, us))
                .map(|(_, w)| w)
                .sum();
            c.att_true += att_true as usize;
            c.att_p += att_p;
            let (mut all_p, mut all_true) = (0.0, 0.0);
            for (q, &t) in pk.iter().zip(&kc_all) {
                all_p += q;
                all_true += t as u8 as f64;
                c.all_brier += (q - t as u8 as f64).powi(2);
                c.all_n += 1;
            }
            c.all_p += all_p;
            c.all_true += all_true as usize;
            let y = kc_true as u8 as f64;
            c.events += kc_true as usize;
            c.kc_sum += p;
            c.brier += (p - y).powi(2);
            let pc = p.clamp(1e-4, 1.0 - 1e-4);
            c.logs -= y * pc.ln() + (1.0 - y) * (1.0 - pc).ln();
            if lp.is_some() {
                c.kc_in += p;
                c.events_in += kc_true as usize;
            }
            let e = c.by_opp.entry(opp_label.clone()).or_insert([0.0; 9]);
            e[0] += 1.0;
            if let Some(l) = lp {
                e[1] += 1.0;
                e[2] += l;
            }
            e[3] += kc_true as u8 as f64;
            e[4] += p;
            e[5] += att_p;
            e[6] += att_true as u8 as f64;
            e[7] += all_p;
            e[8] += all_true;
        }
        if lps.iter().all(|x| x.is_some()) {
            common += 1;
            for k in 0..np {
                common_lp[k] += lps[k].unwrap();
            }
        }
        game.push(m).unwrap();
        if game.is_over() {
            break;
        }
        for b in beliefs.iter_mut() {
            b.update(&game.observation(b.me()));
        }
    }
    for (i, b) in beliefs.iter().enumerate() {
        let st = b.stats();
        cal[i % np].secs += st.total_update_seconds;
        cal[i % np].updates += st.updates;
        let mw = b.mixture_weights();
        if !mw.is_empty() {
            let opp = g.label[(!b.me()).index()].clone();
            let e = cal[i % np]
                .mix
                .entry(opp)
                .or_insert((vec![0.0; mw.len()], 0));
            for (a, x) in e.0.iter_mut().zip(mw) {
                *a += x;
            }
            e.1 += 1;
        }
    }
    (cal, common_lp, common)
}

fn prior_by_name(name: &str, coef: &[(String, PriorConfig)]) -> PriorConfig {
    if let Some((_, c)) = coef.iter().find(|(n, _)| n == name) {
        return *c;
    }
    name.parse::<PriorChoice>()
        .unwrap_or_else(|e| panic!("prior {name}: {e}"))
        .config()
}

fn cmd_calib(args: &Args) {
    let t0 = Instant::now();
    let mut games: Vec<Rec> = Vec::new();
    for a in &args.arena {
        let mut g = load_arena(a);
        g.truncate(args.max_games);
        games.extend(g);
    }
    let coef: Vec<(String, PriorConfig)> = args.coef.iter().flat_map(|p| read_coef(p)).collect();
    let base = SearchConfig::parse("search").unwrap().belief_config();
    let cfgs: Vec<fow_belief::BeliefConfig> = args
        .priors
        .iter()
        .map(|p| fow_belief::BeliefConfig {
            prior: prior_by_name(p, &coef),
            ..base.clone()
        })
        .collect();
    let np = cfgs.len();
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<GameCalib>>> = (0..games.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..args.threads.max(1) {
            sc.spawn(|| {
                let inner = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= games.len() {
                        break;
                    }
                    let r = inner.install(|| calib_game(&games[g], g, &cfgs));
                    *slots[g].lock().unwrap() = Some(r);
                }
            });
        }
    });
    let res: Vec<GameCalib> = slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();
    let mut tot = vec![Cal::default(); np];
    for (c, _, _) in &res {
        for (t, ck) in tot.iter_mut().zip(c) {
            t.add(ck);
        }
    }
    println!(
        "calib: {} games ({} decisions per prior, both players), E5 belief settings, {:.0} s",
        games.len(),
        tot[0].decisions,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  {:<14} {:>8} {:>9} {:>8} {:>8} {:>10} {:>10} {:>10} {:>16} {:>8}",
        "prior",
        "truth∈P",
        "ln w(t)",
        "events",
        "ΣP_kc",
        "ΣP_kc|in",
        "brier/1k",
        "logs/1k",
        "Δln w vs first",
        "ms/upd"
    );
    for (k, t) in tot.iter().enumerate() {
        // Paired per-game difference of the mean ln w(true) (decisions with
        // the truth in P under every prior).
        let diffs: Vec<f64> = res
            .iter()
            .filter(|r| r.2 > 0)
            .map(|r| (r.1[k] - r.1[0]) / r.2 as f64)
            .collect();
        let m = diffs.iter().sum::<f64>() / diffs.len().max(1) as f64;
        let sd = (diffs.iter().map(|x| (x - m).powi(2)).sum::<f64>()
            / (diffs.len().max(2) - 1) as f64)
            .sqrt();
        println!(
            "  {:<14} {:>7.1}% {:>9.3} {:>8} {:>8.1} {:>4.1}/{:<5} {:>10.3} {:>10.3} {:>+8.3} ± {:.3} {:>8.2}",
            args.priors[k],
            100.0 * t.contained as f64 / t.decisions.max(1) as f64,
            t.lp_sum / t.lp_n.max(1) as f64,
            t.events,
            t.kc_sum,
            t.kc_in,
            t.events_in,
            1e3 * t.brier / t.decisions.max(1) as f64,
            1e3 * t.logs / t.decisions.max(1) as f64,
            m,
            1.96 * sd / (diffs.len().max(1) as f64).sqrt(),
            1e3 * t.secs / t.updates.max(1) as f64
        );
    }
    println!(
        "  choice-free: our king attacked before our move (P vs true count); P_kc over all legal moves (Σ vs true, Brier/1k)"
    );
    for (k, t) in tot.iter().enumerate() {
        println!(
            "  {:<14} attacked {:>7.1} vs {:<5} all-moves {:>9.1} vs {:<7} brier {:.3}",
            args.priors[k],
            t.att_p,
            t.att_true,
            t.all_p,
            t.all_true,
            1e3 * t.all_brier / t.all_n.max(1) as f64
        );
    }
    println!(
        "  by modelled opponent: truth∈P / mean ln w(true) / events / ΣP_kc \
         [choice-free: P attacked vs attacked; ΣP_kc all moves vs true]"
    );
    for (k, t) in tot.iter().enumerate() {
        let mut line = format!("  {:<14}", args.priors[k]);
        for (opp, v) in &t.by_opp {
            line.push_str(&format!(
                "  {opp}: {:.1}% / {:.3} / {:.0} / {:.1} [{:.1} vs {:.0}; {:.0} vs {:.0}]",
                100.0 * v[1] / v[0].max(1.0),
                v[2] / v[1].max(1.0),
                v[3],
                v[4],
                v[5],
                v[6],
                v[7],
                v[8]
            ));
        }
        println!("{line}");
    }
    for (k, t) in tot.iter().enumerate() {
        for (opp, (w, n)) in &t.mix {
            println!(
                "  {} final mixture weights modelling {opp} (mean of {n}): [{}]",
                args.priors[k],
                w.iter()
                    .map(|x| format!("{:.3}", x / *n as f64))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
}

/// Per game: the flattened feature rows and (start row, moves, chosen) per decision.
type GameFeatures = (Vec<f32>, Vec<(usize, usize, usize)>);
/// Per game: tallies per prior, Σ ln w(true) per prior, and the number of
/// decisions with the truth in P under every prior.
type GameCalib = (Vec<Cal>, Vec<f64>, usize);

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = a.first() else {
        eprintln!("usage: prior_lab fit|calib [options] (see the source header)");
        std::process::exit(2);
    };
    let args = parse_args(&a[1..]);
    match cmd.as_str() {
        "fit" => cmd_fit(&args),
        "calib" => cmd_calib(&args),
        x => panic!("unknown command {x}"),
    }
}
