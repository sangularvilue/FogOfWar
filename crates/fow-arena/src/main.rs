//! `fow-arena` — engine-vs-engine matches, round robins, anti-cheat checks
//! and a human-readable game viewer for Fog of War chess.
//!
//! Every reported FoW metric ("king left capturable", exploitation, time)
//! is computed by the referee; agents never see it. See [`stats`] for the
//! statistical methods.

mod json;
mod render;
mod runner;
mod stats;

use std::fmt::Write as _;
use std::str::FromStr;
use std::time::Instant;

use fow_core::{Color, Move};
use fow_agents::{agent_names, agent_specs_help, make_agent, make_player};
use fow_engine::anticheat::{check_with_opponent, AntiCheatConfig, AntiCheatReport};
use fow_engine::{Limits, Spec};

use json::Json;
use runner::{
    agent_seed, pairing_jobs, play_game, reason_index, result_str, run_jobs_with, summarize,
    GameRecord, PairingSummary, SideAgg, REASONS,
};
use stats::{bradley_terry, Wdl};

const USAGE: &str = "\
usage: fow-arena <command> [args]

  match <specA> <specB> [--games N] [--seed S] [--threads T] [--inner-threads I]
                        [--max-plies P]
                        [--nodes N] [--depth D] [--time-ms T] [--out FILE]
      colour-balanced match (games in colour-swapped pairs with the same seed)
  roundrobin <spec1> <spec2> ... [same options as match]
      every pairing; payoff matrix, Bradley-Terry Elo, per-colour summary
  anticheat <spec>... | all [--pairs N] [--seed S] [--max-plies P] [--opponent SPEC]
                            [--branch-window W] [--alt-prob X]
      information-isolation harness; exit code 1 on failure
  play <specA> <specB> [--seed S] [--max-plies P] [--nodes N] [--depth D] [--time-ms T]
      one game (A = White), ply by ply, with the true board and both foggy views
  list
      engines and their parameters

defaults: --games 100 --seed 1 --threads <cores> --inner-threads 0 --max-plies 400
(--inner-threads I: private pool of I threads per game thread for the agents'
 internal parallel work, e.g. belief updates; 0 = one shared pool)";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

fn run(args: &[String]) -> Result<i32, String> {
    let Some(cmd) = args.first() else {
        println!("{USAGE}");
        return Ok(2);
    };
    let opts = Opts::parse(&args[1..])?;
    match cmd.as_str() {
        "match" => cmd_match(&opts),
        "roundrobin" | "rr" => cmd_roundrobin(&opts),
        "anticheat" => cmd_anticheat(&opts),
        "play" => cmd_play(&opts),
        "list" | "engines" => {
            println!("{}", agent_specs_help());
            Ok(0)
        }
        "help" | "-h" | "--help" => {
            println!("{USAGE}\n\n{}", agent_specs_help());
            Ok(0)
        }
        _ => Err(format!("unknown command {cmd:?}")),
    }
}

// ---------------------------------------------------------------- options

struct Opts {
    pos: Vec<String>,
    flags: Vec<(String, String)>,
}

impl Opts {
    fn parse(args: &[String]) -> Result<Opts, String> {
        let mut pos = Vec::new();
        let mut flags = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if let Some(name) = a.strip_prefix("--") {
                let (k, v) = match name.split_once('=') {
                    Some((k, v)) => (k.to_string(), v.to_string()),
                    None => {
                        let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
                        (name.to_string(), v.clone())
                    }
                };
                flags.push((k, v));
            } else {
                pos.push(a.clone());
            }
        }
        Ok(Opts { pos, flags })
    }

    fn allow(&self, known: &[&str]) -> Result<(), String> {
        for (k, _) in &self.flags {
            if !known.contains(&k.as_str()) {
                return Err(format!("unknown option --{k}"));
            }
        }
        Ok(())
    }

    fn opt<T: FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        match self.flags.iter().rev().find(|(k, _)| k == name) {
            None => Ok(None),
            Some((_, v)) => v
                .parse()
                .map(Some)
                .map_err(|_| format!("bad value {v:?} for --{name}")),
        }
    }

    fn get<T: FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        Ok(self.opt(name)?.unwrap_or(default))
    }

    fn limits(&self) -> Result<Limits, String> {
        Ok(Limits {
            nodes: self.opt("nodes")?,
            depth: self.opt("depth")?,
            time_ms: self.opt("time-ms")?,
        })
    }
}

const MATCH_FLAGS: &[&str] = &[
    "games", "seed", "threads", "inner-threads", "max-plies", "nodes", "depth", "time-ms", "out",
];

struct RunCfg {
    games: usize,
    seed: u64,
    threads: usize,
    inner_threads: usize,
    max_plies: u32,
    limits: Limits,
    out: Option<String>,
}

impl RunCfg {
    fn from(opts: &Opts) -> Result<RunCfg, String> {
        opts.allow(MATCH_FLAGS)?;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let games: usize = opts.get("games", 100)?;
        if games == 0 {
            return Err("--games must be positive".into());
        }
        Ok(RunCfg {
            games,
            seed: opts.get("seed", 1)?,
            threads: opts.get("threads", cores)?,
            inner_threads: opts.get("inner-threads", 0)?,
            max_plies: opts.get("max-plies", 400)?,
            limits: opts.limits()?,
            out: opts.opt("out")?,
        })
    }

    fn header(&self) -> String {
        let mut s = format!(
            "seed {}, max plies {}, {} threads",
            self.seed, self.max_plies, self.threads
        );
        let l = &self.limits;
        if l.nodes.is_some() || l.depth.is_some() || l.time_ms.is_some() {
            let _ = write!(
                s,
                ", limits nodes={:?} depth={:?} time_ms={:?}",
                l.nodes, l.depth, l.time_ms
            );
        }
        if !l.is_deterministic() {
            s.push_str(" (time limit: NOT reproducible)");
        }
        s
    }

    fn json(&self) -> Json {
        let o = |x: Option<u64>| x.map_or(Json::Null, |v| Json::Int(v as i64));
        Json::obj(vec![
            ("games", Json::int(self.games as i64)),
            ("seed", Json::str(self.seed.to_string())),
            ("max_plies", Json::int(self.max_plies)),
            ("threads", Json::int(self.threads as i64)),
            (
                "limits",
                Json::obj(vec![
                    ("nodes", o(self.limits.nodes)),
                    ("depth", o(self.limits.depth.map(u64::from))),
                    ("time_ms", o(self.limits.time_ms)),
                ]),
            ),
        ])
    }
}

/// Validates specs; returns full names and cheating flags.
fn validate(specs: &[String]) -> Result<Vec<(String, bool)>, String> {
    specs
        .iter()
        .map(|s| make_player(s).map(|p| (p.name(), p.is_cheating())))
        .collect()
}

fn write_out(path: &Option<String>, j: &Json) -> Result<(), String> {
    if let Some(p) = path {
        std::fs::write(p, j.to_string_pretty(2)).map_err(|e| format!("writing {p}: {e}"))?;
        println!("wrote {p}");
    }
    Ok(())
}

// ------------------------------------------------------------ formatting

fn pct(x: f64) -> String {
    if x.is_finite() {
        format!("{:.1}%", 100.0 * x)
    } else {
        "n/a".to_string()
    }
}

fn wdl_str(w: &Wdl) -> String {
    format!("{}/{}/{}", w.w, w.d, w.l)
}

fn elo_str(s: &PairingSummary) -> String {
    // `+ 0.0` turns -0 into 0 for display.
    let (e, lo, hi) = (s.elo + 0.0, s.elo_lo + 0.0, s.elo_hi + 0.0);
    if s.elo_clamped {
        let sign = if s.score > 0.5 { ">" } else { "<" };
        format!("{sign} {e:+.0} (score at the edge; clamped)")
    } else if s.ci95.is_finite() {
        format!("{e:+.0} [{lo:+.0}, {hi:+.0}]")
    } else {
        format!("{e:+.0}")
    }
}

fn reasons_str(r: &[usize; 5]) -> String {
    REASONS
        .iter()
        .zip(r)
        .map(|(n, c)| format!("{n} {c}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn cheat_tag(cheats: bool) -> &'static str {
    if cheats {
        " [CHEATS]"
    } else {
        ""
    }
}

// ----------------------------------------------------------------- JSON

fn record_json(r: &GameRecord, labels: &[&str]) -> Json {
    let side = |c: Color| {
        let s = &r.side[c.index()];
        Json::obj(vec![
            ("moves", Json::int(s.moves)),
            ("king_capturable", Json::int(s.capturable)),
            ("exploited", Json::int(s.exploited)),
            ("think_us", Json::num((s.think_ns as f64 / 1000.0).round())),
            ("observe_us", Json::num((s.observe_ns as f64 / 1000.0).round())),
        ])
    };
    Json::obj(vec![
        ("pairing", Json::int(r.job.pairing as i64)),
        ("pair", Json::int(r.job.pair as i64)),
        ("white", Json::str(labels[r.job.white])),
        ("black", Json::str(labels[r.job.black])),
        ("seed", Json::str(r.job.seed.to_string())),
        ("result", Json::str(result_str(&r.outcome))),
        ("reason", Json::str(REASONS[reason_index(&r.outcome)])),
        ("plies", Json::int(r.plies())),
        (
            "moves",
            Json::Arr(r.moves.iter().map(|m| Json::str(m.to_uci())).collect()),
        ),
        ("white_stats", side(Color::White)),
        ("black_stats", side(Color::Black)),
    ])
}

fn fow_json(a: &SideAgg) -> Json {
    Json::obj(vec![
        ("games", Json::int(a.games as i64)),
        ("moves", Json::int(a.moves as i64)),
        ("king_capturable", Json::int(a.capturable as i64)),
        ("king_capturable_rate", Json::num(a.capturable_rate())),
        ("exploited", Json::int(a.exploited as i64)),
        ("exploit_rate", Json::num(a.exploit_rate())),
        ("mean_us_per_move", Json::num(a.us_per_move())),
        ("mean_observe_us_per_move", Json::num(a.observe_us_per_move())),
        ("mean_total_us_per_move", Json::num(a.total_us_per_move())),
    ])
}

fn wdl_json(w: &Wdl) -> Json {
    Json::obj(vec![
        ("w", Json::int(w.w)),
        ("d", Json::int(w.d)),
        ("l", Json::int(w.l)),
        ("score", Json::num(w.score())),
    ])
}

fn summary_json(s: &PairingSummary, labels: &[&str]) -> Json {
    Json::obj(vec![
        ("a", Json::str(labels[s.a])),
        ("b", Json::str(labels[s.b])),
        ("games", Json::int(s.games as i64)),
        ("pairs", Json::int(s.pairs as i64)),
        ("score_a", Json::num(s.score)),
        ("score_a_ci95", Json::num(s.ci95)),
        ("elo_a_minus_b", Json::num(s.elo)),
        ("elo_ci95", Json::Arr(vec![Json::num(s.elo_lo), Json::num(s.elo_hi)])),
        ("elo_clamped", Json::Bool(s.elo_clamped)),
        ("a_total", wdl_json(&s.wdl)),
        ("a_as_white", wdl_json(&s.as_white)),
        ("a_as_black", wdl_json(&s.as_black)),
        ("white_score", Json::num(s.white_score)),
        ("mean_plies", Json::num(s.mean_plies)),
        (
            "reasons",
            Json::Obj(
                REASONS
                    .iter()
                    .zip(&s.reasons)
                    .map(|(n, &c)| (n.to_string(), Json::int(c as i64)))
                    .collect(),
            ),
        ),
        ("fow_a", fow_json(&s.fow[0])),
        ("fow_b", fow_json(&s.fow[1])),
    ])
}

// ---------------------------------------------------------------- match

fn cmd_match(opts: &Opts) -> Result<i32, String> {
    let cfg = RunCfg::from(opts)?;
    if opts.pos.len() != 2 {
        return Err("match needs exactly two engine specs".into());
    }
    let specs = opts.pos.clone();
    let names = validate(&specs)?;
    let jobs = pairing_jobs(0, 1, cfg.games, cfg.seed, 0);
    let t0 = Instant::now();
    let recs =
        run_jobs_with(&specs, &jobs, cfg.threads, cfg.inner_threads, cfg.max_plies, &cfg.limits);
    let secs = t0.elapsed().as_secs_f64();
    let refs: Vec<&GameRecord> = recs.iter().collect();
    let s = summarize(0, 1, &refs);
    let note = if jobs.len() != cfg.games {
        " (rounded up to an even number)"
    } else {
        ""
    };

    println!("A = {}{}", specs[0], cheat_tag(names[0].1));
    println!("B = {}{}", specs[1], cheat_tag(names[1].1));
    println!("    A: {}\n    B: {}", names[0].0, names[1].0);
    println!(
        "{} games{note} ({} colour-swapped pairs), {}, {:.1} s",
        s.games,
        s.pairs,
        cfg.header(),
        secs
    );
    println!(
        "score A    {} ± {}   Elo(A-B) {}",
        pct(s.score),
        pct(s.ci95),
        elo_str(&s)
    );
    println!(
        "W/D/L A    {}   as White {}   as Black {}   (White scores {} overall)",
        wdl_str(&s.wdl),
        wdl_str(&s.as_white),
        wdl_str(&s.as_black),
        pct(s.white_score)
    );
    println!(
        "plies      mean {:.1}; outcomes: {}",
        s.mean_plies,
        reasons_str(&s.reasons)
    );
    println!("FoW metrics (referee only)          A            B");
    let [fa, fb] = &s.fow;
    println!(
        "  king left capturable / move  {:>9}    {:>9}",
        pct(fa.capturable_rate()),
        pct(fb.capturable_rate())
    );
    println!(
        "  ... exploited next ply       {:>9}    {:>9}",
        pct(fa.exploit_rate()),
        pct(fb.exploit_rate())
    );
    println!(
        "  mean time / move (total)  {:>9.2} ms {:>9.2} ms",
        fa.total_us_per_move() / 1e3,
        fb.total_us_per_move() / 1e3
    );
    println!(
        "    choose_move (search)    {:>9.2} ms {:>9.2} ms",
        fa.us_per_move() / 1e3,
        fb.us_per_move() / 1e3
    );
    println!(
        "    observe (belief)        {:>9.2} ms {:>9.2} ms",
        fa.observe_us_per_move() / 1e3,
        fb.observe_us_per_move() / 1e3
    );

    let labels: Vec<&str> = vec!["A", "B"];
    let j = Json::obj(vec![
        ("command", Json::str("match")),
        ("a", Json::str(&specs[0])),
        ("b", Json::str(&specs[1])),
        ("a_name", Json::str(&names[0].0)),
        ("b_name", Json::str(&names[1].0)),
        ("a_cheats", Json::Bool(names[0].1)),
        ("b_cheats", Json::Bool(names[1].1)),
        ("config", cfg.json()),
        ("elapsed_s", Json::num(secs)),
        ("summary", summary_json(&s, &labels)),
        (
            "games",
            Json::Arr(recs.iter().map(|r| record_json(r, &labels)).collect()),
        ),
    ]);
    write_out(&cfg.out, &j)?;
    Ok(0)
}

// ----------------------------------------------------------- roundrobin

fn cmd_roundrobin(opts: &Opts) -> Result<i32, String> {
    let cfg = RunCfg::from(opts)?;
    let specs = opts.pos.clone();
    let n = specs.len();
    if n < 2 {
        return Err("roundrobin needs at least two engine specs".into());
    }
    let names = validate(&specs)?;
    let mut pairings = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            pairings.push((i, j));
        }
    }
    let jobs: Vec<_> = pairings
        .iter()
        .enumerate()
        .flat_map(|(k, &(i, j))| pairing_jobs(i, j, cfg.games, cfg.seed, k))
        .collect();
    let t0 = Instant::now();
    let recs =
        run_jobs_with(&specs, &jobs, cfg.threads, cfg.inner_threads, cfg.max_plies, &cfg.limits);
    let secs = t0.elapsed().as_secs_f64();

    let mut summaries = Vec::new();
    let mut score = vec![vec![f64::NAN; n]; n];
    let mut ci = vec![vec![f64::NAN; n]; n];
    let mut points = vec![vec![0.0; n]; n];
    let mut games = vec![vec![0.0; n]; n];
    for (k, &(i, j)) in pairings.iter().enumerate() {
        let refs: Vec<&GameRecord> = recs.iter().filter(|r| r.job.pairing == k).collect();
        let s = summarize(i, j, &refs);
        score[i][j] = s.score;
        score[j][i] = 1.0 - s.score;
        ci[i][j] = s.ci95;
        ci[j][i] = s.ci95;
        points[i][j] = s.wdl.points();
        points[j][i] = s.wdl.games() as f64 - s.wdl.points();
        games[i][j] = s.wdl.games() as f64;
        games[j][i] = s.wdl.games() as f64;
        summaries.push(s);
    }
    let mut elo = bradley_terry(&points, &games, 1.0);
    let anchor = specs
        .iter()
        .position(|s| Spec::parse(s).is_ok_and(|p| p.engine == "random"))
        .unwrap_or(0);
    let off = elo[anchor];
    for e in elo.iter_mut() {
        *e -= off;
    }

    // Per-engine aggregates.
    let mut white = vec![Wdl::default(); n];
    let mut black = vec![Wdl::default(); n];
    let mut fow = vec![SideAgg::default(); n];
    let mut total_white = Wdl::default();
    for r in &recs {
        white[r.job.white].add(r.outcome.score_for(Color::White));
        black[r.job.black].add(r.outcome.score_for(Color::Black));
        fow[r.job.white].add(&r.side[0]);
        fow[r.job.black].add(&r.side[1]);
        total_white.add(r.outcome.score_for(Color::White));
    }
    let mut reasons = [0usize; 5];
    for r in &recs {
        reasons[reason_index(&r.outcome)] += 1;
    }

    let games_per = summaries[0].games;
    println!(
        "Round robin: {n} engines, {games_per} games per pairing ({} colour-swapped pairs), \
         {} games, {}, {:.1} s",
        summaries[0].pairs,
        recs.len(),
        cfg.header(),
        secs
    );
    for (i, s) in specs.iter().enumerate() {
        println!("  [{}] {}{}", i + 1, s, cheat_tag(names[i].1));
    }
    let w = specs.iter().map(|s| s.len()).max().unwrap_or(4).clamp(6, 34);
    println!("\nPayoff matrix: row score vs column (%, ± 95% CI half-width)");
    let mut head = format!("{:w$}", "", w = w + 5);
    for j in 0..n {
        let _ = write!(head, "{:>12}", format!("[{}]", j + 1));
    }
    println!("{head}");
    for i in 0..n {
        let mut row = format!("[{}] {:<w$} ", i + 1, short(&specs[i], w), w = w);
        for j in 0..n {
            if i == j {
                let _ = write!(row, "{:>12}", "—");
            } else {
                let _ = write!(
                    row,
                    "{:>12}",
                    format!("{:.1}±{:.1}", 100.0 * score[i][j], 100.0 * ci[i][j])
                );
            }
        }
        println!("{row}");
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| elo[b].total_cmp(&elo[a]).then(a.cmp(&b)));
    println!(
        "\nBradley-Terry Elo (max likelihood, draws = ½, 1 virtual draw per pairing, {} = 0)",
        specs[anchor]
    );
    for (rank, &i) in order.iter().enumerate() {
        let tot_pts: f64 = points[i].iter().sum();
        let tot_g: f64 = games[i].iter().sum();
        println!(
            "  {}. {:<w$} {:>+7.0}   score {:>6}",
            rank + 1,
            short(&specs[i], w),
            elo[i],
            pct(tot_pts / tot_g),
            w = w
        );
    }

    println!(
        "\nBy colour (score as White / as Black); White scores {} overall; outcomes: {}",
        pct(total_white.score()),
        reasons_str(&reasons)
    );
    println!(
        "FoW (referee only): king left capturable per move, share exploited next ply, \
         time per move (choose_move + observe)"
    );
    for i in 0..n {
        let f = &fow[i];
        println!(
            "  {:<w$}  W {:>6}  B {:>6}   capturable {:>6}  exploited {:>6}  {:>9.2} ms/move \
             ({:.2} + {:.2})",
            short(&specs[i], w),
            pct(white[i].score()),
            pct(black[i].score()),
            pct(f.capturable_rate()),
            pct(f.exploit_rate()),
            f.total_us_per_move() / 1e3,
            f.us_per_move() / 1e3,
            f.observe_us_per_move() / 1e3,
            w = w
        );
    }

    let labels: Vec<&str> = specs.iter().map(|s| s.as_str()).collect();
    let nums = |m: &Vec<Vec<f64>>| {
        Json::Arr(
            m.iter()
                .map(|r| Json::Arr(r.iter().map(|&x| Json::num(x)).collect()))
                .collect(),
        )
    };
    let j = Json::obj(vec![
        ("command", Json::str("roundrobin")),
        ("config", cfg.json()),
        ("elapsed_s", Json::num(secs)),
        (
            "players",
            Json::Arr(
                (0..n)
                    .map(|i| {
                        Json::obj(vec![
                            ("spec", Json::str(&specs[i])),
                            ("name", Json::str(&names[i].0)),
                            ("cheats", Json::Bool(names[i].1)),
                            ("bt_elo", Json::num(elo[i])),
                            ("as_white", wdl_json(&white[i])),
                            ("as_black", wdl_json(&black[i])),
                            ("fow", fow_json(&fow[i])),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("score_matrix", nums(&score)),
        ("ci95_matrix", nums(&ci)),
        (
            "pairings",
            Json::Arr(summaries.iter().map(|s| summary_json(s, &labels)).collect()),
        ),
        (
            "games",
            Json::Arr(recs.iter().map(|r| record_json(r, &labels)).collect()),
        ),
    ]);
    write_out(&cfg.out, &j)?;
    Ok(0)
}

fn short(s: &str, w: usize) -> String {
    if s.chars().count() <= w {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(w - 1).collect();
        t.push('…');
        t
    }
}

// ------------------------------------------------------------ anticheat

fn cmd_anticheat(opts: &Opts) -> Result<i32, String> {
    opts.allow(&[
        "pairs",
        "seed",
        "max-plies",
        "opponent",
        "branch-window",
        "alt-prob",
    ])?;
    let mut specs = opts.pos.clone();
    if specs.is_empty() {
        return Err("anticheat needs at least one engine spec (or 'all')".into());
    }
    if specs.len() == 1 && specs[0] == "all" {
        specs = agent_names().iter().map(|s| s.to_string()).collect();
    }
    let d = AntiCheatConfig::default();
    let cfg = AntiCheatConfig {
        pairs: opts.get("pairs", 200)?,
        seed: opts.get("seed", 1)?,
        max_plies: opts.get("max-plies", d.max_plies)?,
        opponent: opts.get("opponent", d.opponent.clone())?,
        branch_window: opts.get("branch-window", d.branch_window)?,
        alt_prob: opts.get("alt-prob", d.alt_prob)?,
        ..d
    };
    let mut failed = false;
    for s in &specs {
        let t0 = Instant::now();
        let r = check_registered(s, &cfg);
        println!("{}  ({:.2} s)", r.summary(), t0.elapsed().as_secs_f64());
        failed |= !r.passed();
    }
    Ok(if failed { 1 } else { 0 })
}

/// The anti-cheat harness on any engine of the full registry (tested agent
/// and opponent).
fn check_registered(spec: &str, cfg: &AntiCheatConfig) -> AntiCheatReport {
    if let Err(e) = make_agent(spec) {
        return AntiCheatReport {
            spec: spec.to_string(),
            error: Some(e),
            ..AntiCheatReport::default()
        };
    }
    let opponent = cfg.opponent.clone();
    let mut make = |_| make_agent(spec).expect("validated");
    let mut make_opp = move || make_agent(&opponent);
    check_with_opponent(spec, &mut make, &mut make_opp, cfg, &mut |_, _| {})
}

// ----------------------------------------------------------------- play

fn cmd_play(opts: &Opts) -> Result<i32, String> {
    opts.allow(&["seed", "max-plies", "nodes", "depth", "time-ms"])?;
    if opts.pos.len() != 2 {
        return Err("play needs exactly two engine specs (White, Black)".into());
    }
    let seed: u64 = opts.get("seed", 1)?;
    let max_plies: u32 = opts.get("max-plies", 400)?;
    let limits = opts.limits()?;
    let mut w = make_player(&opts.pos[0])?;
    let mut b = make_player(&opts.pos[1])?;
    println!("White: {}\nBlack: {}\nseed {seed}\n", w.name(), b.name());
    let mut hook = |g: &fow_core::Game, m: Move, info: Option<fow_engine::AgentInfo>| {
        let ply = g.ply();
        let mover = if ply % 2 == 1 { "White" } else { "Black" };
        let notes = info.map(|i| i.notes).unwrap_or_default();
        println!("ply {ply:>3}  {mover} {m}   {notes}");
        let blocks = [
            ("true board".to_string(), render::true_board(g.position())),
            (
                "White sees".to_string(),
                render::foggy_view(&g.observation(Color::White)),
            ),
            (
                "Black sees".to_string(),
                render::foggy_view(&g.observation(Color::Black)),
            ),
        ];
        println!("{}", render::side_by_side(&blocks, 4));
    };
    let seeds = [agent_seed(seed, 0), agent_seed(seed, 1)];
    let (game, st) = play_game([&mut w, &mut b], seeds, max_plies, &limits, Some(&mut hook));
    let o = game.outcome().expect("finished");
    println!(
        "result {} ({}) after {} plies",
        result_str(&o),
        REASONS[reason_index(&o)],
        game.ply()
    );
    for c in Color::ALL {
        let s = &st[c.index()];
        println!(
            "  {c}: {} moves, king left capturable {} times (exploited {})",
            s.moves, s.capturable, s.exploited
        );
    }
    let uci: Vec<String> = game.moves().iter().map(|m| m.to_uci()).collect();
    println!("moves: {}", uci.join(" "));
    Ok(0)
}
