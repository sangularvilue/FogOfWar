//! Parallel, deterministic generation of imitation-learning data from
//! engine-vs-engine games (DESIGN.md §6 Phase III).
//!
//! Every **decision** of **both** players becomes one record:
//!
//! | field | type | content |
//! |---|---|---|
//! | `planes` | `u8[C·64]` | [`FeatureEncoder`] planes of the mover, `round(v·255)` |
//! | `legal_offsets` / `legal_actions` / `legal_probs` | CSR (`i64`, `i16`, `f32`) | every legal action (sorted) with the teacher's probability |
//! | `action` | `i16` | action actually played |
//! | `outcome` | `i8` | final result from the mover's point of view (+1 / 0 / −1) |
//! | `hidden_label` | `u8[64]` | TRUE board, observer orientation: 0 empty or own, 1–6 enemy P..K (LABEL ONLY) |
//! | `hidden_mask` | `u64` | bit `sq'` set iff square `sq'` (observer orientation) is not visible |
//! | `ply`, `game`, `color`, `teacher` | `u16`, `i64`, `u8`, `u8` | bookkeeping; `teacher` indexes `specs` |
//! | `value` | `f32` | the teacher's `AgentInfo.value` (NaN if none) |
//! | `random_move` | `u8` | 1 iff the played move was an opening-randomisation move |
//!
//! The planes are computed from the mover's own observation stream only
//! (feature set [`DatagenConfig::features`], v2 by default); the referee's
//! true board is used for `hidden_label` (a training label, never an input).
//!
//! **Threads.** Each worker runs its games inside its own one-thread rayon
//! pool, so the belief trackers of the teachers (E4/E5) and of the v2
//! features run sequentially in that worker: `threads` workers use
//! `threads` cores (results never depend on it).
//!
//! **Determinism.** Game `i` (global index `game_offset + i`) is a pure
//! function of `(seed, game index, config)`: its seed is
//! `mix_seed(seed, index)`, from which the colour specs, both agents' seeds
//! and the sampling RNG derive. Fresh agents are built for every game, so
//! the output does not depend on the number of threads (records are
//! returned in game order).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use fow_core::bitboard::squares_of;
use fow_core::encode::{move_to_action, orient};
use fow_core::rng::Rng;
use fow_core::{Color, DrawReason, Game, Move, Outcome};
use fow_engine::policy::sample_index;
use fow_engine::{mix_seed, Agent, Limits};

use crate::features::{FeatureConfig, FeatureEncoder};

/// Builds an agent from a spec string. The Python bindings pass their own
/// `build_agent` so that one function decides which engines exist.
pub type AgentFactory = dyn Fn(&str) -> Result<Box<dyn Agent>, String> + Sync;
/// Builds a fresh feature encoder ([`generate`] uses
/// [`DatagenConfig::features`]; custom encoders, e.g. with extra planes,
/// can be plugged in through [`generate_with`]).
pub type EncoderFactory = dyn Fn(Color) -> FeatureEncoder + Sync;

/// [`fow_agents::make_agent`]: the full registry (E0–E3, E4 `bayes`, E5
/// `search`).
pub fn default_agent_factory(spec: &str) -> Result<Box<dyn Agent>, String> {
    fow_agents::make_agent(spec)
}

/// The default encoder (latest version, [`FeatureConfig::default`]).
pub fn default_encoder_factory(color: Color) -> FeatureEncoder {
    FeatureEncoder::new(color)
}

/// Generation settings.
#[derive(Clone, Debug)]
pub struct DatagenConfig {
    /// Specs White is drawn from (uniformly, per game).
    pub white_specs: Vec<String>,
    /// Specs Black is drawn from.
    pub black_specs: Vec<String>,
    /// Number of games.
    pub games: usize,
    /// Global index of the first game (shards: disjoint index ranges).
    pub game_offset: u64,
    pub seed: u64,
    /// Worker threads; 0 = all available cores.
    pub threads: usize,
    /// Ply cap (draw by `MaxPlies`).
    pub max_plies: u32,
    /// Opening randomisation: each of the first `opening_random_plies`
    /// plies is a uniformly random legal move with probability
    /// `opening_random_prob` (the teacher's policy is still recorded).
    pub opening_random_plies: u32,
    pub opening_random_prob: f64,
    /// Move selection from the teacher's policy: `1` samples it as is, `0`
    /// plays its arg-max (first in action order on ties), other values
    /// sample `p^(1/T)`.
    pub temperature: f32,
    /// Limits handed to the teachers' `policy()`.
    pub limits: Limits,
    /// Feature set of the recorded planes (used by [`generate`]).
    pub features: FeatureConfig,
}

impl Default for DatagenConfig {
    fn default() -> Self {
        DatagenConfig {
            white_specs: vec!["guardian".into()],
            black_specs: vec!["guardian".into()],
            games: 1,
            game_offset: 0,
            seed: 0,
            threads: 0,
            max_plies: 300,
            opening_random_plies: 0,
            opening_random_prob: 1.0,
            temperature: 1.0,
            limits: Limits::NONE,
            features: FeatureConfig::default(),
        }
    }
}

/// Column-oriented records (see the module docs) plus per-game arrays.
///
/// `==` compares floats bit for bit (so NaN values compare equal).
#[derive(Clone, Debug, Default)]
pub struct Records {
    pub num_planes: usize,
    // ---- per decision (N) ----
    /// `N × num_planes × 64`.
    pub planes: Vec<u8>,
    pub action: Vec<i16>,
    /// `N + 1` offsets into `legal_actions` / `legal_probs`.
    pub legal_offsets: Vec<i64>,
    pub legal_actions: Vec<i16>,
    pub legal_probs: Vec<f32>,
    pub outcome: Vec<i8>,
    /// `N × 64`, observer orientation.
    pub hidden_label: Vec<u8>,
    pub hidden_mask: Vec<u64>,
    pub ply: Vec<u16>,
    pub game: Vec<i64>,
    pub color: Vec<u8>,
    pub teacher: Vec<u8>,
    pub value: Vec<f32>,
    pub random_move: Vec<u8>,
    // ---- per game (G) ----
    pub game_index: Vec<i64>,
    pub game_white: Vec<u8>,
    pub game_black: Vec<u8>,
    /// From White's point of view (+1 / 0 / −1).
    pub game_result: Vec<i8>,
    /// [`outcome_code`].
    pub game_reason: Vec<u8>,
    pub game_plies: Vec<u16>,
}

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

impl PartialEq for Records {
    fn eq(&self, o: &Records) -> bool {
        self.num_planes == o.num_planes
            && self.planes == o.planes
            && self.action == o.action
            && self.legal_offsets == o.legal_offsets
            && self.legal_actions == o.legal_actions
            && bits(&self.legal_probs).eq(bits(&o.legal_probs))
            && self.outcome == o.outcome
            && self.hidden_label == o.hidden_label
            && self.hidden_mask == o.hidden_mask
            && self.ply == o.ply
            && self.game == o.game
            && self.color == o.color
            && self.teacher == o.teacher
            && bits(&self.value).eq(bits(&o.value))
            && self.random_move == o.random_move
            && self.game_index == o.game_index
            && self.game_white == o.game_white
            && self.game_black == o.game_black
            && self.game_result == o.game_result
            && self.game_reason == o.game_reason
            && self.game_plies == o.game_plies
    }
}

impl Records {
    fn new(num_planes: usize) -> Records {
        Records {
            num_planes,
            legal_offsets: vec![0],
            ..Records::default()
        }
    }

    /// Number of decision records.
    pub fn len(&self) -> usize {
        self.action.len()
    }

    pub fn is_empty(&self) -> bool {
        self.action.is_empty()
    }

    pub fn num_games(&self) -> usize {
        self.game_index.len()
    }

    /// Appends `other` (same plane count).
    pub fn append(&mut self, other: &Records) {
        assert_eq!(self.num_planes, other.num_planes, "Records::append: plane counts differ");
        let base = *self.legal_offsets.last().unwrap_or(&0);
        if self.legal_offsets.is_empty() {
            self.legal_offsets.push(0);
        }
        self.planes.extend_from_slice(&other.planes);
        self.action.extend_from_slice(&other.action);
        self.legal_offsets
            .extend(other.legal_offsets.iter().skip(1).map(|&o| o + base));
        self.legal_actions.extend_from_slice(&other.legal_actions);
        self.legal_probs.extend_from_slice(&other.legal_probs);
        self.outcome.extend_from_slice(&other.outcome);
        self.hidden_label.extend_from_slice(&other.hidden_label);
        self.hidden_mask.extend_from_slice(&other.hidden_mask);
        self.ply.extend_from_slice(&other.ply);
        self.game.extend_from_slice(&other.game);
        self.color.extend_from_slice(&other.color);
        self.teacher.extend_from_slice(&other.teacher);
        self.value.extend_from_slice(&other.value);
        self.random_move.extend_from_slice(&other.random_move);
        self.game_index.extend_from_slice(&other.game_index);
        self.game_white.extend_from_slice(&other.game_white);
        self.game_black.extend_from_slice(&other.game_black);
        self.game_result.extend_from_slice(&other.game_result);
        self.game_reason.extend_from_slice(&other.game_reason);
        self.game_plies.extend_from_slice(&other.game_plies);
    }

    /// Approximate in-memory bytes per decision record.
    pub fn bytes_per_record(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let n = self.len() as f64;
        let csr = self.legal_actions.len() as f64 * 6.0 + 8.0 * (n + 1.0);
        (self.planes.len() as f64 + self.hidden_label.len() as f64 + csr) / n
            + (2 + 1 + 8 + 2 + 8 + 1 + 1 + 4 + 1) as f64
    }
}

/// Timing / volume of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DatagenStats {
    pub games: usize,
    pub decisions: usize,
    pub threads: usize,
    pub seconds: f64,
}

impl DatagenStats {
    pub fn decisions_per_second(&self) -> f64 {
        self.decisions as f64 / self.seconds.max(1e-9)
    }
}

/// `1`/`2` White/Black won, `3..=6` draw by fifty-move, repetition, no legal
/// moves, max plies (the numbering of `fow-py`'s observation codec).
pub fn outcome_code(o: Outcome) -> u8 {
    match o {
        Outcome::Win {
            winner: Color::White,
        } => 1,
        Outcome::Win {
            winner: Color::Black,
        } => 2,
        Outcome::Draw(DrawReason::FiftyMove) => 3,
        Outcome::Draw(DrawReason::Repetition) => 4,
        Outcome::Draw(DrawReason::NoLegalMoves) => 5,
        Outcome::Draw(DrawReason::MaxPlies) => 6,
    }
}

/// Unique specs in order of first appearance: White's list, then Black's.
pub fn unique_specs(cfg: &DatagenConfig) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for s in cfg.white_specs.iter().chain(&cfg.black_specs) {
        if !v.contains(s) {
            v.push(s.clone());
        }
    }
    v
}

fn validate(cfg: &DatagenConfig, agents: &AgentFactory) -> Result<Vec<String>, String> {
    if cfg.white_specs.is_empty() || cfg.black_specs.is_empty() {
        return Err("white_specs and black_specs must not be empty".into());
    }
    if cfg.max_plies == 0 || cfg.max_plies > u16::MAX as u32 {
        return Err(format!("max_plies must be in 1..=65535, got {}", cfg.max_plies));
    }
    if !(0.0..=1.0).contains(&cfg.opening_random_prob) {
        return Err("opening_random_prob must be in [0, 1]".into());
    }
    if !(cfg.temperature >= 0.0 && cfg.temperature.is_finite()) {
        return Err("temperature must be finite and >= 0".into());
    }
    cfg.features.validate()?;
    let specs = unique_specs(cfg);
    if specs.len() > u8::MAX as usize {
        return Err("at most 255 distinct specs".into());
    }
    for s in &specs {
        agents(s).map_err(|e| format!("spec {s:?}: {e}"))?;
    }
    Ok(specs)
}

/// The full agent names (`Agent::name()`, incl. every parameter) of `specs`.
pub fn agent_names(specs: &[String], agents: &AgentFactory) -> Result<Vec<String>, String> {
    specs.iter().map(|s| agents(s).map(|a| a.name())).collect()
}

/// [`generate_with`] with the feature set `cfg.features`.
pub fn generate(
    cfg: &DatagenConfig,
    agents: &AgentFactory,
) -> Result<(Records, DatagenStats), String> {
    cfg.features.validate()?;
    let features = cfg.features;
    generate_with(cfg, agents, &move |c| FeatureEncoder::with_config(c, &features))
}

/// Generates `cfg.games` games on `cfg.threads` threads.
pub fn generate_with(
    cfg: &DatagenConfig,
    agents: &AgentFactory,
    encoders: &EncoderFactory,
) -> Result<(Records, DatagenStats), String> {
    let specs = validate(cfg, agents)?;
    let num_planes = encoders(Color::White).num_planes();
    let threads = if cfg.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        cfg.threads
    };
    let threads = threads.clamp(1, cfg.games.max(1));
    let t0 = Instant::now();
    let n = cfg.games;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<Option<Result<Records, String>>>> =
        (0..n).map(|_| Mutex::new(None)).collect();
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n || failed.load(Ordering::Relaxed) {
            break;
        }
        let r = play_game(cfg, &specs, cfg.game_offset + i as u64, agents, encoders);
        if r.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        *slots[i].lock().unwrap() = Some(r);
    };
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                // A private one-thread pool: rayon work of the beliefs
                // (teachers' and features') stays on this worker's core.
                match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                    Ok(pool) => pool.install(work),
                    Err(_) => work(),
                }
            });
        }
    });
    let mut out = Records::new(num_planes);
    for slot in slots {
        match slot.into_inner().unwrap() {
            Some(Ok(r)) => out.append(&r),
            Some(Err(e)) => return Err(e),
            None => return Err("generation aborted".into()),
        }
    }
    let stats = DatagenStats {
        games: n,
        decisions: out.len(),
        threads,
        seconds: t0.elapsed().as_secs_f64(),
    };
    Ok((out, stats))
}

/// Picks an index of `probs` (see [`DatagenConfig::temperature`]); uniform
/// if no probability is positive.
fn pick(probs: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
        let mut best = 0;
        for (i, &p) in probs.iter().enumerate() {
            if p > probs[best] {
                best = i;
            }
        }
        return best;
    }
    let w: Vec<f32> = if temperature == 1.0 {
        probs.to_vec()
    } else {
        let inv = 1.0 / temperature as f64;
        probs.iter().map(|&p| (p.max(0.0) as f64).powf(inv) as f32).collect()
    };
    sample_index(&w, rng).unwrap_or_else(|| rng.below(probs.len()))
}

/// Plays one game and returns its records. Public so that callers can
/// reproduce a single game of a run.
pub fn play_game(
    cfg: &DatagenConfig,
    specs: &[String],
    game_index: u64,
    agents: &AgentFactory,
    encoders: &EncoderFactory,
) -> Result<Records, String> {
    let gseed = mix_seed(cfg.seed, game_index);
    let mut rng = Rng::new(mix_seed(gseed, 0));
    let wspec = &cfg.white_specs[rng.below(cfg.white_specs.len())];
    let bspec = &cfg.black_specs[rng.below(cfg.black_specs.len())];
    let spec_idx = |s: &String| specs.iter().position(|x| x == s).expect("known spec") as u8;
    let teacher = [spec_idx(wspec), spec_idx(bspec)];
    let mut players: [Box<dyn Agent>; 2] = [agents(wspec)?, agents(bspec)?];
    let mut enc = [encoders(Color::White), encoders(Color::Black)];
    let num_planes = enc[0].num_planes();
    for c in Color::ALL {
        players[c.index()].new_game(c, mix_seed(gseed, 1 + c.index() as u64));
    }
    let mut game = Game::new().with_max_plies(cfg.max_plies);
    let mut obs = [game.observation(Color::White), game.observation(Color::Black)];
    for c in Color::ALL {
        players[c.index()].observe(&obs[c.index()]);
        enc[c.index()].observe(&obs[c.index()]);
    }

    let mut rec = Records::new(num_planes);
    let mut scratch = Vec::new();
    let mut probs: Vec<f32> = Vec::new();
    let mut legal: Vec<(usize, Move)> = Vec::new();
    while !game.is_over() {
        let mover = game.side_to_move();
        let mi = mover.index();
        let o = &obs[mi];
        let policy = players[mi].policy(&cfg.limits);
        let info = players[mi].last_info();

        // Legal actions (sorted) with the teacher's probabilities.
        legal.clear();
        legal.extend(o.legal_moves().iter().map(|&m| (move_to_action(m, mover), m)));
        legal.sort_unstable_by_key(|x| x.0);
        probs.clear();
        probs.resize(legal.len(), 0.0);
        for &(m, p) in &policy {
            let a = move_to_action(m, mover);
            let i = legal.binary_search_by_key(&a, |x| x.0).map_err(|_| {
                format!("{}: policy contains an illegal move {m}", players[mi].name())
            })?;
            probs[i] += p.max(0.0);
        }
        let total: f64 = probs.iter().map(|&p| p as f64).sum();
        if total > 0.0 && total.is_finite() {
            for p in probs.iter_mut() {
                *p = (*p as f64 / total) as f32;
            }
        } else {
            let u = 1.0 / probs.len() as f32;
            probs.iter_mut().for_each(|p| *p = u);
        }

        let random_move = game.ply() < cfg.opening_random_plies && rng.chance(cfg.opening_random_prob);
        let i = if random_move {
            rng.below(legal.len())
        } else {
            pick(&probs, cfg.temperature, &mut rng)
        };
        let (action, mv) = legal[i];

        // Record (inputs from the mover's own stream; labels from the referee).
        let start = rec.planes.len();
        rec.planes.resize(start + num_planes * 64, 0);
        enc[mi].write_planes_u8(&mut scratch, &mut rec.planes[start..]);
        rec.action.push(action as i16);
        rec.legal_actions.extend(legal.iter().map(|x| x.0 as i16));
        rec.legal_probs.extend_from_slice(&probs);
        rec.legal_offsets.push(rec.legal_actions.len() as i64);
        let pos = game.position();
        let mut label = [0u8; 64];
        for sq in 0..64u8 {
            if let Some(p) = pos.piece_at(sq) {
                if p.color != mover {
                    label[orient(sq, mover) as usize] = 1 + p.kind.index() as u8;
                }
            }
        }
        rec.hidden_label.extend_from_slice(&label);
        rec.hidden_mask.push(
            squares_of(!o.visible).fold(0u64, |a, sq| a | (1u64 << orient(sq, mover))),
        );
        rec.ply.push(game.ply() as u16);
        rec.game.push(game_index as i64);
        rec.color.push(mi as u8);
        rec.teacher.push(teacher[mi]);
        rec.value.push(info.and_then(|x| x.value).unwrap_or(f32::NAN));
        rec.random_move.push(random_move as u8);

        game.push(mv)
            .map_err(|e| format!("{} played {e}", players[mi].name()))?;
        obs = [game.observation(Color::White), game.observation(Color::Black)];
        for c in Color::ALL {
            players[c.index()].observe(&obs[c.index()]);
            enc[c.index()].observe(&obs[c.index()]);
        }
    }
    let outcome = game.outcome().expect("game over");
    let white_result = match outcome.winner() {
        Some(Color::White) => 1i8,
        Some(Color::Black) => -1,
        None => 0,
    };
    rec.outcome = rec
        .color
        .iter()
        .map(|&c| if c == 0 { white_result } else { -white_result })
        .collect();
    rec.game_index.push(game_index as i64);
    rec.game_white.push(teacher[0]);
    rec.game_black.push(teacher[1]);
    rec.game_result.push(white_result);
    rec.game_reason.push(outcome_code(outcome));
    rec.game_plies.push(game.ply() as u16);
    Ok(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{plane, NUM_V1_PLANES, NUM_V2_PLANES};
    use fow_core::encode::legal_actions;

    fn cfg(games: usize, threads: usize) -> DatagenConfig {
        DatagenConfig {
            white_specs: vec!["guardian".into(), "greedy".into()],
            black_specs: vec!["greedy".into(), "random".into()],
            games,
            seed: 11,
            threads,
            max_plies: 120,
            opening_random_plies: 6,
            opening_random_prob: 0.5,
            features: FeatureConfig::v1(),
            ..DatagenConfig::default()
        }
    }

    #[test]
    fn deterministic_and_thread_independent() {
        let (a, sa) = generate(&cfg(12, 1), &default_agent_factory).unwrap();
        let (b, sb) = generate(&cfg(12, 4), &default_agent_factory).unwrap();
        assert!(a == b, "records depend on the thread count");
        assert_eq!(sa.decisions, a.len());
        assert_eq!(sb.threads, 4);
        // Shards: games [4, 12) with an offset equal the tail of the full run.
        let mut c = cfg(8, 3);
        c.game_offset = 4;
        let (tail, _) = generate(&c, &default_agent_factory).unwrap();
        let first = a.game.iter().position(|&g| g == 4).unwrap();
        assert_eq!(tail.action, a.action[first..]);
        assert_eq!(tail.planes, a.planes[first * NUM_V1_PLANES * 64..]);
        assert_eq!(tail.game_index, a.game_index[4..]);
        let mut joined = generate(
            &DatagenConfig {
                games: 4,
                ..cfg(4, 2)
            },
            &default_agent_factory,
        )
        .unwrap()
        .0;
        joined.append(&tail);
        assert!(joined == a, "shards do not concatenate to the full run");
    }

    #[test]
    fn records_are_consistent() {
        let (r, _) = generate(&cfg(10, 2), &default_agent_factory).unwrap();
        let n = r.len();
        assert!(n > 0);
        assert_eq!(r.num_planes, NUM_V1_PLANES);
        assert_eq!(r.planes.len(), n * NUM_V1_PLANES * 64);
        assert_eq!(r.legal_offsets.len(), n + 1);
        assert_eq!(r.hidden_label.len(), n * 64);
        assert_eq!(r.game_plies.iter().map(|&p| p as usize).sum::<usize>(), n);
        assert_eq!(unique_specs(&cfg(1, 1)), vec!["guardian", "greedy", "random"]);
        for i in 0..n {
            let (s, e) = (r.legal_offsets[i] as usize, r.legal_offsets[i + 1] as usize);
            assert!(e > s);
            let acts = &r.legal_actions[s..e];
            assert!(acts.windows(2).all(|w| w[0] < w[1]));
            assert!(acts.contains(&r.action[i]));
            let sum: f32 = r.legal_probs[s..e].iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "{sum}");
            assert!(r.legal_probs[s..e].iter().all(|&p| (0.0..=1.0).contains(&p)));
            assert!([-1, 0, 1].contains(&r.outcome[i]));
            assert!(r.hidden_label[i * 64..(i + 1) * 64].iter().all(|&x| x <= 6));
            // Visible squares: the label agrees with the visible-enemy planes
            // (planes 6..12) of the input; hidden squares are not visible.
            let p = &r.planes[i * NUM_V1_PLANES * 64..(i + 1) * NUM_V1_PLANES * 64];
            for sq in 0..64usize {
                let hidden = r.hidden_mask[i] >> sq & 1 == 1;
                assert_eq!(p[12 * 64 + sq] == 0, hidden);
                if !hidden {
                    let lab = r.hidden_label[i * 64 + sq];
                    for k in 0..6 {
                        assert_eq!(p[(6 + k) * 64 + sq] == 255, lab == 1 + k as u8);
                    }
                }
            }
            if r.ply[i] >= 6 {
                assert_eq!(r.random_move[i], 0);
            }
        }
        // Outcomes are consistent with the per-game result.
        for (g, &gi) in r.game_index.iter().enumerate() {
            for i in (0..n).filter(|&i| r.game[i] == gi) {
                let want = if r.color[i] == 0 { r.game_result[g] } else { -r.game_result[g] };
                assert_eq!(r.outcome[i], want);
            }
        }
    }

    /// Replays every game from its records and checks the stored legal
    /// sets and features against a fresh encoder fed the same observations.
    #[test]
    fn replay_matches_records() {
        let (r, _) = generate(&cfg(6, 2), &default_agent_factory).unwrap();
        let mut i = 0;
        for g in 0..r.num_games() {
            let mut game = Game::new().with_max_plies(120);
            let mut enc = [FeatureEncoder::v1(Color::White), FeatureEncoder::v1(Color::Black)];
            for c in Color::ALL {
                enc[c.index()].observe(&game.observation(c));
            }
            let mut buf = vec![0u8; NUM_V1_PLANES * 64];
            let mut scratch = Vec::new();
            while !game.is_over() {
                assert_eq!(r.game[i], r.game_index[g]);
                let mover = game.side_to_move();
                let o = game.observation(mover);
                let (s, e) = (r.legal_offsets[i] as usize, r.legal_offsets[i + 1] as usize);
                let want: Vec<i16> = legal_actions(&o).iter().map(|&a| a as i16).collect();
                assert_eq!(&r.legal_actions[s..e], &want[..]);
                enc[mover.index()].write_planes_u8(&mut scratch, &mut buf);
                assert_eq!(&r.planes[i * buf.len()..(i + 1) * buf.len()], &buf[..]);
                let m = fow_core::action_to_move(r.action[i] as usize, &o).unwrap();
                game.push(m).unwrap();
                for c in Color::ALL {
                    enc[c.index()].observe(&game.observation(c));
                }
                i += 1;
            }
            assert_eq!(outcome_code(game.outcome().unwrap()), r.game_reason[g]);
        }
        assert_eq!(i, r.len());
    }

    /// v2 data: the same games as v1 (features never influence the
    /// teachers), the first 32 planes equal the v1 planes, deterministic
    /// across thread counts; E4/E5 teachers record their value estimate.
    #[test]
    fn v2_records_extend_v1() {
        let mut c1 = cfg(4, 1);
        c1.white_specs = vec!["guardian".into(), "bayes:worlds=16,states=2000".into()];
        c1.black_specs = vec!["search:worlds=4,depth=1,kcworlds=16,states=2000".into(), "greedy".into()];
        c1.max_plies = 60;
        let (r1, _) = generate(&c1, &default_agent_factory).unwrap();
        let mut c2 = c1.clone();
        c2.features = FeatureConfig::v2(1_000);
        let (r2, s2) = generate(&c2, &default_agent_factory).unwrap();
        c2.threads = 3;
        let (r3, _) = generate(&c2, &default_agent_factory).unwrap();
        assert!(r2 == r3, "v2 records depend on the thread count");
        assert_eq!(s2.decisions, r1.len());
        assert_eq!(r2.num_planes, NUM_V2_PLANES);
        assert_eq!(r1.action, r2.action);
        assert_eq!(r1.legal_actions, r2.legal_actions);
        assert!(bits(&r1.value).eq(bits(&r2.value)));
        let (a, b) = (NUM_V1_PLANES * 64, NUM_V2_PLANES * 64);
        for i in 0..r1.len() {
            assert_eq!(&r1.planes[i * a..(i + 1) * a], &r2.planes[i * b..i * b + a]);
            let status = r2.planes[i * b + plane::BELIEF_STATUS * 64];
            assert!([0, 128, 255].contains(&status), "{status}");
        }
        // Teachers with a value estimate (bayes, search) record it.
        let specs = unique_specs(&c1);
        let with_value = |name: &str| specs.iter().position(|s| s.starts_with(name)).unwrap() as u8;
        for i in 0..r1.len() {
            let t = r1.teacher[i];
            if t == with_value("guardian") || t == with_value("greedy") {
                assert!(r1.value[i].is_nan());
            } else if t == with_value("bayes") {
                assert!((0.0..=1.0).contains(&r1.value[i]), "{}", r1.value[i]);
            }
        }
        assert!(r1.value.iter().any(|v| !v.is_nan()));
        let mut bad = c2.clone();
        bad.features.version = 7;
        assert!(generate(&bad, &default_agent_factory).is_err());
    }

    #[test]
    fn argmax_and_errors() {
        let mut c = cfg(2, 1);
        c.temperature = 0.0;
        c.opening_random_plies = 0;
        let (r, _) = generate(&c, &default_agent_factory).unwrap();
        for i in 0..r.len() {
            let (s, e) = (r.legal_offsets[i] as usize, r.legal_offsets[i + 1] as usize);
            let best = r.legal_probs[s..e].iter().cloned().fold(0.0f32, f32::max);
            let played = r.legal_actions[s..e].iter().position(|&a| a == r.action[i]).unwrap();
            assert_eq!(r.legal_probs[s + played], best);
        }
        let mut bad = cfg(1, 1);
        bad.white_specs = vec!["nosuch".into()];
        assert!(generate(&bad, &default_agent_factory).is_err());
        bad.white_specs = vec![];
        assert!(generate(&bad, &default_agent_factory).is_err());
    }
}
