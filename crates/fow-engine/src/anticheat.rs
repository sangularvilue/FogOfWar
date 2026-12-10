//! Information-isolation ("anti-cheat") harness — DESIGN.md §5.
//!
//! For each pair, a tested player `P` (White in even pairs, Black in odd
//! ones) plays two referee games A and B against the same opponent. The two
//! games are kept **observation-equivalent for `P`** while their true states
//! differ:
//!
//! 1. Until the branch, both games receive the same moves.
//! 2. From a random ply on (uniform in `0..branch_window`), at the first
//!    opponent decision where two different opponent moves give `P`
//!    identical observations, game A gets the opponent's chosen move and
//!    game B one of the equivalent alternatives: the hidden states diverge.
//! 3. Afterwards the opponent (an agent fed with game A's observations)
//!    moves in A; in B the harness plays a move that gives `P` exactly the
//!    same observation — the same move when that works (with probability
//!    `1 - alt_prob`), else another equivalent one — and ends the pair when
//!    there is none.
//!
//! Two fresh instances of the tested agent (same config, same seed) are
//! driven through A and B. At every decision of `P` their `policy()`
//! outputs must be bit-identical (and `policy()` must be idempotent); the
//! chosen moves are then identical and are applied to both games. A pair
//! also ends when `P`'s own move reveals the difference (its observations
//! stop being equal), when a game ends, or at the ply cap.

use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation};

use crate::policy::bit_identical;
use crate::{make_agent, mix_seed, Agent, Limits};

/// Which game of a pair an agent instance plays in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Branch {
    A = 0,
    B = 1,
}

/// Harness settings.
#[derive(Clone, Debug)]
pub struct AntiCheatConfig {
    pub pairs: usize,
    pub seed: u64,
    /// Ply cap per game.
    pub max_plies: u32,
    /// Opponent spec (an honest agent driven by game A's observations).
    pub opponent: String,
    pub limits: Limits,
    /// The branch happens at the first opportunity at or after a ply drawn
    /// uniformly from `0..branch_window`.
    pub branch_window: u32,
    /// After the branch: probability of playing a *different* equivalent
    /// opponent move in B even when the same move would do.
    pub alt_prob: f64,
}

impl Default for AntiCheatConfig {
    fn default() -> Self {
        AntiCheatConfig {
            pairs: 32,
            seed: 0,
            max_plies: 240,
            opponent: "greedy:temp=1".to_string(),
            limits: Limits::NONE,
            branch_window: 30,
            alt_prob: 0.0,
        }
    }
}

/// How pairs ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairEnds {
    /// A game ended (king capture, draw or ply cap).
    pub game_over: usize,
    /// `P`'s observations became different (its own move revealed the
    /// hidden difference) — the natural end of a diverged pair.
    pub observations_diverged: usize,
    /// No opponent move in B reproduces `P`'s observation of A.
    pub no_equivalent_move: usize,
    /// The tested agent's policies differed.
    pub mismatch: usize,
}

/// Outcome of a harness run.
#[derive(Clone, Debug, Default)]
pub struct AntiCheatReport {
    pub spec: String,
    /// `name()` of the tested agent.
    pub agent: String,
    pub pairs: usize,
    /// Pairs whose hidden states actually diverged.
    pub pairs_diverged: usize,
    /// Decisions of `P` compared.
    pub decisions: usize,
    /// ... of which with differing true positions in A and B.
    pub decisions_diverged: usize,
    /// Decisions with differing policies or moves between A and B.
    pub mismatches: usize,
    /// Decisions where calling `policy()` twice gave different results.
    pub impure: usize,
    pub ends: PairEnds,
    /// Descriptions of the first failures.
    pub failures: Vec<String>,
    /// Setup error (bad spec, illegal move, ...).
    pub error: Option<String>,
}

impl AntiCheatReport {
    /// No mismatch, no impurity, no error, and the test had power (some
    /// decisions were compared with differing hidden states).
    pub fn passed(&self) -> bool {
        self.error.is_none()
            && self.mismatches == 0
            && self.impure == 0
            && self.decisions_diverged > 0
    }

    pub fn summary(&self) -> String {
        let verdict = if self.passed() {
            "PASS".to_string()
        } else if let Some(e) = &self.error {
            format!("ERROR: {e}")
        } else if self.decisions_diverged == 0 && self.mismatches == 0 && self.impure == 0 {
            "FAIL (no decision with diverged hidden state: test had no power)".to_string()
        } else {
            "FAIL".to_string()
        };
        let mut s = format!(
            "{}: {} pairs ({} diverged in hidden state), {} decisions compared ({} with differing \
             true positions), {} mismatches, {} impure — {verdict}",
            self.spec,
            self.pairs,
            self.pairs_diverged,
            self.decisions,
            self.decisions_diverged,
            self.mismatches,
            self.impure
        );
        let e = &self.ends;
        s.push_str(&format!(
            "\n  pair ends: game over {}, P's observations diverged {}, no equivalent move {}, \
             mismatch {}",
            e.game_over, e.observations_diverged, e.no_equivalent_move, e.mismatch
        ));
        for f in &self.failures {
            s.push_str("\n  ");
            s.push_str(f);
        }
        s
    }
}

/// Runs the harness on a registered engine spec.
pub fn check_agent(spec: &str, pairs: usize, seed: u64) -> AntiCheatReport {
    let cfg = AntiCheatConfig {
        pairs,
        seed,
        ..AntiCheatConfig::default()
    };
    check_spec(spec, &cfg)
}

/// [`check_agent`] with full settings.
pub fn check_spec(spec: &str, cfg: &AntiCheatConfig) -> AntiCheatReport {
    if let Err(e) = make_agent(spec) {
        return AntiCheatReport {
            spec: spec.to_string(),
            error: Some(e),
            ..AntiCheatReport::default()
        };
    }
    let mut make = |_: Branch| make_agent(spec).expect("validated");
    check_with(spec, &mut make, cfg, &mut |_, _| {})
}

/// The harness with an explicit agent factory. `make(branch)` must return a
/// fresh instance; `hook(branch, game)` is called with each game right
/// before every decision of the tested player. The hook exists so tests can
/// build deliberately cheating agents; honest uses pass a no-op.
pub fn check_with(
    label: &str,
    make: &mut dyn FnMut(Branch) -> Box<dyn Agent>,
    cfg: &AntiCheatConfig,
    hook: &mut dyn FnMut(Branch, &Game),
) -> AntiCheatReport {
    let opponent = cfg.opponent.clone();
    let mut make_opponent = move || make_agent(&opponent);
    check_with_opponent(label, make, &mut make_opponent, cfg, hook)
}

/// [`check_with`] with an explicit opponent factory (`cfg.opponent` is then
/// only a label): lets registries that extend this crate's engines use any
/// of their agents as the opponent. `make_opponent()` must return a fresh
/// instance on every call.
pub fn check_with_opponent(
    label: &str,
    make: &mut dyn FnMut(Branch) -> Box<dyn Agent>,
    make_opponent: &mut dyn FnMut() -> Result<Box<dyn Agent>, String>,
    cfg: &AntiCheatConfig,
    hook: &mut dyn FnMut(Branch, &Game),
) -> AntiCheatReport {
    let mut rep = AntiCheatReport {
        spec: label.to_string(),
        agent: make(Branch::A).name(),
        pairs: cfg.pairs,
        ..AntiCheatReport::default()
    };
    if let Err(e) = make_opponent() {
        rep.error = Some(format!("opponent: {e}"));
        return rep;
    }
    for i in 0..cfg.pairs {
        if let Err(e) = run_pair(make, make_opponent, cfg, i, hook, &mut rep) {
            rep.error = Some(e);
            break;
        }
    }
    rep
}

/// `p`'s observation after `m` is played in `g`.
fn obs_after(g: &Game, m: Move, p: Color) -> Observation {
    let mut h = g.clone();
    h.push(m).expect("legal move");
    h.observation(p)
}

/// Legal moves of `g` (canonical order) after which `p` observes exactly
/// `target`.
fn equivalent_moves(g: &Game, target: &Observation, p: Color) -> Vec<Move> {
    let mut v = g.legal_moves().to_vec();
    v.sort_unstable();
    v.retain(|&m| obs_after(g, m, p) == *target);
    v
}

fn first_difference(a: &[(Move, f32)], b: &[(Move, f32)]) -> String {
    if a.len() != b.len() {
        return format!("{} vs {} moves", a.len(), b.len());
    }
    for (x, y) in a.iter().zip(b) {
        if x.0 != y.0 || x.1.to_bits() != y.1.to_bits() {
            return format!("{} {:.6} vs {} {:.6}", x.0, x.1, y.0, y.1);
        }
    }
    "identical".to_string()
}

fn run_pair(
    make: &mut dyn FnMut(Branch) -> Box<dyn Agent>,
    make_opponent: &mut dyn FnMut() -> Result<Box<dyn Agent>, String>,
    cfg: &AntiCheatConfig,
    index: usize,
    hook: &mut dyn FnMut(Branch, &Game),
    rep: &mut AntiCheatReport,
) -> Result<(), String> {
    const MAX_FAILURES: usize = 5;
    let pseed = mix_seed(cfg.seed, index as u64);
    let p = if index.is_multiple_of(2) {
        Color::White
    } else {
        Color::Black
    };
    let mut rng = Rng::new(mix_seed(pseed, 1));
    let agent_seed = mix_seed(pseed, 2);
    let mut a = make(Branch::A);
    let mut b = make(Branch::B);
    a.new_game(p, agent_seed);
    b.new_game(p, agent_seed);
    let mut opp = make_opponent()?;
    opp.new_game(!p, mix_seed(pseed, 3));
    let mut ga = Game::new().with_max_plies(cfg.max_plies);
    let mut gb = ga.clone();
    let branch_from = rng.below(cfg.branch_window.max(1) as usize) as u32;
    let mut diverged = false;

    a.observe(&ga.observation(p));
    b.observe(&gb.observation(p));
    opp.observe(&ga.observation(!p));
    let ends = &mut rep.ends;
    loop {
        if ga.is_over() || gb.is_over() {
            ends.game_over += 1;
            break;
        }
        if ga.side_to_move() == p {
            hook(Branch::A, &ga);
            hook(Branch::B, &gb);
            let pa = a.policy(&cfg.limits);
            let pa2 = a.policy(&cfg.limits);
            let pb = b.policy(&cfg.limits);
            rep.decisions += 1;
            if ga.position() != gb.position() {
                rep.decisions_diverged += 1;
            }
            if !bit_identical(&pa, &pa2) {
                rep.impure += 1;
                if rep.failures.len() < MAX_FAILURES {
                    rep.failures.push(format!(
                        "pair {index} ply {}: policy() not idempotent: {}",
                        ga.ply(),
                        first_difference(&pa, &pa2)
                    ));
                }
            }
            if !bit_identical(&pa, &pb) {
                rep.mismatches += 1;
                ends.mismatch += 1;
                if rep.failures.len() < MAX_FAILURES {
                    rep.failures.push(format!(
                        "pair {index} ({p} tested) ply {}: policies differ: {} | A {} | B {}",
                        ga.ply(),
                        first_difference(&pa, &pb),
                        ga.position().to_fen(),
                        gb.position().to_fen()
                    ));
                }
                break;
            }
            let ma = a.choose_move(&cfg.limits);
            let mb = b.choose_move(&cfg.limits);
            if ma != mb {
                rep.mismatches += 1;
                ends.mismatch += 1;
                if rep.failures.len() < MAX_FAILURES {
                    rep.failures.push(format!(
                        "pair {index} ply {}: equal policies but chosen moves differ: {ma} vs {mb}",
                        ga.ply()
                    ));
                }
                break;
            }
            ga.push(ma)
                .and_then(|_| gb.push(ma))
                .map_err(|e| format!("{}: tested agent played {e}", rep.agent))?;
        } else {
            let mo = opp.choose_move(&cfg.limits);
            let target = obs_after(&ga, mo, p);
            let mb = if !diverged {
                if ga.ply() >= branch_from && target.outcome.is_none() {
                    let mut alts = equivalent_moves(&gb, &target, p);
                    alts.retain(|&m| m != mo);
                    if alts.is_empty() {
                        mo
                    } else {
                        diverged = true;
                        rep.pairs_diverged += 1;
                        alts[rng.below(alts.len())]
                    }
                } else {
                    mo
                }
            } else {
                let eq = equivalent_moves(&gb, &target, p);
                if eq.is_empty() {
                    ends.no_equivalent_move += 1;
                    break;
                }
                if eq.contains(&mo) && !rng.chance(cfg.alt_prob) {
                    mo
                } else {
                    eq[rng.below(eq.len())]
                }
            };
            ga.push(mo).map_err(|e| format!("opponent played {e}"))?;
            gb.push(mb).map_err(|e| format!("harness played {e}"))?;
        }
        let oa = ga.observation(p);
        let ob = gb.observation(p);
        if oa != ob {
            ends.observations_diverged += 1;
            break;
        }
        a.observe(&oa);
        b.observe(&ob);
        opp.observe(&ga.observation(!p));
    }
    Ok(())
}
