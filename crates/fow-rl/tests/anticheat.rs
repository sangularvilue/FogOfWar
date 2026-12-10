//! Information isolation of the VecEnv outputs (DESIGN.md §5), in the style
//! of `fow-data/tests/anticheat.rs` / `fow_engine::anticheat`.
//!
//! Each pair runs two single-env VecEnvs, A and B, with an *external*
//! opponent so that the harness controls both seats. One seat is tested
//! (the learner in even pairs, the external opponent in odd ones; the
//! learner's colour alternates every two pairs). The harness keeps the two
//! games observation-equivalent for the tested seat while their hidden
//! states diverge: from a random ply on, at the first move of the other
//! seat for which another move gives the tested seat the identical
//! observation, A gets the honest move and B the alternative; afterwards B
//! replays a move with the same observation effect as A's. At every
//! decision of the tested seat its planes and legal-action mask must be
//! bit-identical in A and B (its move, a hash of planes and mask, is then
//! applied to both). This is checked for the v1 and v2 feature planes and
//! for the raw observation streams. As a power check, the belief targets (TRUE board
//! labels, the env's only intended hidden-information output) must differ
//! between A and B at some decisions.

use std::hash::{Hash, Hasher};

use fow_core::encode::move_to_action;
use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, NUM_ACTIONS};
use fow_data::FeatureConfig;
use fow_engine::{mix_seed, Agent, Limits};
use fow_rl::{LearnerColor, ObsEncoding, RawBatch, VecEnv, VecEnvConfig};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seat {
    Learner,
    External,
}

#[derive(Default, Debug)]
struct Report {
    pairs_diverged: usize,
    decisions: usize,
    decisions_diverged: usize,
    mismatches: usize,
    label_differences: usize,
    by_seat: [usize; 2],
    failures: Vec<String>,
}

fn obs_after(g: &Game, m: Move, p: Color) -> Observation {
    let mut h = g.clone();
    h.push(m).expect("legal move");
    h.observation(p)
}

fn equivalent_moves(g: &Game, target: &Observation, p: Color) -> Vec<Move> {
    let mut v = g.legal_moves().to_vec();
    v.sort_unstable();
    v.retain(|&m| obs_after(g, m, p) == *target);
    v
}

/// Every array of a raw batch, as bytes.
fn raw_bytes(b: &RawBatch) -> Vec<u8> {
    let mut v: Vec<u8> = Vec::new();
    for x in b.offsets.iter().map(|&o| o as u64).chain(b.ply.iter().copied()).chain(b.visible.iter().copied())
        .chain(b.own.iter().copied()).chain(b.enemy_visible.iter().copied())
    {
        v.extend_from_slice(&x.to_le_bytes());
    }
    for a in [&b.observer, &b.side_to_move, &b.own_castling, &b.castle_legal, &b.ep_square, &b.last_own_move, &b.outcome] {
        v.extend_from_slice(a);
    }
    v
}

/// The tested seat's input (tensor, or raw stream bytes) and mask.
fn seat_view(env: &mut VecEnv, seat: Seat) -> (Vec<u8>, Vec<bool>) {
    let mut p = vec![0u8; env.tensor_bytes()];
    let mut m = vec![false; NUM_ACTIONS];
    match seat {
        Seat::Learner => env.write_learner_inputs(&mut p, &mut m).unwrap(),
        Seat::External => env.write_external_inputs(&[0], &mut p, &mut m).unwrap(),
    }
    if env.tensor_bytes() == 0 {
        p = match seat {
            Seat::Learner => raw_bytes(&env.learner_raw().unwrap()),
            Seat::External => raw_bytes(&env.external_raw(&[0]).unwrap()),
        };
        assert!(!p.is_empty());
    }
    (p, m)
}

fn labels(env: &VecEnv) -> (Vec<u8>, u64) {
    let mut l = vec![0u8; 64];
    let mut h = [0u64];
    env.write_belief_targets(&mut l, &mut h).unwrap();
    (l, h[0])
}

/// Plays `m` for whoever is to move in env 0.
fn play(env: &mut VecEnv, m: Move) {
    let mover = env.referee(0).side_to_move();
    let a = move_to_action(m, mover);
    if mover == env.learner_colors()[0] {
        env.step(&[a]).unwrap();
    } else {
        env.step_external(&[0], &[a]).unwrap();
    }
}

/// `leak`: the deliberately cheating control — the learner's view also
/// contains the belief targets (true-board labels).
fn run_pair(encoding: &ObsEncoding, seed: u64, index: usize, leak: bool, rep: &mut Report) {
    let pseed = mix_seed(seed, index as u64);
    let seat = if index.is_multiple_of(2) { Seat::Learner } else { Seat::External };
    let learner = if (index / 2).is_multiple_of(2) { Color::White } else { Color::Black };
    let p = if seat == Seat::Learner { learner } else { !learner };
    let cfg = VecEnvConfig {
        num_envs: 1,
        seed: pseed,
        threads: 1,
        max_plies: 240,
        learner_color: if learner == Color::White { LearnerColor::White } else { LearnerColor::Black },
        encoding: encoding.clone(),
        ..VecEnvConfig::default()
    };
    let opps = vec![("external:harness".to_string(), 1.0)];
    let mut a = VecEnv::new(cfg.clone(), &opps).unwrap();
    let mut b = VecEnv::new(cfg, &opps).unwrap();
    let mut rng = Rng::new(mix_seed(pseed, 1));
    // The other seat: an honest agent driven by game A's observations.
    let mut other: Box<dyn Agent> = fow_agents::make_agent("greedy:temp=1").unwrap();
    other.new_game(!p, mix_seed(pseed, 2));
    other.observe(&a.referee(0).observation(!p));
    let branch_from = rng.below(30) as u32;
    let mut diverged = false;
    loop {
        if a.episodes()[0] != 0 || b.episodes()[0] != 0 {
            break; // a game ended (the env restarted)
        }
        let ga = a.referee(0).clone();
        let gb = b.referee(0).clone();
        if ga.side_to_move() == p {
            let (mut pa, ma) = seat_view(&mut a, seat);
            let (mut pb, mb) = seat_view(&mut b, seat);
            if leak && seat == Seat::Learner {
                pa.extend(labels(&a).0);
                pb.extend(labels(&b).0);
            }
            rep.decisions += 1;
            rep.by_seat[seat as usize] += 1;
            let hidden_differs = ga.position() != gb.position();
            if hidden_differs {
                rep.decisions_diverged += 1;
                if seat == Seat::Learner && labels(&a) != labels(&b) {
                    rep.label_differences += 1;
                }
            }
            if pa != pb || ma != mb {
                rep.mismatches += 1;
                if rep.failures.len() < 5 {
                    rep.failures.push(format!(
                        "pair {index} ({seat:?} = {p}) ply {}: planes {} masks {} | A {} | B {}",
                        ga.ply(),
                        if pa == pb { "equal" } else { "DIFFER" },
                        if ma == mb { "equal" } else { "DIFFER" },
                        ga.position().to_fen(),
                        gb.position().to_fen()
                    ));
                }
                break;
            }
            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&x| ma[x]).collect();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            pa.hash(&mut h);
            let act = legal[(h.finish() % legal.len() as u64) as usize];
            let m = ga
                .legal_moves()
                .iter()
                .copied()
                .find(|&m| move_to_action(m, p) == act)
                .expect("mask matches the referee's legal moves");
            play(&mut a, m);
            play(&mut b, m);
        } else {
            let mo = other.choose_move(&Limits::NONE);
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
                    break; // no move of B reproduces the tested seat's view
                }
                if eq.contains(&mo) {
                    mo
                } else {
                    eq[rng.below(eq.len())]
                }
            };
            play(&mut a, mo);
            play(&mut b, mb);
        }
        if a.episodes()[0] != 0 || b.episodes()[0] != 0 {
            break;
        }
        let (oa, ob) = (a.referee(0).observation(p), b.referee(0).observation(p));
        if oa != ob {
            break; // the tested seat's own move revealed the difference
        }
        other.observe(&a.referee(0).observation(!p));
    }
}

fn check(encoding: ObsEncoding, pairs: usize, leak: bool) -> Report {
    let mut rep = Report::default();
    for i in 0..pairs {
        run_pair(&encoding, 11, i, leak, &mut rep);
    }
    println!("{encoding:?}: {rep:?}");
    rep
}

fn assert_isolated(encoding: ObsEncoding) {
    let rep = check(encoding, 60, false);
    assert_eq!(rep.mismatches, 0, "{:#?}", rep.failures);
    assert!(rep.pairs_diverged >= 20, "{rep:?}");
    assert!(rep.decisions_diverged >= 50, "{rep:?}");
    assert!(rep.by_seat[0] > 0 && rep.by_seat[1] > 0, "{rep:?}");
    // Power: the hidden states really differed in ways the labels show.
    assert!(rep.label_differences >= 10, "{rep:?}");
}

#[test]
fn learner_and_external_planes_depend_only_on_own_observations_v1() {
    assert_isolated(ObsEncoding::Planes(FeatureConfig::v1()));
}

#[test]
fn learner_and_external_planes_depend_only_on_own_observations_v2() {
    // Small belief cap for speed (the v2 planes are a pure function of the
    // stream for any cap; a small cap also exercises resampling).
    assert_isolated(ObsEncoding::Planes(FeatureConfig::v2(1_500)));
}

#[test]
fn harness_catches_a_view_that_contains_the_labels() {
    let rep = check(ObsEncoding::Planes(FeatureConfig::v1()), 60, true);
    assert!(rep.mismatches > 0, "leaking view not detected: {rep:?}");
}

#[test]
fn raw_observation_streams_depend_only_on_own_observations() {
    assert_isolated(ObsEncoding::Raw);
}
