//! Integration tests of the belief tracker (run with `--release`).

mod common;

use common::{pick, play, Mover};
use fow_belief::expand::{Batch, ExpandCtx};
use fow_belief::key::{group_entries, materialize_entries, KeyKind, Sources};
use fow_belief::{eval, Belief, BeliefConfig, BeliefStatus, PriorConfig, UniformPrior};
use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, Position};

fn cfg(max_states: usize) -> BeliefConfig {
    BeliefConfig {
        max_states,
        ..BeliefConfig::default()
    }
}

/// Every state reproduces the latest observation exactly.
fn assert_consistent(b: &Belief, obs: &Observation) {
    for s in b.states() {
        assert!(
            s.observation(b.me()).same_info(obs),
            "state {} inconsistent with the latest observation (ply {})",
            s.to_fen(),
            obs.ply
        );
    }
    let total: f64 = b.weights().iter().sum();
    assert!((total - 1.0).abs() < 1e-9, "weights sum to {total}");
    assert!(b.weights().iter().all(|&w| w > 0.0));
}

/// (a) + (d): in random and semi-greedy games the truth is in P whenever the
/// belief is exact (checked after every ply, both players), and every state
/// reproduces the latest observation.
#[test]
fn truth_in_exact_belief_and_states_consistent() {
    let c = cfg(30_000);
    let mut exact_checks = 0u64;
    let mut sampled_seen = 0u64;
    for mover in [Mover::Random, Mover::SemiGreedy] {
        for seed in 0..24u64 {
            play(seed * 7 + 1, mover, &c, 90, |game, beliefs| {
                for b in beliefs {
                    let obs = game.observation(b.me());
                    if game.is_over() && b.is_empty() {
                        continue;
                    }
                    assert!(!b.is_empty(), "empty belief at ply {}", game.ply());
                    assert_consistent(b, &obs);
                    if b.is_exact() {
                        exact_checks += 1;
                        assert!(
                            eval::contains(b, game.position()),
                            "{mover:?} seed {seed}: truth {} missing from exact belief of {:?} at ply {} (|P| = {})",
                            game.position().to_fen(),
                            b.me(),
                            game.ply(),
                            b.len()
                        );
                        let lp = eval::log_prob(b, game.position()).unwrap();
                        assert!(lp.is_finite() && lp <= 0.0);
                    } else {
                        sampled_seen += 1;
                    }
                }
            });
        }
    }
    assert!(exact_checks > 2000, "{exact_checks}");
    assert!(
        sampled_seen > 0,
        "cap never hit: test does not exercise sampling"
    );
}

/// Same check with a large cap and the uniform prior on shorter games.
#[test]
fn truth_in_exact_belief_uniform_prior_large_cap() {
    let c = BeliefConfig {
        max_states: 400_000,
        prior: PriorConfig::uniform(),
        ..BeliefConfig::default()
    };
    for seed in 0..6u64 {
        play(1000 + seed, Mover::Random, &c, 24, |game, beliefs| {
            for b in beliefs {
                if b.is_exact() {
                    assert!(eval::contains(b, game.position()));
                }
            }
        });
    }
}

/// The prefiltered expansion equals the naive "make every move and compare
/// observations" filter (same children, same order, same weights).
#[test]
fn prefiltered_expansion_matches_naive() {
    let prior = UniformPrior;
    let soft = PriorConfig::default().build();
    let mut compared = 0;
    for seed in 0..12u64 {
        let mut game = Game::new().with_max_plies(70);
        let mut rng = Rng::new(seed);
        let me = if seed % 2 == 0 {
            Color::White
        } else {
            Color::Black
        };
        let mut b = Belief::new(me, cfg(20_000));
        b.update(&game.observation(me));
        let mover = if seed % 3 == 0 {
            Mover::SemiGreedy
        } else {
            Mover::Random
        };
        while !game.is_over() {
            let side = game.side_to_move();
            let m = pick(&game.observation(side), mover, &mut rng);
            let parents: Vec<Position> = b.states().to_vec();
            let pw: Vec<f64> = b.weights().to_vec();
            game.push(m).unwrap();
            let obs = game.observation(me);
            if side != me {
                for pr in [&prior as &dyn fow_belief::MovePrior, soft.as_ref()] {
                    let mut fast = ExpandCtx::new(&obs, pr);
                    let mut a = Batch::default();
                    fast.expand_slice(&parents, &pw, 0, &mut a);
                    fast.naive = true;
                    let mut n = Batch::default();
                    fast.expand_slice(&parents, &pw, 0, &mut n);
                    let key = |b: &Batch| {
                        b.entries
                            .iter()
                            .map(|e| (e.a, e.b, e.k, e.w.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(key(&a), key(&n), "seed {seed} ply {}", game.ply());
                    assert!(a.counts.built <= n.counts.built);
                    assert_eq!(a.counts.consistent, n.counts.consistent);
                    // Exact 128-bit keys and verified hashes merge identically.
                    fast.naive = false;
                    fast.key_kind = KeyKind::Hash;
                    let mut h = Batch::default();
                    fast.expand_slice(&parents, &pw, 0, &mut h);
                    let src = Sources {
                        parents: &parents,
                        pool: &[],
                    };
                    let canon = |entries: Vec<fow_belief::key::Entry>, kind| {
                        let g = group_entries(entries, src, kind);
                        let (s, w) = materialize_entries(&g, src);
                        let mut v: Vec<(String, u64)> = s
                            .iter()
                            .map(|p| p.to_fen())
                            .zip(w.iter().map(|x| x.to_bits()))
                            .collect();
                        v.sort();
                        v
                    };
                    assert_eq!(
                        canon(a.entries, KeyKind::Exact),
                        canon(h.entries, KeyKind::Hash)
                    );
                    compared += 1;
                }
            }
            b.update(&obs);
        }
    }
    assert!(compared > 100);
}

fn run_stream(stream: &[Observation], me: Color, c: &BeliefConfig) -> Belief {
    let mut b = Belief::new(me, c.clone());
    for o in stream {
        b.update(o);
    }
    b
}

fn fingerprint(b: &Belief) -> (Vec<String>, Vec<u64>, BeliefStatus) {
    (
        b.states().iter().map(|s| s.to_fen()).collect(),
        b.weights().iter().map(|w| w.to_bits()).collect(),
        b.status(),
    )
}

/// (b) Determinism: same stream twice, and 1 thread vs 4 threads, give
/// bit-identical states and weights (including after resampling and
/// recovery).
#[test]
fn deterministic_across_runs_and_thread_counts() {
    for (seed, max_states) in [(3u64, 4_000usize), (11, 50_000), (5, 6)] {
        let mut game = Game::new().with_max_plies(60);
        let mut rng = Rng::new(seed);
        let mut streams: [Vec<Observation>; 2] = [vec![], vec![]];
        for c in Color::ALL {
            streams[c.index()].push(game.observation(c));
        }
        while !game.is_over() {
            let side = game.side_to_move();
            let m = pick(&game.observation(side), Mover::Random, &mut rng);
            game.push(m).unwrap();
            for c in Color::ALL {
                streams[c.index()].push(game.observation(c));
            }
        }
        let c = BeliefConfig {
            max_states,
            seed: 42,
            parallel_threshold: 1, // force the parallel paths
            ..BeliefConfig::default()
        };
        for me in Color::ALL {
            let s = &streams[me.index()];
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let a = pool1.install(|| run_stream(s, me, &c));
            let b = pool4.install(|| run_stream(s, me, &c));
            let d = run_stream(s, me, &c);
            let seq = run_stream(
                s,
                me,
                &BeliefConfig {
                    parallel_threshold: usize::MAX,
                    ..c.clone()
                },
            );
            let fa = fingerprint(&a);
            assert_eq!(fa, fingerprint(&b), "1 vs 4 threads, seed {seed}");
            assert_eq!(fa, fingerprint(&d), "default pool, seed {seed}");
            assert_eq!(fa, fingerprint(&seq), "sequential, seed {seed}");
            assert_eq!(a.stats().resamples, b.stats().resamples);
            let m1 = a.marginals();
            let m4 = pool4.install(|| b.marginals());
            assert_eq!(m1, m4);
            assert_eq!(a.entropy().to_bits(), b.entropy().to_bits());
            let s1 = a.sample_seeded(10, 7);
            let s4 = b.sample_seeded(10, 7);
            assert_eq!(s1, s4);
            if max_states >= 50_000 {
                assert_ne!(a.status(), BeliefStatus::Approximate);
            }
        }
    }
}

/// (c) Recovery: with a tiny cap the true state is lost and P empties;
/// recovery must always leave a non-empty P consistent with the current
/// observation.
#[test]
fn recovery_always_nonempty_and_consistent() {
    let mut total_replays = 0;
    let mut total_constraint = 0;
    for (max_states, replays) in [(4usize, 2u32), (16, 0), (64, 1)] {
        let c = BeliefConfig {
            max_states,
            replay_attempts: replays,
            recovery_samples: 64,
            ..BeliefConfig::default()
        };
        for seed in 0..16u64 {
            let mover = if seed % 2 == 0 {
                Mover::Random
            } else {
                Mover::SemiGreedy
            };
            let mut last: Option<[Belief; 2]> = None;
            play(500 + seed, mover, &c, 120, |game, beliefs| {
                for b in beliefs {
                    let obs = game.observation(b.me());
                    if game.is_over() {
                        continue;
                    }
                    assert!(
                        !b.is_empty(),
                        "empty P at ply {} ({:?})",
                        game.ply(),
                        b.stats()
                    );
                    assert!(b.len() <= max_states.max(64));
                    assert_consistent(b, &obs);
                }
                last = Some(beliefs.clone());
            });
            for b in last.unwrap().iter() {
                let st = b.stats();
                total_replays += st.replay_recoveries + st.failed_replays;
                total_constraint += st.constraint_recoveries;
            }
        }
    }
    assert!(total_constraint > 0, "constraint sampling never exercised");
    assert!(total_replays > 0, "replay never exercised");
}

/// Constraint sampling from scratch (an observation stream with a gap
/// forces it) yields states consistent with the observation.
#[test]
fn gap_triggers_constraint_sampling() {
    for seed in 0..20u64 {
        let mut game = Game::new();
        let mut rng = Rng::new(seed);
        for _ in 0..(10 + seed as usize * 3) {
            if game.is_over() {
                break;
            }
            let side = game.side_to_move();
            let m = pick(&game.observation(side), Mover::Random, &mut rng);
            game.push(m).unwrap();
        }
        if game.is_over() {
            continue;
        }
        for me in Color::ALL {
            let mut b = Belief::new(me, cfg(10_000));
            let obs = game.observation(me);
            b.update(&obs); // skips plies
            assert_eq!(b.status(), BeliefStatus::Approximate);
            assert!(!b.is_empty());
            assert_eq!(b.stats().gaps, 1);
            assert_consistent(&b, &obs);
        }
    }
}

/// (e) Regression: 1.e4 from White's view. Before Black's reply |P| = 1;
/// after it, |P| = number of Black replies consistent with White's
/// observation (computed independently).
#[test]
fn e4_regression() {
    let e4 = Move::from_uci("e2e4").unwrap();
    let after_e4 = Position::startpos().after(e4);
    let mut checked = 0;
    for reply in after_e4.legal_moves().iter().copied() {
        for prior in [PriorConfig::default(), PriorConfig::uniform()] {
            let mut game = Game::new();
            let mut b = Belief::new(
                Color::White,
                BeliefConfig {
                    prior,
                    ..BeliefConfig::default()
                },
            );
            b.update(&game.observation(Color::White));
            b.update(&game.observation(Color::White)); // idempotent
            assert_eq!(b.len(), 1);
            game.push(e4).unwrap();
            b.update(&game.observation(Color::White));
            assert_eq!(b.len(), 1);
            assert!(b.is_exact());
            assert!(eval::contains(&b, game.position()));
            game.push(reply).unwrap();
            let obs = game.observation(Color::White);
            b.update(&obs);
            let expected: Vec<Position> = after_e4
                .legal_moves()
                .iter()
                .map(|&m| after_e4.after(m))
                .filter(|c| c.observation(Color::White).same_info(&obs))
                .collect();
            assert_eq!(b.len(), expected.len(), "reply {reply}");
            for e in &expected {
                assert!(b.states().iter().any(|s| s == e));
            }
            assert!(b.is_exact());
            if prior.kind == fow_belief::PriorKind::Uniform {
                for &w in b.weights() {
                    assert!((w - 1.0 / expected.len() as f64).abs() < 1e-12);
                }
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 40);
    // A quiet reply in the fog: 1.e4 h6 leaves many candidates.
    let mut game = Game::new();
    let mut b = Belief::new(Color::White, BeliefConfig::default());
    game.push(e4).unwrap();
    b.update(&game.observation(Color::White));
    game.push(Move::from_uci("h7h6").unwrap()).unwrap();
    b.update(&game.observation(Color::White));
    assert!(b.len() > 10, "{}", b.len());
    let e = b.entropy();
    assert!(e > 0.0 && e <= (b.len() as f64).ln() + 1e-12);
}

/// Black's view: belief after White's first move.
#[test]
fn black_first_reply_counts() {
    for first in ["e2e4", "g1f3", "a2a3", "d2d4"] {
        let m = Move::from_uci(first).unwrap();
        let mut game = Game::new();
        let mut b = Belief::new(Color::Black, BeliefConfig::default());
        b.update(&game.observation(Color::Black));
        game.push(m).unwrap();
        let obs = game.observation(Color::Black);
        b.update(&obs);
        let start = Position::startpos();
        let expected = start
            .legal_moves()
            .iter()
            .filter(|&&mm| start.after(mm).observation(Color::Black).same_info(&obs))
            .count();
        assert_eq!(b.len(), expected, "{first}");
        assert!(eval::contains(&b, game.position()));
    }
}

/// Marginals are probabilities and agree with the states.
#[test]
fn marginals_and_sampling() {
    let c = cfg(50_000);
    play(77, Mover::Random, &c, 30, |game, beliefs| {
        for b in beliefs {
            if b.is_empty() {
                continue;
            }
            let m = b.marginals();
            for sq in 0..64 {
                let occ: f64 = m.enemy_occupied(sq);
                let own = (b.states()[0].occupancy(b.me()) >> sq) & 1 == 1;
                let total = occ + m.empty[sq] + if own { 1.0 } else { 0.0 };
                assert!((total - 1.0).abs() < 1e-9, "sq {sq}: {total}");
            }
            let mut rng = Rng::new(game.ply() as u64);
            let k = 5.min(b.len());
            let s = b.sample(k, &mut rng);
            assert_eq!(s.len(), k);
            for i in 0..s.len() {
                for j in 0..i {
                    assert_ne!(s[i].0, s[j].0);
                }
            }
        }
    });
}

/// Starting from a public FEN position (the second one gives Black 18
/// pieces, exercising the hash-key fallback of White's belief).
#[test]
fn from_fen_start() {
    for (fen, seed) in [
        (
            "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            0u64,
        ),
        (
            "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            1,
        ),
        (
            "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            2,
        ),
        (
            "rnbqkbnr/pppppppp/pp6/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            3,
        ),
        (
            "rnbqkbnr/pppppppp/pp6/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            4,
        ),
        (
            "rnbqkbnr/pppppppp/pp6/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            5,
        ),
    ] {
        let start = Position::from_fen(fen).unwrap();
        let mut game = Game::from_fen(fen).unwrap().with_max_plies(40);
        let mut rng = Rng::new(seed);
        let mut bs = [
            Belief::from_start_position(Color::White, start.clone(), cfg(50_000)),
            Belief::from_start_position(Color::Black, start.clone(), cfg(50_000)),
        ];
        while !game.is_over() {
            let side = game.side_to_move();
            let m = pick(&game.observation(side), Mover::SemiGreedy, &mut rng);
            game.push(m).unwrap();
            for b in bs.iter_mut() {
                let obs = game.observation(b.me());
                b.update(&obs);
                if !game.is_over() {
                    assert_consistent(b, &obs);
                }
                if b.is_exact() {
                    assert!(eval::contains(b, game.position()));
                }
            }
        }
    }
}

/// Expansion of the belief's parents with the three strategies of
/// [`ExpandCtx`]: `fast` (exact move-level decisions from the parent's
/// sensitivity set, the default), the per-move prefilter without it, and
/// the naive build-every-child check. All three must produce the same
/// entries (keys, parents, moves, weight bits).
fn compare_strategies(parents: &[Position], pw: &[f64], obs: &Observation) -> (u64, u64, u64) {
    let uniform = UniformPrior;
    let soft = PriorConfig::default().build();
    let enemy = !obs.observer;
    let kind = if parents
        .iter()
        .all(|p| p.occupancy(enemy).count_ones() <= 16)
    {
        KeyKind::Exact
    } else {
        KeyKind::Hash
    };
    let key = |b: &Batch| {
        b.entries
            .iter()
            .map(|e| (e.a, e.b, e.k, e.w.to_bits()))
            .collect::<Vec<_>>()
    };
    let (mut acc, mut rej, mut built) = (0, 0, 0);
    for pr in [&uniform as &dyn fow_belief::MovePrior, soft.as_ref()] {
        let mut runs = Vec::new();
        for (fast, naive) in [(true, false), (false, false), (false, true)] {
            let mut ctx = ExpandCtx::new(obs, pr);
            ctx.key_kind = kind;
            ctx.fast = fast;
            ctx.naive = naive;
            let mut b = Batch::default();
            ctx.expand_slice(parents, pw, 0, &mut b);
            runs.push(b);
        }
        assert_eq!(
            key(&runs[0]),
            key(&runs[1]),
            "fast vs prefilter, ply {}",
            obs.ply
        );
        assert_eq!(
            key(&runs[0]),
            key(&runs[2]),
            "fast vs naive, ply {}",
            obs.ply
        );
        assert_eq!(runs[0].counts.consistent, runs[2].counts.consistent);
        assert!(runs[0].counts.built <= runs[1].counts.built);
        assert!(runs[1].counts.built <= runs[2].counts.built);
        acc += runs[0].counts.fast_accepted;
        rej += runs[0].counts.fast_rejected;
        built += runs[0].counts.built;
    }
    (acc, rej, built)
}

/// The fast path is exact on positions with castling rights, en-passant
/// chances, promotions, many sliders and (last FEN) more than 16 enemy
/// pieces (hash keys), from both sides' views.
#[test]
fn fast_path_matches_full_check_on_diverse_positions() {
    let fens = [
        "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/PPP5/8/8/8/8/5ppp/4K3 w - - 0 1",
        "4k3/2p1p3/8/3P1P2/8/8/8/4K3 b - - 0 1",
        "rnbqkbnr/pp1p1ppp/8/2pPp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 3",
        "rnbqkbnr/pppppppp/pp6/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ];
    let (mut acc, mut rej, mut built, mut compared) = (0, 0, 0, 0);
    for (fi, fen) in fens.iter().enumerate() {
        for seed in 0..4u64 {
            let start = Position::from_fen(fen).unwrap();
            let me = if seed % 2 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let mut game = Game::from_fen(fen).unwrap().with_max_plies(50);
            let mut rng = Rng::new(seed * 31 + fi as u64);
            let mut b = Belief::from_start_position(me, start, cfg(20_000));
            b.update(&game.observation(me));
            let mover = if seed < 2 {
                Mover::Random
            } else {
                Mover::SemiGreedy
            };
            while !game.is_over() {
                let side = game.side_to_move();
                let m = pick(&game.observation(side), mover, &mut rng);
                let parents: Vec<Position> = b.states().to_vec();
                let pw: Vec<f64> = b.weights().to_vec();
                game.push(m).unwrap();
                let obs = game.observation(me);
                if side != me && !parents.is_empty() {
                    let (a, r, n) = compare_strategies(&parents, &pw, &obs);
                    acc += a;
                    rej += r;
                    built += n;
                    compared += 1;
                }
                b.update(&obs);
                if b.is_exact() {
                    assert!(eval::contains(&b, game.position()), "{fen} seed {seed}");
                }
            }
        }
    }
    assert!(compared > 100, "{compared}");
    assert!(acc > 0 && rej > 0 && built > 0, "{acc} {rej} {built}");
}

/// Belief options of the "rich" configuration: delayed resampling,
/// lookback regrowth and replays.
fn rich_cfgs() -> Vec<BeliefConfig> {
    vec![
        BeliefConfig {
            max_states: 300,
            max_parents: Some(100),
            lookback: 2,
            replay_attempts: 1,
            max_total_replays: 2,
            recovery_samples: 64,
            ..BeliefConfig::default()
        },
        BeliefConfig {
            max_states: 40,
            lookback: 3,
            lookback_parents: Some(40),
            lookback_states: Some(200),
            max_total_lookbacks: 20,
            recovery_samples: 32,
            ..BeliefConfig::default()
        },
        BeliefConfig {
            max_states: 2_000,
            max_parents: Some(500),
            lookback: 1,
            ..BeliefConfig::default()
        },
    ]
}

/// With the optional features on, P is never empty, every state is
/// consistent with the latest observation, |P| respects the cap, and an
/// exact belief contains the truth. The features are exercised.
#[test]
fn rich_options_nonempty_consistent_and_exact_contains_truth() {
    let mut rejuvenations = 0;
    let mut tried = 0;
    let mut constraint = 0;
    for (ci, c) in rich_cfgs().into_iter().enumerate() {
        for seed in 0..8u64 {
            let mover = if seed % 2 == 0 {
                Mover::Random
            } else {
                Mover::SemiGreedy
            };
            let mut last: Option<[Belief; 2]> = None;
            play(
                900 + seed + 100 * ci as u64,
                mover,
                &c,
                120,
                |game, beliefs| {
                    for b in beliefs {
                        if game.is_over() {
                            continue;
                        }
                        let obs = game.observation(b.me());
                        assert!(
                            !b.is_empty(),
                            "empty P at ply {} ({:?})",
                            game.ply(),
                            b.stats()
                        );
                        assert!(b.len() <= c.max_states.max(c.recovery_samples));
                        assert_consistent(b, &obs);
                        if b.is_exact() {
                            assert!(eval::contains(b, game.position()));
                        }
                    }
                    last = Some(beliefs.clone());
                },
            );
            for b in last.unwrap().iter() {
                let st = b.stats();
                rejuvenations += st.rejuvenations;
                tried += st.rejuvenations + st.failed_rejuvenations;
                constraint += st.constraint_recoveries;
            }
        }
    }
    assert!(tried > 0 && rejuvenations > 0, "lookback never exercised");
    assert!(constraint > 0, "constraint recovery never exercised");
}

/// The optional features are deterministic: identical streams give
/// bit-identical beliefs for 1 vs 4 threads and the sequential path.
#[test]
fn rich_options_deterministic_across_thread_counts() {
    for seed in [3u64, 8, 21] {
        let mut game = Game::new().with_max_plies(80);
        let mut rng = Rng::new(seed);
        let mut streams: [Vec<Observation>; 2] = [vec![], vec![]];
        for c in Color::ALL {
            streams[c.index()].push(game.observation(c));
        }
        while !game.is_over() {
            let side = game.side_to_move();
            let mover = if seed % 2 == 0 {
                Mover::Random
            } else {
                Mover::SemiGreedy
            };
            let m = pick(&game.observation(side), mover, &mut rng);
            game.push(m).unwrap();
            for c in Color::ALL {
                streams[c.index()].push(game.observation(c));
            }
        }
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for base in rich_cfgs() {
            let c = BeliefConfig {
                seed: 77 + seed,
                parallel_threshold: 1,
                ..base
            };
            for me in Color::ALL {
                let s = &streams[me.index()];
                let a = pool1.install(|| run_stream(s, me, &c));
                let b = pool4.install(|| run_stream(s, me, &c));
                let seq = run_stream(
                    s,
                    me,
                    &BeliefConfig {
                        parallel_threshold: usize::MAX,
                        ..c.clone()
                    },
                );
                let fa = fingerprint(&a);
                assert_eq!(fa, fingerprint(&b), "1 vs 4 threads, seed {seed}");
                assert_eq!(fa, fingerprint(&seq), "sequential, seed {seed}");
                let (sa, sb) = (a.stats(), b.stats());
                assert_eq!(sa.resamples, sb.resamples);
                assert_eq!(sa.rejuvenations, sb.rejuvenations);
                assert_eq!(sa.constraint_recoveries, sb.constraint_recoveries);
            }
        }
    }
}

// ------------------------------------------------------------- mixtures

use fow_belief::{MixtureComponent, MixtureSpec, RichWeights, NUM_RICH, RICH_NAMES};

fn leak_spec(comps: Vec<MixtureComponent>, floor: f64, rate: f64) -> &'static MixtureSpec {
    Box::leak(Box::new(MixtureSpec {
        components: Box::leak(comps.into_boxed_slice()),
        floor,
        rate,
    }))
}

fn random_streams(seed: u64, mover: Mover, plies: u32) -> [Vec<Observation>; 2] {
    let mut game = Game::new().with_max_plies(plies);
    let mut rng = Rng::new(seed);
    let mut streams: [Vec<Observation>; 2] = [vec![], vec![]];
    for c in Color::ALL {
        streams[c.index()].push(game.observation(c));
    }
    while !game.is_over() {
        let side = game.side_to_move();
        let m = pick(&game.observation(side), mover, &mut rng);
        game.push(m).unwrap();
        for c in Color::ALL {
            streams[c.index()].push(game.observation(c));
        }
    }
    streams
}

/// A mixture of identical components is exactly the single model (states
/// and weights bit-identical, also through resampling and recovery), and
/// its weights never move.
#[test]
fn mixture_of_identical_components_is_the_single_model() {
    let w = RichWeights::default().0;
    let comp = |name, weight| MixtureComponent {
        name,
        rich: w,
        epsilon: 0.04,
        weight,
    };
    let spec = leak_spec(vec![comp("a", 0.25), comp("b", 0.75)], 0.0, 1.0);
    for (seed, max_states) in [(4u64, 3_000usize), (9, 50_000), (13, 40)] {
        let streams = random_streams(seed, Mover::SemiGreedy, 70);
        let base = BeliefConfig {
            max_states,
            max_parents: Some(max_states / 2 + 1),
            lookback: 1,
            seed: 5,
            ..BeliefConfig::default()
        };
        let single = BeliefConfig {
            prior: PriorConfig::rich(w, 0.04),
            ..base.clone()
        };
        let mixed = BeliefConfig {
            prior: PriorConfig::mixture(spec),
            ..base.clone()
        };
        for me in Color::ALL {
            let a = run_stream(&streams[me.index()], me, &single);
            let b = run_stream(&streams[me.index()], me, &mixed);
            assert_eq!(fingerprint(&a), fingerprint(&b), "seed {seed} {me:?}");
            assert!(a.mixture_weights().is_empty());
            let mw = b.mixture_weights();
            assert_eq!(mw.len(), 2);
            assert!((mw[0] - 0.25).abs() < 1e-12 && (mw[1] - 0.75).abs() < 1e-12);
        }
    }
}

/// The mixture moves towards the component that explains the observations:
/// against a capturing opponent a capture-loving model gains weight over
/// the uniform one, against a random mover it gains less. Deterministic
/// for any thread count.
#[test]
fn mixture_adapts_and_is_deterministic() {
    let mut greedy = [0.0; NUM_RICH];
    let ix = |n: &str| RICH_NAMES.iter().position(|&x| x == n).unwrap();
    greedy[ix("capture_value")] = 2.0;
    greedy[ix("king_capture")] = 10.0;
    greedy[ix("free_capture")] = 1.0;
    let spec = leak_spec(
        vec![
            MixtureComponent {
                name: "uniform",
                rich: [0.0; NUM_RICH],
                epsilon: 0.0,
                weight: 0.5,
            },
            MixtureComponent {
                name: "greedy",
                rich: greedy,
                epsilon: 0.02,
                weight: 0.5,
            },
        ],
        0.0,
        1.0,
    );
    let c = BeliefConfig {
        max_states: 20_000,
        seed: 3,
        prior: PriorConfig::mixture(spec),
        parallel_threshold: 1,
        ..BeliefConfig::default()
    };
    let mut mean = [0.0f64; 2];
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for (mi, mover) in [Mover::Random, Mover::SemiGreedy].into_iter().enumerate() {
        for seed in 0..6u64 {
            let streams = random_streams(100 + seed, mover, 60);
            for me in Color::ALL {
                let s = &streams[me.index()];
                let a = pool1.install(|| run_stream(s, me, &c));
                let b = pool4.install(|| run_stream(s, me, &c));
                assert_eq!(fingerprint(&a), fingerprint(&b));
                let (wa, wb) = (a.mixture_weights(), b.mixture_weights());
                assert_eq!(
                    wa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    wb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert!((wa.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                mean[mi] += wa[1] / 12.0;
            }
        }
    }
    assert!(
        mean[1] > mean[0] + 0.2,
        "greedy-model weight vs random {:.3}, vs semi-greedy {:.3}",
        mean[0],
        mean[1]
    );
    assert!(mean[1] > 0.5, "{mean:?}");
}
