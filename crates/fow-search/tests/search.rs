//! Integration tests for fow-search (`cargo test -p fow-search --release`).

use std::collections::HashMap;

use fow_core::rng::Rng;
use fow_core::{Color, Move, PieceKind, Position, START_FEN};
use fow_search::{
    evaluate, is_mate_score, mate_ply_shift, oracle, see, SearchConfig, SearchLimits, Searcher,
    INF, MATE, MATE_BOUND,
};

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|e| panic!("{e}"))
}

fn mv(s: &str) -> Move {
    Move::from_uci(s).unwrap()
}

fn searcher() -> Searcher {
    Searcher::new(SearchConfig {
        tt_mb: 8,
        ..SearchConfig::default()
    })
}

fn play(moves: &[&str]) -> Position {
    let mut p = Position::startpos();
    for m in moves {
        let m = mv(m);
        assert!(p.is_legal(m), "{m} illegal in {}", p.to_fen());
        p.make_move(m);
    }
    p
}

/// Positions reached by random FoW playouts with both kings on the board.
/// Includes positions where a king is attacked or capturable.
fn random_positions(n: usize, seed: u64, max_plies: usize) -> Vec<Position> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut p = Position::startpos();
        let plies = rng.below(max_plies) + 1;
        let mut ok = true;
        for _ in 0..plies {
            let moves = p.legal_moves();
            if moves.is_empty() {
                ok = false;
                break;
            }
            p.make_move(moves[rng.below(moves.len())]);
            if p.king_square(Color::White).is_none() || p.king_square(Color::Black).is_none() {
                ok = false;
                break;
            }
        }
        if ok && !p.legal_moves().is_empty() {
            out.push(p);
        }
    }
    out
}

fn king_attacked(p: &Position, c: Color) -> bool {
    match p.king_square(c) {
        Some(k) => p.attacks_square(!c, k),
        None => true,
    }
}

// ---------------------------------------------------------------------
// King captures
// ---------------------------------------------------------------------

#[test]
fn king_capture_in_one_is_found() {
    // White queen on a4, black king on e8, diagonal open.
    let p = pos("rnbqkbnr/ppp1pppp/8/8/Q7/8/PP1PPPPP/RNB1KBNR w KQkq - 0 1");
    let mut s = searcher();
    for depth in 1..=4 {
        let r = s.search(&p, &SearchLimits::fixed_depth(depth));
        assert_eq!(r.best_move, Some(mv("a4e8")));
        assert_eq!(r.score, MATE);
        assert_eq!(r.pv.first(), Some(&mv("a4e8")));
    }
    let scores = s.score_root_moves(&p, 2);
    let kc: HashMap<Move, i32> = scores.into_iter().collect();
    assert_eq!(kc[&mv("a4e8")], MATE);
    // A non-capturing move that keeps the attack still wins one move later
    // at best; every non-capturing move scores below MATE.
    assert!(kc.iter().all(|(&m, &v)| m == mv("a4e8") || v < MATE - 1));

    // One move before: white to move can capture next turn whatever black
    // does -> the capture becomes available at ply 2.
    let p = pos("7k/6pp/8/8/8/8/5PPP/R5K1 w - - 0 1");
    let r = s.search(&p, &SearchLimits::fixed_depth(3));
    assert_eq!(r.best_move, Some(mv("a1a8")));
    assert_eq!(r.score, MATE - 2);
}

#[test]
fn fow_game_c4_d5_qa4_d4_qxe8() {
    // DESIGN.md §8 regression: 1.c4 d5 2.Qa4 d4?? 3.Qxe8 (king capture
    // through the fog).
    let p = play(&["c2c4", "d7d5", "d1a4", "d5d4"]);
    let mut s = searcher();
    let r = s.search(&p, &SearchLimits::fixed_depth(4));
    assert_eq!(r.best_move, Some(mv("a4e8")));
    assert_eq!(r.score, MATE);
    s.clear();
    assert_eq!(
        oracle::choose_move(&mut s, &p, &SearchLimits::fixed_depth(3)),
        mv("a4e8")
    );

    // Black to move after 2.Qa4: every move that leaves e8 attacked (like
    // 2...d4??) is a forced loss; blocking/escaping moves are not.
    let p = play(&["c2c4", "d7d5", "d1a4"]);
    for depth in 1..=3 {
        let scores = s.score_root_moves(&p, depth);
        let map: HashMap<Move, i32> = scores.iter().copied().collect();
        assert_eq!(map[&mv("d5d4")], -(MATE - 1));
        for (m, v) in scores {
            if king_attacked(&p.after(m), Color::Black) {
                assert_eq!(v, -(MATE - 1), "{m} depth {depth}");
            } else {
                assert!(!is_mate_score(v), "{m} depth {depth}: {v}");
            }
        }
    }
    let r = s.search(&p, &SearchLimits::fixed_depth(4));
    let best = r.best_move.unwrap();
    assert!(!king_attacked(&p.after(best), Color::Black), "{best}");
}

#[test]
fn king_left_en_prise_is_punished() {
    // White king on e1 attacked by the rook on e8 along the open e-file.
    let p = pos("4r1k1/5ppp/8/8/8/8/3P1PPP/2B1K1NR w K - 0 1");
    assert!(king_attacked(&p, Color::White));
    let mut s = searcher();
    for depth in 2..=4 {
        let scores = s.score_root_moves(&p, depth);
        let mut saving = 0;
        for (m, v) in scores {
            if king_attacked(&p.after(m), Color::White) {
                assert_eq!(v, -(MATE - 1), "{m} depth {depth}");
            } else {
                saving += 1;
                assert!(v > -MATE_BOUND, "{m} depth {depth}: {v}");
            }
        }
        assert!(saving > 0);
    }
    let r = s.search(&p, &SearchLimits::fixed_depth(5));
    assert!(!king_attacked(&p.after(r.best_move.unwrap()), Color::White));
    assert!(!is_mate_score(r.score));
}

// ---------------------------------------------------------------------
// Simple tactics
// ---------------------------------------------------------------------

#[test]
fn wins_hanging_queen() {
    let p = pos("rnb1kbnr/pppp1ppp/8/4q3/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1");
    let mut s = searcher();
    for depth in [1, 3, 5] {
        s.clear();
        let r = s.search(&p, &SearchLimits::fixed_depth(depth));
        assert_eq!(r.best_move, Some(mv("f3e5")), "depth {depth}");
        assert!(r.score > 700, "depth {depth}: {}", r.score);
    }
}

#[test]
fn knight_fork_wins_the_queen() {
    // Nc7 attacks the king (which must move) and the queen on a6.
    let p = pos("4k3/8/q7/3N4/8/8/8/7K w - - 0 1");
    let mut s = searcher();
    for depth in [3, 4, 6] {
        s.clear();
        let r = s.search(&p, &SearchLimits::fixed_depth(depth));
        assert_eq!(r.best_move, Some(mv("d5c7")), "depth {depth}");
        assert!(r.score > 200, "depth {depth}: {}", r.score);
    }
    let scores: HashMap<Move, i32> = s.score_root_moves(&p, 3).into_iter().collect();
    let best = scores.values().copied().max().unwrap();
    assert_eq!(scores[&mv("d5c7")], best);
    assert!(scores
        .iter()
        .all(|(&m, &v)| m == mv("d5c7") || v < best - 300));
}

#[test]
fn two_move_king_capture_combination() {
    // Philidor: 1.Qg8+! Rxg8 (Kxg8 Nxg8) 2.Nf7 and the h8 king is lost:
    // white captures it at ply 4.
    let p = pos("r6k/6pp/7N/8/2Q5/8/5PPP/6K1 w - - 0 1");
    let mut s = searcher();
    for depth in [4, 5, 6] {
        s.clear();
        let r = s.search(&p, &SearchLimits::fixed_depth(depth));
        assert_eq!(r.best_move, Some(mv("c4g8")), "depth {depth}");
        assert_eq!(r.score, MATE - 4, "depth {depth}");
        assert_eq!(&r.pv[..3], &[mv("c4g8"), mv("a8g8"), mv("h6f7")]);
    }
    let scores: HashMap<Move, i32> = s.score_root_moves(&p, 4).into_iter().collect();
    assert_eq!(scores[&mv("c4g8")], MATE - 4);
    assert!(scores
        .iter()
        .all(|(&m, &v)| m == mv("c4g8") || v < MATE - 4));
}

// ---------------------------------------------------------------------
// Quiescence
// ---------------------------------------------------------------------

#[test]
fn quiescence_never_stands_pat_with_king_attacked() {
    // White is a queen and two rooks up, and could capture on c6, but the
    // black rook on e1 attacks the h1 king and nothing saves it: standing
    // pat (or captures only) would say "+2000", the truth is "lost".
    let p = pos("2Q5/RR6/2p5/7k/8/8/6PP/4r2K w - - 0 1");
    assert!(king_attacked(&p, Color::White));
    assert!(evaluate(&p) > 1500);
    let mut s = searcher();
    assert_eq!(s.qsearch_score(&p), -(MATE - 1));
    for depth in 0..=3 {
        assert_eq!(s.exact_score(&p, depth), -(MATE - 1), "depth {depth}");
    }

    // With a rook that can capture the attacker the king is saved, and
    // quiescence finds it (Rxe1 is a capture, but Kg1-style escapes and
    // blocks are quiet moves that captures-only quiescence would miss).
    let p = pos("2Q5/1R6/2p5/7k/8/8/4R1PP/4r2K w - - 0 1");
    let v = s.qsearch_score(&p);
    assert!(!is_mate_score(v) && v > 1500, "{v}");
    // Only the quiet king step Kh2 saves the king: quiescence must find it
    // and its value is exactly that of the position after Kh2.
    let p = pos("2Q5/RR6/2p5/7k/8/8/6P1/4r2K w - - 0 1");
    let v = s.qsearch_score(&p);
    let after = -s.qsearch_score(&p.after(mv("h1h2")));
    assert_eq!(v, after);
    assert!(v > 1500, "{v}");

    // Not in danger: quiescence of a quiet position is the static eval.
    let start = Position::startpos();
    assert_eq!(s.qsearch_score(&start), evaluate(&start));
}

#[test]
fn quiescence_resolves_capture_sequences() {
    // A hanging queen is "won" by quiescence alone.
    let p = pos("rnb1kbnr/pppp1ppp/8/4q3/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1");
    let mut s = searcher();
    assert!(s.qsearch_score(&p) > evaluate(&p) + 700);
}

#[test]
fn see_values() {
    // Pawn takes knight defended by a pawn: +300 -100.
    let p = pos("4k3/8/3p4/4n3/3P4/8/8/4K3 w - - 0 1");
    assert_eq!(see(&p, mv("d4e5")), 200);
    // Queen takes pawn defended by pawn: -800.
    let p = pos("4k3/8/3p4/4p3/8/8/4Q3/4K3 w - - 0 1");
    assert_eq!(see(&p, mv("e2e5")), 100 - 900);
    // Doubled rooks (x-ray) win a rook defended once: +500 -500 +500.
    let p = pos("3r3k/3r4/8/8/8/8/3R4/3RK3 w - - 0 1");
    assert_eq!(see(&p, mv("d2d7")), 500);
    // ... but the king adds a defender: +500 -500 +500 -500.
    let p = pos("3rk3/3r4/8/8/8/8/3R4/3RK3 w - - 0 1");
    assert_eq!(see(&p, mv("d2d7")), 0);
    // A king may not recapture onto a defended square (it would be
    // captured): Bxe7 just wins the pawn.
    let p = pos("4k3/4p3/5B2/8/8/4R3/8/4K3 w - - 0 1");
    assert_eq!(see(&p, mv("f6e7")), 100);
    // Undefended square: the king recaptures.
    let p = pos("4k3/4p3/5B2/8/8/8/8/R3K3 w - - 0 1");
    assert_eq!(see(&p, mv("f6e7")), 100 - 300);
}

// ---------------------------------------------------------------------
// Exactness of score_root_moves
// ---------------------------------------------------------------------

/// Independent reference: plain fail-hard-free alpha-beta in generation
/// order, no transposition table, no move ordering, no PVS, no evasion
/// filtering. Implements the same tree definition (king capture at node
/// entry, danger extension, quiescence with evasions / SEE pruning).
struct Reference {
    cfg: SearchConfig,
}

impl Reference {
    fn negamax(&self, p: &Position, depth: i32, mut alpha: i32, beta: i32, ply: i32) -> i32 {
        if depth <= 0 {
            return self.qsearch(p, alpha, beta, ply, 0);
        }
        let us = p.side_to_move();
        let ok = p.king_square(us).unwrap();
        let tk = p.king_square(!us).unwrap();
        if p.attacks_square(us, tk) {
            return MATE - ply;
        }
        let danger = p.attacks_square(!us, ok);
        let ext = (danger && depth <= self.cfg.danger_extension_depth as i32) as i32;
        let moves = p.legal_moves();
        if moves.is_empty() {
            return 0;
        }
        let mut best = -INF;
        for &m in moves.iter() {
            let v = -self.negamax(&p.after(m), depth - 1 + ext, -beta, -alpha, ply + 1);
            best = best.max(v);
            alpha = alpha.max(v);
            if alpha >= beta {
                break;
            }
        }
        best
    }

    fn qsearch(&self, p: &Position, mut alpha: i32, beta: i32, ply: i32, qply: u32) -> i32 {
        let us = p.side_to_move();
        let ok = p.king_square(us).unwrap();
        let tk = p.king_square(!us).unwrap();
        if p.attacks_square(us, tk) {
            return MATE - ply;
        }
        let danger = p.attacks_square(!us, ok);
        let evasion = danger && qply < self.cfg.qs_evasion_plies;
        let mut best = -INF;
        let moves: Vec<Move> = if evasion {
            p.legal_moves().to_vec()
        } else {
            best = evaluate(p);
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
            p.legal_moves()
                .iter()
                .copied()
                .filter(|&m| {
                    (p.is_capture(m) && matches!(m.promo, None | Some(PieceKind::Queen)))
                        || m.promo == Some(PieceKind::Queen)
                })
                .collect()
        };
        if evasion && moves.is_empty() {
            return 0;
        }
        for m in moves {
            let child = p.after(m);
            if !evasion && self.cfg.qs_see_pruning && m.promo.is_none() {
                if let (Some(a), Some(v)) = (p.piece_at(m.from), p.piece_at(m.to)) {
                    if SEE[a.kind.index()] > SEE[v.kind.index()]
                        && see(p, m) < 0
                        && !child.attacks_square(us, tk)
                    {
                        continue;
                    }
                }
            }
            let v = -self.qsearch(&child, -beta, -alpha, ply + 1, qply + 1);
            best = best.max(v);
            alpha = alpha.max(v);
            if alpha >= beta {
                break;
            }
        }
        best
    }

    /// Root move scores at `depth` (children at ply 1).
    fn root_scores(&self, p: &Position, depth: u32) -> Vec<(Move, i32)> {
        p.legal_moves()
            .iter()
            .map(|&m| {
                let v = if p.captures_king(m) {
                    MATE
                } else {
                    -self.negamax(&p.after(m), depth as i32 - 1, -INF, INF, 1)
                };
                (m, v)
            })
            .collect()
    }
}

const SEE: [i32; 6] = [100, 300, 300, 500, 900, 20000];

#[test]
fn score_root_moves_matches_independent_reference() {
    let cfg = SearchConfig::default();
    let reference = Reference { cfg: cfg.clone() };
    let mut s = Searcher::new(cfg);
    let positions = random_positions(60, 2024, 60);
    let mut checked = 0;
    let mut mates = 0;
    for (i, p) in positions.iter().enumerate() {
        let max_depth = if i % 3 == 0 { 3 } else { 2 };
        for depth in 1..=max_depth {
            let got = s.score_root_moves(p, depth);
            let want = reference.root_scores(p, depth);
            assert_eq!(got, want, "depth {depth} fen {}", p.to_fen());
            checked += got.len();
            mates += got.iter().filter(|(_, v)| is_mate_score(*v)).count();
        }
    }
    assert!(checked > 2000, "{checked}");
    assert!(mates > 50, "too few king-capture scores exercised: {mates}");
}

#[test]
fn score_root_moves_equals_standalone_full_window_search_of_each_child() {
    let mut s = searcher();
    let mut fresh = searcher();
    let positions = random_positions(80, 77, 80);
    let mut checked = 0;
    for p in &positions {
        for depth in 1..=3u32 {
            let scores = s.score_root_moves(p, depth);
            // Root moves in legal-move order.
            let order: Vec<Move> = scores.iter().map(|&(m, _)| m).collect();
            assert_eq!(order, p.legal_moves().to_vec());
            for (m, v) in scores {
                if p.captures_king(m) {
                    assert_eq!(v, MATE);
                    continue;
                }
                fresh.clear();
                let child = fresh.exact_score(&p.after(m), depth - 1);
                assert_eq!(
                    v,
                    -mate_ply_shift(child, 1),
                    "{m} depth {depth} fen {}",
                    p.to_fen()
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 5000, "{checked}");
}

#[test]
fn score_root_moves_margin_is_exact_near_the_top_and_bounds_the_rest() {
    let mut s = searcher();
    let mut exact = searcher();
    let positions = random_positions(80, 91, 80);
    let (mut checked, mut bounded) = (0, 0);
    for p in &positions {
        for depth in 1..=2u32 {
            let want = exact.score_root_moves(p, depth);
            for margin in [60, 250] {
                s.clear();
                let got = s.score_root_moves_margin(p, depth, margin);
                let best = want.iter().map(|x| x.1).max().unwrap();
                assert_eq!(got.len(), want.len());
                for (&(m, v, ex), &(m2, t)) in got.iter().zip(&want) {
                    assert_eq!(m, m2);
                    if ex {
                        assert_eq!(v, t, "{m} depth {depth} fen {}", p.to_fen());
                    } else {
                        bounded += 1;
                        assert!(v >= t, "not an upper bound: {m} {v} < {t}");
                        assert!(v <= best - margin, "{m} {v} best {best}");
                    }
                    if t > best - margin {
                        assert!(ex, "{m} within the margin but not exact");
                    }
                    checked += 1;
                }
                // Reproducible on a cleared searcher; all exact with an
                // infinite margin.
                s.clear();
                assert_eq!(got, s.score_root_moves_margin(p, depth, margin));
            }
            let all = s.score_root_moves_margin(p, depth, INF);
            let all: Vec<(Move, i32)> = all
                .iter()
                .map(|&(m, v, e)| {
                    assert!(e);
                    (m, v)
                })
                .collect();
            assert_eq!(all, want);
        }
    }
    assert!(checked > 5000, "{checked}");
    assert!(bounded > 1000, "{bounded}");
}

#[test]
fn score_root_moves_does_not_depend_on_searcher_state() {
    let positions = random_positions(30, 5, 50);
    let mut warm = searcher();
    // Pollute the table, killers and history with unrelated searches.
    warm.search(
        &pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
        &SearchLimits::fixed_depth(6),
    );
    let mut cold = searcher();
    for p in &positions {
        for depth in 1..=3 {
            let a = warm.score_root_moves(p, depth);
            cold.clear();
            let b = cold.score_root_moves(p, depth);
            assert_eq!(a, b, "{}", p.to_fen());
        }
    }
}

#[test]
fn score_root_moves_is_colour_symmetric() {
    let mut s = searcher();
    for p in random_positions(30, 99, 60) {
        let q = pos(&mirror_fen(&p.to_fen()));
        for depth in 1..=3 {
            let a: HashMap<Move, i32> = s.score_root_moves(&p, depth).into_iter().collect();
            let b: HashMap<Move, i32> = s
                .score_root_moves(&q, depth)
                .into_iter()
                .map(|(m, v)| (mirror_move(m), v))
                .collect();
            assert_eq!(a, b, "depth {depth} fen {}", p.to_fen());
        }
    }
}

// ---------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------

#[test]
fn search_is_deterministic() {
    let mut fens: Vec<String> = vec![
        START_FEN.to_string(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1".to_string(),
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8".to_string(),
    ];
    fens.extend(random_positions(10, 31337, 40).iter().map(|p| p.to_fen()));
    let mut a = searcher();
    let mut b = searcher();
    for fen in &fens {
        let p = pos(fen);
        for limits in [
            SearchLimits::fixed_depth(5),
            SearchLimits::fixed_nodes(20_000),
        ] {
            // Fresh searcher vs. a cleared, previously used one.
            let mut fresh = searcher();
            let r0 = fresh.search(&p, &limits);
            a.clear();
            let r1 = a.search(&p, &limits);
            b.clear();
            b.search(&Position::startpos(), &SearchLimits::fixed_depth(4));
            b.clear();
            let r2 = b.search(&p, &limits);
            for r in [&r1, &r2] {
                assert_eq!(r.best_move, r0.best_move, "{fen}");
                assert_eq!(r.score, r0.score, "{fen}");
                assert_eq!(r.depth, r0.depth, "{fen}");
                assert_eq!(r.nodes, r0.nodes, "{fen}");
                assert_eq!(r.pv, r0.pv, "{fen}");
                assert_eq!(r.seldepth, r0.seldepth, "{fen}");
            }
            let srm0 = {
                fresh.clear();
                let v = fresh.score_root_moves(&p, 3);
                (v, fresh.nodes())
            };
            a.clear();
            let srm1 = (a.score_root_moves(&p, 3), a.nodes());
            assert_eq!(srm0, srm1, "{fen}");
        }
    }
}

#[test]
fn node_and_time_limits() {
    let p = pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    let mut s = searcher();
    let r = s.search(&p, &SearchLimits::fixed_nodes(50_000));
    assert!(r.best_move.is_some());
    assert!(r.depth >= 1);
    assert!(r.stopped);
    // The node limit is enforced (iteration 1 is always completed, and is
    // tiny here).
    assert!(r.nodes <= 50_000 + 1, "{}", r.nodes);
    assert!(p.is_legal(r.best_move.unwrap()));

    // A tiny node budget still completes depth 1 and returns a move.
    s.clear();
    let r = s.search(&p, &SearchLimits::fixed_nodes(1));
    assert_eq!(r.depth, 1);
    assert!(r.best_move.is_some());

    // Time limit: returns a legal move after completing at least depth 1.
    s.clear();
    let t = std::time::Instant::now();
    let r = s.search(&p, &SearchLimits::movetime(30));
    assert!(t.elapsed().as_millis() < 1000);
    assert!(r.depth >= 1);
    assert!(p.is_legal(r.best_move.unwrap()));

    // No limit at all: the documented default depth.
    s.clear();
    let r = s.search(&Position::startpos(), &SearchLimits::default());
    assert_eq!(r.depth, fow_search::DEFAULT_DEPTH);
}

#[test]
fn trivial_roots() {
    let mut s = searcher();
    // Side to move has no king: lost.
    let p = pos("4k3/8/8/8/8/8/8/R7 w - - 0 1");
    let r = s.search(&p, &SearchLimits::fixed_depth(3));
    assert_eq!(r.best_move, None);
    assert_eq!(r.score, -MATE);
    // Only kings: drawish, a move is returned.
    let p = pos("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    let r = s.search(&p, &SearchLimits::fixed_depth(6));
    assert!(r.best_move.is_some());
    assert!(r.score.abs() < 100);
}

// ---------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------

/// Colour-flipped vertical mirror of a FEN.
fn mirror_fen(fen: &str) -> String {
    let f: Vec<&str> = fen.split_whitespace().collect();
    let board: Vec<String> = f[0]
        .split('/')
        .rev()
        .map(|r| {
            r.chars()
                .map(|c| {
                    if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else {
                        c.to_ascii_uppercase()
                    }
                })
                .collect()
        })
        .collect();
    let side = if f[1] == "w" { "b" } else { "w" };
    let castling = if f[2] == "-" {
        "-".to_string()
    } else {
        let swapped: String = f[2]
            .chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    c.to_ascii_lowercase()
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect();
        let mut out = String::new();
        for c in ['K', 'Q', 'k', 'q'] {
            if swapped.contains(c) {
                out.push(c);
            }
        }
        out
    };
    let ep = if f[3] == "-" {
        "-".to_string()
    } else {
        let b = f[3].as_bytes();
        format!("{}{}", b[0] as char, (b'1' + b'8' - b[1]) as char)
    };
    format!(
        "{} {} {} {} {} {}",
        board.join("/"),
        side,
        castling,
        ep,
        f[4],
        f[5]
    )
}

fn mirror_move(m: Move) -> Move {
    Move {
        from: m.from ^ 56,
        to: m.to ^ 56,
        promo: m.promo,
    }
}

#[test]
fn evaluation_is_colour_symmetric() {
    let mut n = 0;
    for p in random_positions(500, 4242, 120) {
        let q = pos(&mirror_fen(&p.to_fen()));
        assert_eq!(pos(&mirror_fen(&q.to_fen())), p);
        assert_eq!(evaluate(&p), evaluate(&q), "{}", p.to_fen());
        n += 1;
    }
    assert_eq!(n, 500);
    // Kiwipete and its mirror.
    let p = pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    let q = pos(&mirror_fen(&p.to_fen()));
    assert_eq!(evaluate(&p), evaluate(&q));
}

#[test]
fn evaluation_basics() {
    let start = Position::startpos();
    // Symmetric start: only the tempo bonus.
    assert_eq!(evaluate(&start), fow_search::eval::PESTO.tempo);
    // Material matters, from the side to move's point of view.
    let up_queen = pos("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    assert!(evaluate(&up_queen) > 800);
    let up_queen_btm = pos("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    assert!(evaluate(&up_queen_btm) < -800);
}
