//! The `Game` referee: legality, draws and outcome adjudication.

mod common;

use common::*;
use fow_core::rng::Rng;
use fow_core::{Color, DrawReason, Game, IllegalMove, Outcome};

fn push_all(g: &mut Game, moves: &[&str]) {
    for m in moves {
        g.push(mv(m)).unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn threefold_repetition() {
    let mut g = Game::new();
    let cycle = ["g1f3", "g8f6", "f3g1", "f6g8"];
    push_all(&mut g, &cycle);
    assert_eq!(g.repetition_count(), 2);
    assert_eq!(g.outcome(), None);
    push_all(&mut g, &cycle[..3]);
    assert_eq!(g.outcome(), None);
    push_all(&mut g, &cycle[3..]);
    assert_eq!(g.repetition_count(), 3);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::Repetition)));
    assert_eq!(g.ply(), 8);
    assert!(matches!(g.push(mv("e2e4")), Err(IllegalMove::GameOver(_))));
}

#[test]
fn repetition_needs_same_side_to_move_and_rights() {
    // Rook shuffle loses castling rights: the first position never recurs.
    let mut g = Game::from_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1").unwrap();
    let cycle = ["h1h2", "e8d8", "h2h1", "d8e8"];
    push_all(&mut g, &cycle);
    push_all(&mut g, &cycle);
    // Same placement for the third time, but the first time White still
    // had the castling right.
    assert_eq!(g.repetition_count(), 2);
    assert_eq!(g.outcome(), None);
    // The position after h1h2 (no rights, Black to move) now occurs thrice.
    push_all(&mut g, &cycle[..1]);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::Repetition)));
    assert_eq!(g.ply(), 9);
}

#[test]
fn repetition_counts_ep_only_if_capturable() {
    // After 1.e4 no black pawn can capture e.p., so the e.p. square is not
    // part of the key: positions after e2e4 and after a knight dance match.
    let mut g = Game::from_fen("4k1n1/8/8/8/8/8/4P3/4K1N1 w - - 0 1").unwrap();
    push_all(&mut g, &["e2e4", "g8f6", "g1f3", "f6g8", "f3g1"]);
    let key_after_e4 = g.position_keys()[1];
    assert_eq!(*g.position_keys().last().unwrap(), key_after_e4);
    assert_eq!(g.repetition_count(), 2);
    push_all(&mut g, &["g8f6", "g1f3", "f6g8", "f3g1"]);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::Repetition)));

    // With a black pawn on d4 the post-e4 position (e.p. available) is distinct.
    let mut g = Game::from_fen("4k1n1/8/8/8/3p4/8/4P3/4K1N1 w - - 0 1").unwrap();
    push_all(&mut g, &["e2e4", "g8f6", "g1f3", "f6g8", "f3g1"]);
    assert_ne!(*g.position_keys().last().unwrap(), g.position_keys()[1]);
    assert_eq!(g.repetition_count(), 1);
}

#[test]
fn fifty_move_rule() {
    let mut g = Game::from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 97 70").unwrap();
    push_all(&mut g, &["a1b1", "e8d8"]);
    assert_eq!(g.position().halfmove_clock(), 99);
    assert_eq!(g.outcome(), None);
    push_all(&mut g, &["b1c1"]);
    assert_eq!(g.position().halfmove_clock(), 100);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::FiftyMove)));

    // A pawn move resets the clock.
    let mut g = Game::from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 98 70").unwrap();
    push_all(&mut g, &["a2a3", "e8d8"]);
    assert_eq!(g.position().halfmove_clock(), 1);
    assert_eq!(g.outcome(), None);
    // A capture resets it too.
    let mut g = Game::from_fen("4k3/8/8/8/8/8/r7/R3K3 w - - 98 70").unwrap();
    push_all(&mut g, &["a1a2"]);
    assert_eq!(g.position().halfmove_clock(), 0);
    assert_eq!(g.outcome(), None);
    // Starting at 100 is already drawn.
    let g = Game::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 100 70").unwrap();
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::FiftyMove)));
}

#[test]
fn fifty_move_takes_precedence_over_repetition() {
    let mut g = Game::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 92 70").unwrap();
    push_all(
        &mut g,
        &["a1a2", "e8d8", "a2a1", "d8e8", "a1a2", "e8d8", "a2a1"],
    );
    assert_eq!(g.outcome(), None);
    push_all(&mut g, &["d8e8"]);
    assert_eq!(g.position().halfmove_clock(), 100);
    assert_eq!(g.repetition_count(), 3);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::FiftyMove)));
}

#[test]
fn no_legal_moves_is_a_draw() {
    // Black's pieces are all boxed in by their own pieces and blocked pawns.
    let mut g = Game::from_fen("kb6/prp5/PpP5/1P6/8/8/8/7K w - - 0 1").unwrap();
    let (black_moves, _) = naive_moves(g.position(), Color::Black);
    assert!(black_moves.is_empty());
    g.push(mv("h1g1")).unwrap();
    assert!(g.position().legal_moves().is_empty());
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::NoLegalMoves)));
}

#[test]
fn max_plies() {
    let mut g = Game::new().with_max_plies(4);
    push_all(&mut g, &["e2e4", "e7e5", "g1f3"]);
    assert_eq!(g.outcome(), None);
    push_all(&mut g, &["b8c6"]);
    assert_eq!(g.outcome(), Some(Outcome::Draw(DrawReason::MaxPlies)));
    assert_eq!(
        Game::new().with_max_plies(0).outcome(),
        Some(Outcome::Draw(DrawReason::MaxPlies))
    );
    // A king capture on the last allowed ply is still a win.
    let mut g = Game::from_fen("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1")
        .unwrap()
        .with_max_plies(1);
    g.push(mv("e1e8")).unwrap();
    assert_eq!(
        g.outcome(),
        Some(Outcome::Win {
            winner: Color::White
        })
    );
}

#[test]
fn illegal_moves_are_rejected() {
    let mut g = Game::new();
    assert_eq!(g.push(mv("e2e5")), Err(IllegalMove::NotLegal(mv("e2e5"))));
    assert_eq!(
        g.push(mv("e7e5")),
        Err(IllegalMove::NotLegal(mv("e7e5"))),
        "wrong colour"
    );
    assert!(g.push(mv("e1g1")).is_err());
    assert!(g.push(mv("a2a1q")).is_err());
    assert_eq!(g.ply(), 0);
    assert!(g.push(mv("e2e4")).is_ok());
    assert_eq!(g.moves(), &[mv("e2e4")]);
}

#[test]
fn missing_king_at_start_is_a_win() {
    let g = Game::from_fen("8/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert_eq!(
        g.outcome(),
        Some(Outcome::Win {
            winner: Color::White
        })
    );
}

#[test]
fn random_games_terminate_with_consistent_outcomes() {
    let mut rng = Rng::new(77);
    let mut wins = 0;
    let mut draws = 0;
    for _ in 0..500 {
        let mut g = Game::new().with_max_plies(400);
        while !g.is_over() {
            let p = g.position().clone();
            let m = biased_move(&p, &mut rng).unwrap();
            let captured_king = p.captures_king(m);
            g.push(m).unwrap();
            if captured_king {
                assert_eq!(
                    g.outcome(),
                    Some(Outcome::Win {
                        winner: p.side_to_move()
                    })
                );
            }
        }
        match g.outcome().unwrap() {
            Outcome::Win { winner } => {
                wins += 1;
                assert_eq!(g.position().king_square(!winner), None);
                assert!(g.position().king_square(winner).is_some());
            }
            Outcome::Draw(r) => {
                draws += 1;
                if r == DrawReason::MaxPlies {
                    assert_eq!(g.ply(), 400);
                }
            }
        }
        assert!(g.ply() <= 400);
    }
    assert!(wins > 0, "wins {wins} draws {draws}");
}
