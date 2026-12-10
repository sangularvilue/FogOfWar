//! NN encodings: action round trips, masks, planes.

mod common;

use std::collections::HashSet;

use common::*;
use fow_core::encode::{
    legal_actions, observation_planes_vec, try_move_to_action, PLANES_PER_SQUARE,
};
use fow_core::{
    action_to_move, flip_square, legal_action_mask, move_to_action, observation_planes, Color,
    PieceKind, Position, NUM_ACTIONS, NUM_PLANES,
};

#[test]
fn legal_moves_round_trip_through_actions() {
    let positions = sample_positions(30_000, 21);
    let mut mask = vec![false; NUM_ACTIONS];
    let mut underpromos = 0;
    for p in &positions {
        let stm = p.side_to_move();
        let obs = p.observation(stm);
        let moves = obs.legal_moves();
        let mut seen = HashSet::new();
        for &m in moves.iter() {
            let a = move_to_action(m, stm);
            assert!(a < NUM_ACTIONS);
            assert!(
                seen.insert(a),
                "two moves map to action {a} in {}",
                p.to_fen()
            );
            assert_eq!(action_to_move(a, &obs), Some(m), "{m} in {}", p.to_fen());
            if matches!(m.promo, Some(k) if k != PieceKind::Queen) {
                underpromos += 1;
                assert!(a % PLANES_PER_SQUARE >= 64);
            }
        }
        legal_action_mask(&obs, &mut mask);
        assert_eq!(mask.iter().filter(|&&b| b).count(), moves.len());
        for (a, &legal) in mask.iter().enumerate() {
            if legal {
                assert!(moves.contains(&action_to_move(a, &obs).unwrap()));
            }
        }
        assert_eq!(legal_actions(&obs).len(), moves.len());
    }
    assert!(underpromos > 100);
}

#[test]
fn black_actions_mirror_white_actions() {
    // A move by Black encodes like the vertically mirrored move by White.
    let positions = sample_positions(5_000, 22);
    for p in &positions {
        for &m in p.legal_moves().iter() {
            let mut mirrored = m;
            mirrored.from = flip_square(m.from);
            mirrored.to = flip_square(m.to);
            let c = p.side_to_move();
            assert_eq!(move_to_action(m, c), move_to_action(mirrored, !c));
        }
    }
}

#[test]
fn every_action_decodes_to_valid_geometry_or_none() {
    let obs = Position::startpos().observation(Color::White);
    let mut decoded = 0;
    for a in 0..NUM_ACTIONS {
        if let Some(m) = action_to_move(a, &obs) {
            decoded += 1;
            assert_eq!(try_move_to_action(m, Color::White), Some(a), "{a} -> {m}");
        }
    }
    assert!(action_to_move(NUM_ACTIONS, &obs).is_none());
    // Empty-board queen moves (1456) + knight moves (336) + under-promotions
    // from the 7th rank (8 straight + 7 + 7 diagonal, for each of N, B, R).
    assert_eq!(decoded, 1456 + 336 + 22 * 3);
}

#[test]
fn queen_promotion_is_implied_for_pawns() {
    let p = Position::from_fen("4k3/P7/8/8/8/8/7p/4K3 w - - 0 1").unwrap();
    let w = p.observation(Color::White);
    let a = move_to_action(mv("a7a8q"), Color::White);
    assert_eq!(a, 48 * 73); // a7, N, distance 1
    assert_eq!(action_to_move(a, &w), Some(mv("a7a8q")));
    let b = Position::from_fen("4k3/P7/8/8/8/8/7p/4K3 b - - 0 1")
        .unwrap()
        .observation(Color::Black);
    let a = move_to_action(mv("h2h1q"), Color::Black);
    assert_eq!(a, flip_square(fow_core::squares::H2) as usize * 73);
    assert_eq!(action_to_move(a, &b), Some(mv("h2h1q")));
    // A king (not a pawn) moving to the last rank gets no promotion.
    let k = Position::from_fen("8/4K3/8/8/8/8/8/4k3 w - - 0 1")
        .unwrap()
        .observation(Color::White);
    assert_eq!(
        action_to_move(move_to_action(mv("e7e8"), Color::White), &k),
        Some(mv("e7e8"))
    );
}

#[test]
fn planes_layout() {
    let p = play(fow_core::START_FEN, &["e2e4", "d7d5"]);
    let obs = p.observation(Color::White);
    let v = observation_planes_vec(&obs);
    assert_eq!(v.len(), NUM_PLANES * 64);
    let at = |plane: usize, s: &str| v[plane * 64 + sq(s) as usize];
    assert_eq!(at(0, "e4"), 1.0);
    assert_eq!(at(0, "e2"), 0.0);
    assert_eq!(at(5, "e1"), 1.0);
    assert_eq!(at(6, "d5"), 1.0, "visible enemy pawn (e4xd5 possible)");
    assert_eq!(at(6, "e7"), 0.0);
    assert_eq!(at(12, "d5"), 1.0);
    assert_eq!(at(12, "h8"), 0.0);
    assert!(v[13 * 64..16 * 64].iter().all(|&x| x == 1.0));
    // Black's view is flipped: its e7... d5 pawn appears on d4'.
    let b = observation_planes_vec(&p.observation(Color::Black));
    assert_eq!(b[sq("d4") as usize], 1.0);
    assert_eq!(
        b[6 * 64 + sq("e5") as usize],
        1.0,
        "white e4 pawn seen at e5'"
    );
    // Without rights the right planes are zero.
    let q = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let mut out = vec![1.0; NUM_PLANES * 64];
    observation_planes(&q.observation(Color::White), &mut out);
    assert!(out[13 * 64..15 * 64].iter().all(|&x| x == 0.0));
    assert!(out[15 * 64..].iter().all(|&x| x == 1.0));
}
