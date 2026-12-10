//! Visibility edge cases (DESIGN.md §2).

mod common;

use common::*;
use fow_core::bitboard::{RANK_1, RANK_2, RANK_3, RANK_4};
use fow_core::{Color, PieceKind, Position};

fn vis(fen: &str, c: Color) -> u64 {
    Position::from_fen(fen).unwrap().visible(c)
}

fn sees(fen: &str, c: Color, square: &str) -> bool {
    vis(fen, c) & bbs(&[square]) != 0
}

#[test]
fn start_position_sees_first_four_ranks() {
    let p = Position::startpos();
    assert_eq!(p.visible(Color::White), RANK_1 | RANK_2 | RANK_3 | RANK_4);
    assert_eq!(
        p.visible(Color::Black),
        (RANK_1 | RANK_2 | RANK_3 | RANK_4) << 32
    );
    let o = p.observation(Color::White);
    assert!(o.enemy_visible.iter().all(|&b| b == 0));
}

#[test]
fn pawn_blocked_by_enemy_does_not_see_it() {
    let fen = "4k3/8/8/8/4p3/4P3/8/4K3 w - - 0 1";
    assert!(!sees(fen, Color::White, "e4"));
    assert!(!sees(fen, Color::Black, "e3"));
    // A double push is blocked by an enemy on the second square, which stays unseen.
    let fen = "4k3/8/8/8/4p3/8/4P3/4K3 w - - 0 1";
    assert!(sees(fen, Color::White, "e3"));
    assert!(!sees(fen, Color::White, "e4"));
    // ... and by one on the first square: neither square is seen through it.
    let fen = "4k3/8/8/8/8/4p3/4P3/7K w - - 0 1";
    assert!(!sees(fen, Color::White, "e3") && !sees(fen, Color::White, "e4"));
}

#[test]
fn pawn_diagonals_only_seen_when_occupied_by_enemy() {
    let fen = "4k3/8/8/8/3n4/4P3/8/7K w - - 0 1";
    assert!(
        sees(fen, Color::White, "d4"),
        "enemy on the diagonal is visible"
    );
    assert!(
        !sees(fen, Color::White, "f4"),
        "empty diagonal is not visible"
    );
    let p = Position::from_fen(fen).unwrap();
    let o = p.observation(Color::White);
    assert_eq!(o.enemy_visible[PieceKind::Knight.index()], bbs(&["d4"]));
    // Own piece on the diagonal: visible only because it is own.
    let fen = "4k3/8/8/8/3N4/4P3/8/7K w - - 0 1";
    assert!(!sees(fen, Color::White, "f4"));
}

#[test]
fn sliders_see_up_to_first_enemy_and_stop_at_own_pieces() {
    // Rook a4: east b4, c4, d4 (enemy) then stops; north up to a6 (own pawn a7 blocks).
    let fen = "4k3/P7/8/8/R2p2p1/8/8/7K w - - 0 1";
    let v = vis(fen, Color::White);
    for s in ["b4", "c4", "d4", "a5", "a6", "a3", "a2", "a1"] {
        assert!(v & bbs(&[s]) != 0, "{s} should be visible");
    }
    for s in ["e4", "f4", "g4", "h4", "b8"] {
        assert!(v & bbs(&[s]) == 0, "{s} should be hidden");
    }
    // Bishop sees the first enemy on its diagonal, nothing behind it.
    let fen = "4k3/8/8/8/8/2p5/8/B6K w - - 0 1";
    assert!(sees(fen, Color::White, "b2") && sees(fen, Color::White, "c3"));
    assert!(!sees(fen, Color::White, "d4"));
}

#[test]
fn knights_and_kings_see_all_targets() {
    let fen = "4k3/8/8/3p4/8/4N3/8/7K w - - 0 1";
    let v = vis(fen, Color::White);
    for s in [
        "d5", "f5", "c4", "g4", "c2", "g2", "d1", "f1", "g1", "g2", "h2",
    ] {
        assert!(v & bbs(&[s]) != 0, "{s}");
    }
}

#[test]
fn ep_destination_visible_only_to_side_to_move() {
    let p = play("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", &["e2e4"]);
    assert_eq!(p.ep_square(), Some(sq("e3")));
    let black = p.visible(Color::Black);
    assert!(
        black & bbs(&["e3"]) != 0,
        "e.p. destination visible to the mover"
    );
    // White (not to move) has no e.p. right; e3 is not one of its destinations.
    assert_eq!(p.visible(Color::White) & bbs(&["e3"]), 0);
    // The same position seen with White to move: Black's e.p. squares vanish.
    let fen = p.to_fen().replace(" b ", " w ").replace(" e3 ", " - ");
    let q = Position::from_fen(&fen).unwrap();
    assert_eq!(q.visible(Color::Black) & bbs(&["e3", "e4"]), 0);
}

#[test]
fn ep_capturable_pawn_is_visible_to_side_to_move() {
    // 1.e4 d5 2.Nf3 d4 3.c4: Black may capture d4xc3 e.p. and therefore sees
    // both c3 (destination) and c4 (the pawn that can be captured).
    let p = play(
        fow_core::START_FEN,
        &["e2e4", "d7d5", "g1f3", "d5d4", "c2c4"],
    );
    let o = p.observation(Color::Black);
    assert_eq!(o.ep_square, Some(sq("c3")));
    assert!(o.visible & bbs(&["c3", "c4"]) == bbs(&["c3", "c4"]));
    assert_eq!(
        o.enemy_visible[PieceKind::Pawn.index()] & bbs(&["c4"]),
        bbs(&["c4"])
    );
    // The old double push e2e4 gives no such right: e3/e4 stay hidden.
    assert_eq!(o.visible & bbs(&["e3", "e4"]), 0);
    // The rule applies to the side to move only.
    assert_eq!(p.observation(Color::White).ep_square, None);
    assert_eq!(move_set(&o.legal_moves()), move_set(&p.legal_moves()));
    // Black declines; the rule no longer applies to anyone.
    let p2 = p.after(mv("a7a6"));
    assert_eq!(p2.visible(Color::Black) & bbs(&["c3", "c4"]), 0);
    let p3 = p2.after(mv("a2a3"));
    let o3 = p3.observation(Color::Black);
    assert_eq!(o3.ep_square, None);
    assert_eq!(o3.visible & bbs(&["c3", "c4"]), 0);
}

#[test]
fn castling_destination_visible_iff_castling_legal() {
    let p = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
    assert!(p.visible(Color::White) & bbs(&["g1", "c1"]) == bbs(&["g1", "c1"]));
    assert!(p.visible(Color::Black) & bbs(&["g8", "c8"]) == bbs(&["g8", "c8"]));
}

#[test]
fn hidden_enemy_behind_visible_enemy_is_not_seen() {
    let fen = "4k3/8/8/8/8/8/8/R1nq3K w - - 0 1";
    assert!(sees(fen, Color::White, "c1"));
    assert!(!sees(fen, Color::White, "d1"));
    let p = Position::from_fen(fen).unwrap();
    assert_eq!(
        p.observation(Color::White).enemy_visible[PieceKind::Queen.index()],
        0
    );
}
