//! FoW rules: castling, en passant, promotion, king capture, no check.

mod common;

use common::*;
use fow_core::{Color, Game, Move, Outcome, Piece, PieceKind, Position};

fn legal(p: &Position, uci: &str) -> bool {
    p.is_legal(mv(uci))
}

#[test]
fn castling_out_of_through_and_into_attack_is_allowed() {
    // White king in "check" from the queen on e5; f1/d1 attacked by rooks.
    let p = Position::from_fen("3rkr2/8/8/4q3/8/8/8/R3K2R w KQ - 0 1").unwrap();
    assert!(p.attacks_square(Color::Black, sq("e1")));
    assert!(p.attacks_square(Color::Black, sq("f1")));
    assert!(p.attacks_square(Color::Black, sq("d1")));
    assert!(legal(&p, "e1g1"));
    assert!(legal(&p, "e1c1"));
    // Into attack: g1 / c1 attacked.
    let p = Position::from_fen("2r1k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
    assert!(legal(&p, "e1g1") && legal(&p, "e1c1"));
    // Black too.
    let p = Position::from_fen("r3k2r/8/8/8/4Q3/8/8/4K3 b kq - 0 1").unwrap();
    assert!(legal(&p, "e8g8") && legal(&p, "e8c8"));
}

#[test]
fn castling_blocked_by_any_piece_between_king_and_rook() {
    for (fen, ks, qs) in [
        ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", true, true),
        ("4k3/8/8/8/8/8/8/RN2K2R w KQ - 0 1", true, false), // own piece on b1
        ("4k3/8/8/8/8/8/8/Rn2K2R w KQ - 0 1", true, false), // enemy piece on b1
        ("4k3/8/8/8/8/8/8/R1b1K2R w KQ - 0 1", true, false), // c1
        ("4k3/8/8/8/8/8/8/R2QK2R w KQ - 0 1", true, false), // d1
        ("4k3/8/8/8/8/8/8/R3KB1R w KQ - 0 1", false, true), // f1
        ("4k3/8/8/8/8/8/8/R3K1nR w KQ - 0 1", false, true), // g1 (enemy)
        ("4k3/8/8/8/8/8/8/R3K2R w - - 0 1", false, false),  // no rights
    ] {
        let p = Position::from_fen(fen).unwrap();
        assert_eq!(legal(&p, "e1g1"), ks, "{fen}");
        assert_eq!(legal(&p, "e1c1"), qs, "{fen}");
        let o = p.observation(Color::White);
        assert_eq!(o.castle_legal, [ks, qs], "{fen}");
        assert_eq!(
            o.own_castling,
            [
                p.castling_rights().kingside(Color::White),
                p.castling_rights().queenside(Color::White)
            ]
        );
        // Black's view of White's castling is not part of its observation.
        assert_eq!(p.observation(Color::Black).castle_legal, [false, false]);
    }
}

#[test]
fn castling_moves_the_rook_and_clears_rights() {
    let p = play("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &["e1g1"]);
    assert_eq!(
        p.piece_at(sq("g1")),
        Some(Piece::new(Color::White, PieceKind::King))
    );
    assert_eq!(
        p.piece_at(sq("f1")),
        Some(Piece::new(Color::White, PieceKind::Rook))
    );
    assert_eq!(p.piece_at(sq("h1")), None);
    assert_eq!(p.piece_at(sq("e1")), None);
    assert_eq!(p.castling_rights().to_fen_field(), "kq");
    assert_eq!(p.halfmove_clock(), 1);
    let p = play("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", &["e8c8"]);
    assert_eq!(
        p.piece_at(sq("c8")),
        Some(Piece::new(Color::Black, PieceKind::King))
    );
    assert_eq!(
        p.piece_at(sq("d8")),
        Some(Piece::new(Color::Black, PieceKind::Rook))
    );
    assert_eq!(p.piece_at(sq("a8")), None);
    assert_eq!(p.castling_rights().to_fen_field(), "KQ");
}

#[test]
fn castling_rights_lost_on_king_or_rook_move_or_rook_capture() {
    let base = "r3k2r/8/8/8/8/8/6b1/R3K2R w KQkq - 0 1";
    // King move (and back) loses both rights.
    let p = play(base, &["e1f2", "e8d8", "f2e1", "d8e8"]);
    assert_eq!(p.castling_rights().to_fen_field(), "-");
    assert!(!legal(&p, "e1g1") && !legal(&p, "e1c1"));
    // Rook move (and back) loses that right only.
    let p = play(base, &["h1h2", "a8a7", "h2h1", "a7a8"]);
    assert_eq!(p.castling_rights().to_fen_field(), "Qk");
    assert!(!legal(&p, "e1g1") && legal(&p, "e1c1"));
    // Rook captured on its home square.
    let p = play("r3k2r/8/8/8/8/8/6b1/R3K2R b KQkq - 0 1", &["g2h1"]);
    assert_eq!(p.castling_rights().to_fen_field(), "Qkq");
    // ... and a new rook arriving there does not restore it.
    let p = play(
        "r3k2r/8/8/8/8/8/6b1/R3K2R b KQkq - 0 1",
        &["g2h1", "a1a2", "h1g2", "a2a1"],
    );
    assert!(!legal(&p, "e1g1"));
    // White rook takes the a8 rook: both lose a right.
    let p = play("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &["a1a8"]);
    assert_eq!(p.castling_rights().to_fen_field(), "Kk");
}

#[test]
fn en_passant_only_immediately_after_the_double_push() {
    let fen = "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1";
    let p = play(fen, &["e2e4"]);
    assert_eq!(p.ep_square(), Some(sq("e3")));
    assert_eq!(p.ep_capture_square(), Some(sq("e3")));
    assert!(legal(&p, "d4e3"));
    let after = p.after(mv("d4e3"));
    assert_eq!(after.piece_at(sq("e4")), None, "captured pawn removed");
    assert_eq!(
        after.piece_at(sq("e3")),
        Some(Piece::new(Color::Black, PieceKind::Pawn))
    );
    assert_eq!(after.halfmove_clock(), 0);
    // One tempo later the right is gone.
    let p = play(fen, &["e2e4", "e8d8", "e1d1"]);
    assert_eq!(p.ep_square(), None);
    assert!(!legal(&p, "d4e3"));
    // A single push never creates the right.
    let p = play(fen, &["e2e3", "e8d8", "e3e4"]);
    assert_eq!(p.ep_square(), None);
    assert!(!legal(&p, "d4e3"));
}

#[test]
fn raw_ep_square_is_set_after_every_double_push_but_hash_ignores_uncapturable() {
    let p = play(fow_core::START_FEN, &["e2e4"]);
    assert_eq!(p.ep_square(), Some(sq("e3")));
    assert!(p.to_fen().contains(" e3 "));
    assert_eq!(p.ep_capture_square(), None);
    let same =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
    assert_eq!(p.zobrist(), same.zobrist());
    // With a capturer present the key differs.
    let a = play("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", &["e2e4"]);
    let b = Position::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1").unwrap();
    assert_ne!(a.zobrist(), b.zobrist());
    // The e.p. option is part of the observation of the mover only.
    assert_eq!(a.observation(Color::Black).ep_square, Some(sq("e3")));
    assert_eq!(a.observation(Color::White).ep_square, None);
}

#[test]
fn en_passant_for_white_and_on_both_sides() {
    let p = play("4k3/2p1p3/8/3P4/8/8/8/4K3 b - - 0 1", &["c7c5"]);
    assert!(legal(&p, "d5c6"));
    assert!(!legal(&p, "d5e6"));
    let q = p.after(mv("d5c6"));
    assert_eq!(q.piece_at(sq("c5")), None);
    let p = play("4k3/2p1p3/8/3P4/8/8/8/4K3 b - - 0 1", &["e7e5"]);
    assert!(legal(&p, "d5e6") && !legal(&p, "d5c6"));
}

#[test]
fn promotions_including_capture_promotions() {
    let p = Position::from_fen("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let moves = move_set(&p.legal_moves());
    for promo in ["q", "r", "b", "n"] {
        assert!(moves.contains(&mv(&format!("a7a8{promo}"))));
        assert!(moves.contains(&mv(&format!("a7b8{promo}"))));
    }
    assert!(
        !moves.contains(&Move::new(sq("a7"), sq("a8"))),
        "promotion is mandatory"
    );
    let q = p.after(mv("a7b8n"));
    assert_eq!(
        q.piece_at(sq("b8")),
        Some(Piece::new(Color::White, PieceKind::Knight))
    );
    assert_eq!(q.pieces(Color::Black, PieceKind::Rook), 0);
    assert_eq!(q.pieces(Color::White, PieceKind::Pawn), 0);
    // Black promotes by capturing on the first rank.
    let p = Position::from_fen("4k3/8/8/8/8/8/6p1/4K2R b K - 0 1").unwrap();
    assert!(legal(&p, "g2h1q") && legal(&p, "g2g1r") && !legal(&p, "g2f1b"));
    let q = p.after(mv("g2h1q"));
    assert_eq!(
        q.piece_at(sq("h1")),
        Some(Piece::new(Color::Black, PieceKind::Queen))
    );
    assert_eq!(q.castling_rights().to_fen_field(), "-");
    // A blocked pawn cannot promote.
    let p = Position::from_fen("n3k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(p.legal_moves().iter().all(|m| m.from != sq("a7")));
}

#[test]
fn no_check_concept() {
    // A pinned bishop may move; the king may step into attack; the king may
    // stay en prise.
    let p = Position::from_fen("4k3/4r3/8/8/8/8/4B3/4K3 w - - 0 1").unwrap();
    assert!(legal(&p, "e2d3"));
    let p = Position::from_fen("4k3/8/8/8/8/8/8/r3K3 w - - 0 1").unwrap();
    assert!(legal(&p, "e1d1") && legal(&p, "e1e2"));
    assert_eq!(p.legal_moves().len(), 5);
    // Kings may capture kings.
    let p = Position::from_fen("8/8/8/8/8/8/4k3/4K3 w - - 0 1").unwrap();
    assert!(legal(&p, "e1e2"));
}

#[test]
fn king_capture_ends_the_game_with_the_right_winner() {
    let mut g = Game::from_fen("k7/8/8/8/8/8/8/r3K3 b - - 0 1").unwrap();
    g.push(mv("a1e1")).unwrap();
    assert_eq!(
        g.outcome(),
        Some(Outcome::Win {
            winner: Color::Black
        })
    );
    assert!(g.legal_moves().is_empty());
    assert_eq!(g.position().king_square(Color::White), None);
    // Black ignores the "check"; White captures the king.
    let mut g = Game::from_fen("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1").unwrap();
    g.push(mv("e8f8")).unwrap();
    g.push(mv("e1e8")).unwrap();
    assert_eq!(g.outcome(), None);
    g.push(mv("f8e8")).unwrap();
    assert_eq!(
        g.outcome(),
        None,
        "capturing a non-king piece does not end the game"
    );
    g.push(mv("g1f2")).unwrap();
    g.push(mv("e8d7")).unwrap();
    assert_eq!(g.outcome(), None);
    let mut g = Game::from_fen("3k4/8/8/8/8/8/8/4R1K1 b - - 0 1").unwrap();
    g.push(mv("d8e8")).unwrap();
    assert_eq!(g.outcome(), None, "walking into attack is legal");
    g.push(mv("e1e8")).unwrap();
    assert_eq!(
        g.outcome(),
        Some(Outcome::Win {
            winner: Color::White
        })
    );
    assert!(g.push(mv("a1a2")).is_err());
    assert_eq!(g.observation(Color::Black).outcome, g.outcome());
}
