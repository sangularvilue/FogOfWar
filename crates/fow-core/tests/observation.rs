//! The observation invariant (legal moves are a function of the observation
//! alone) and the semantics of the observation fields.

mod common;

use common::*;
use fow_core::bitboard::squares_of;
use fow_core::rng::Rng;
use fow_core::{CastleSide, Color, Game, Observation, PieceKind, Position};

#[test]
fn observation_legal_moves_equal_position_legal_moves() {
    let positions = sample_positions(50_000, 11);
    for p in &positions {
        let stm = p.side_to_move();
        let obs = p.observation(stm);
        assert_eq!(
            move_set(&obs.legal_moves()),
            move_set(&p.legal_moves()),
            "invariant violated in {}",
            p.to_fen()
        );
        // The non-mover's "as if to move" moves are derivable too.
        let other = p.observation(!stm);
        assert_eq!(move_set(&other.legal_moves()), move_set(&p.moves_for(!stm)));
    }
}

#[test]
fn observation_fields_are_consistent() {
    let positions = sample_positions(20_000, 12);
    for p in &positions {
        for c in Color::ALL {
            let o = p.observation(c);
            assert_eq!(o.observer, c);
            assert_eq!(o.side_to_move, p.side_to_move());
            assert_eq!(o.visible, p.visible(c));
            for k in PieceKind::ALL {
                assert_eq!(o.own[k.index()], p.pieces(c, k));
                assert_eq!(o.enemy_visible[k.index()], p.pieces(!c, k) & o.visible);
            }
            assert_eq!(o.own_occupancy() & o.visible, o.own_occupancy());
            assert_eq!(o.own_castling, p.castling_rights().of(c));
            assert_eq!(
                o.castle_legal,
                [
                    p.can_castle(c, CastleSide::Kingside),
                    p.can_castle(c, CastleSide::Queenside)
                ]
            );
            // castle_legal implies the right is held.
            for i in 0..2 {
                assert!(!o.castle_legal[i] || o.own_castling[i]);
            }
            if c == p.side_to_move() {
                assert_eq!(o.ep_square, p.ep_capture_square());
            } else {
                assert_eq!(o.ep_square, None);
            }
            // Visible = own squares + move destinations (+ e.p. victim).
            let mut v = o.own_occupancy();
            for m in o.legal_moves().iter() {
                v |= 1u64 << m.to;
            }
            if let Some(ep) = o.ep_square {
                let victim = if c == Color::White { ep - 8 } else { ep + 8 };
                v |= 1u64 << victim;
                assert!(o.enemy_visible[PieceKind::Pawn.index()] & (1u64 << victim) != 0);
            }
            assert_eq!(v, o.visible, "{}", p.to_fen());
            for s in squares_of(o.visible) {
                assert_eq!(o.known_piece_at(s), p.piece_at(s));
            }
            assert_eq!(o.last_own_move, None);
            assert_eq!(o.outcome, None);
        }
    }
}

#[test]
fn same_info_ignores_ply_last_move_and_outcome() {
    let p = Position::startpos();
    let a = p.observation(Color::White);
    let mut b = a.clone();
    b.ply = 17;
    b.last_own_move = Some(mv("e2e4"));
    b.outcome = Some(fow_core::Outcome::Draw(fow_core::DrawReason::MaxPlies));
    assert!(a.same_info(&b));
    assert_ne!(a, b);
    type Mutation = Box<dyn Fn(&mut Observation)>;
    let fields: Vec<Mutation> = vec![
        Box::new(|o| o.observer = Color::Black),
        Box::new(|o| o.side_to_move = Color::Black),
        Box::new(|o| o.visible ^= 1 << 40),
        Box::new(|o| o.own[0] ^= 1 << 16),
        Box::new(|o| o.enemy_visible[1] ^= 1 << 40),
        Box::new(|o| o.own_castling[1] = false),
        Box::new(|o| o.castle_legal[0] = true),
        Box::new(|o| o.ep_square = Some(40)),
    ];
    for f in fields {
        let mut c = a.clone();
        f(&mut c);
        assert!(!a.same_info(&c));
    }
}

#[test]
fn hidden_moves_of_opponent_change_nothing_visible() {
    // 1.Nf3: Black sees nothing of it (its view only depends on its own
    // pieces and what they can reach).
    let start = Position::startpos();
    let after = play(fow_core::START_FEN, &["g1f3"]);
    let b0 = start.observation(Color::Black);
    let b1 = after.observation(Color::Black);
    assert_eq!(b0.visible, b1.visible);
    assert_eq!(b0.enemy_visible, b1.enemy_visible);
    assert_ne!(b0.side_to_move, b1.side_to_move);
}

#[test]
fn game_observations_carry_ply_last_own_move_and_outcome() {
    let mut rng = Rng::new(5);
    for _ in 0..200 {
        let mut g = Game::new().with_max_plies(300);
        let w0 = g.observation(Color::White);
        assert_eq!((w0.ply, w0.last_own_move, w0.outcome), (0, None, None));
        while !g.is_over() {
            let moves = g.legal_moves();
            let m = moves[rng.below(moves.len())];
            let mover = g.side_to_move();
            g.push(m).unwrap();
            let mine = g.observation(mover);
            let theirs = g.observation(!mover);
            assert_eq!(mine.last_own_move, Some(m));
            assert_eq!(theirs.last_own_move, None);
            assert_eq!(mine.ply, g.ply());
            assert_eq!(mine.outcome, g.outcome());
            assert_eq!(theirs.outcome, g.outcome());
            assert!(mine.same_info(&g.position().observation(mover)));
            if !g.is_over() {
                assert_eq!(move_set(&theirs.legal_moves()), move_set(&g.legal_moves()));
            }
        }
        assert!(g.legal_moves().is_empty());
    }
}
