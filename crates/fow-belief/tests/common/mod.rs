//! Shared test helpers: simple movers that only use their own observation,
//! and a game driver that keeps a belief for both players.

#![allow(dead_code)]

use fow_belief::{Belief, BeliefConfig};
use fow_core::rng::Rng;
use fow_core::{Color, Game, Move, Observation, PieceKind};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Mover {
    Random,
    /// King capture if visible, else (with probability 0.7) the most
    /// valuable visible capture, else random.
    SemiGreedy,
}

const VALUE: [i32; 6] = [1, 3, 3, 5, 9, 100];

pub fn pick(obs: &Observation, mover: Mover, rng: &mut Rng) -> Move {
    let moves = obs.legal_moves();
    assert!(!moves.is_empty());
    if mover == Mover::SemiGreedy {
        let mut best: Option<(i32, Move)> = None;
        for &m in moves.iter() {
            if let Some(p) = obs.known_piece_at(m.to) {
                if p.color != obs.observer {
                    let v = VALUE[p.kind.index()];
                    if best.is_none_or(|(bv, _)| v > bv) {
                        best = Some((v, m));
                    }
                }
            }
        }
        if let Some((v, m)) = best {
            if v == VALUE[PieceKind::King.index()] || rng.chance(0.7) {
                return m;
            }
        }
    }
    moves[rng.below(moves.len())]
}

/// Plays one game, updating a belief for both players after every ply, and
/// calls `check(game, beliefs)` after the start and after every ply.
pub fn play<F>(seed: u64, mover: Mover, cfg: &BeliefConfig, max_plies: u32, mut check: F) -> Game
where
    F: FnMut(&Game, &[Belief; 2]),
{
    let mut game = Game::new().with_max_plies(max_plies);
    let mut rng = Rng::new(seed);
    let mut beliefs = [
        Belief::new(
            Color::White,
            BeliefConfig {
                seed: seed ^ 1,
                ..cfg.clone()
            },
        ),
        Belief::new(
            Color::Black,
            BeliefConfig {
                seed: seed ^ 2,
                ..cfg.clone()
            },
        ),
    ];
    for b in beliefs.iter_mut() {
        b.update(&game.observation(b.me()));
    }
    check(&game, &beliefs);
    while !game.is_over() {
        let side = game.side_to_move();
        let obs = game.observation(side);
        let m = pick(&obs, mover, &mut rng);
        game.push(m).unwrap();
        for b in beliefs.iter_mut() {
            b.update(&game.observation(b.me()));
        }
        check(&game, &beliefs);
    }
    game
}
