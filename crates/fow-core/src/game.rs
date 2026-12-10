//! The referee: [`Game`] tracks the true position and move history, checks
//! legality, adjudicates the outcome and hands out [`Observation`]s.
//!
//! Outcome checks after each move, in this order:
//! 1. the move captured a king → `Win { winner: mover }`;
//! 2. halfmove clock ≥ 100 → `Draw(FiftyMove)`;
//! 3. the current position (by [`Position::zobrist`]) has occurred three
//!    times → `Draw(Repetition)`;
//! 4. the side to move has no legal moves → `Draw(NoLegalMoves)`;
//! 5. `ply ≥ max_plies` (if configured) → `Draw(MaxPlies)`.

use std::fmt;

use crate::fen::FenError;
use crate::moves::{Move, MoveList};
use crate::observation::Observation;
use crate::position::Position;
use crate::types::{Color, PieceKind};

/// Why a game was drawn.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DrawReason {
    /// 100 plies without capture or pawn move.
    FiftyMove,
    /// Threefold repetition.
    Repetition,
    /// The side to move has no legal moves.
    NoLegalMoves,
    /// The configured ply cap was reached (truncation).
    MaxPlies,
}

/// Result of a finished game.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// `winner` captured the opposing king.
    Win {
        winner: Color,
    },
    Draw(DrawReason),
}

impl Outcome {
    /// The winner, if any.
    pub fn winner(&self) -> Option<Color> {
        match *self {
            Outcome::Win { winner } => Some(winner),
            Outcome::Draw(_) => None,
        }
    }

    pub fn is_draw(&self) -> bool {
        matches!(self, Outcome::Draw(_))
    }

    /// Score from `c`'s point of view: 1 win, 0.5 draw, 0 loss.
    pub fn score_for(&self, c: Color) -> f32 {
        match *self {
            Outcome::Win { winner } if winner == c => 1.0,
            Outcome::Win { .. } => 0.0,
            Outcome::Draw(_) => 0.5,
        }
    }
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Outcome::Win { winner } => write!(f, "{winner} wins"),
            Outcome::Draw(r) => write!(f, "draw ({r:?})"),
        }
    }
}

/// Error returned by [`Game::push`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IllegalMove {
    /// The game is already over.
    GameOver(Move),
    /// The move is not legal in the current position.
    NotLegal(Move),
}

impl fmt::Display for IllegalMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IllegalMove::GameOver(m) => write!(f, "move {m} played after the game ended"),
            IllegalMove::NotLegal(m) => write!(f, "illegal move {m}"),
        }
    }
}

impl std::error::Error for IllegalMove {}

/// The referee. **`Game::position` must never be handed to an agent.**
#[derive(Clone, Debug)]
pub struct Game {
    start: Position,
    pos: Position,
    moves: Vec<Move>,
    /// `keys[i]` = repetition key after `i` plies.
    keys: Vec<u64>,
    outcome: Option<Outcome>,
    max_plies: Option<u32>,
}

impl Default for Game {
    fn default() -> Self {
        Game::new()
    }
}

impl Game {
    /// A game from the standard initial position.
    pub fn new() -> Game {
        Game::from_position(Position::startpos())
    }

    /// A game from a FEN position.
    pub fn from_fen(fen: &str) -> Result<Game, FenError> {
        Ok(Game::from_position(Position::from_fen(fen)?))
    }

    /// A game from an arbitrary position. If exactly one king is missing,
    /// the game starts already won by the side that has one.
    pub fn from_position(pos: Position) -> Game {
        let mut g = Game {
            start: pos.clone(),
            keys: vec![pos.zobrist()],
            pos,
            moves: Vec::new(),
            outcome: None,
            max_plies: None,
        };
        let wk = g.pos.king_square(Color::White).is_some();
        let bk = g.pos.king_square(Color::Black).is_some();
        g.outcome = match (wk, bk) {
            (true, false) => Some(Outcome::Win {
                winner: Color::White,
            }),
            (false, true) => Some(Outcome::Win {
                winner: Color::Black,
            }),
            _ => g.draw_check(),
        };
        g
    }

    /// Sets a ply cap; reaching it ends the game as `Draw(MaxPlies)`.
    pub fn with_max_plies(mut self, n: u32) -> Game {
        self.max_plies = Some(n);
        if self.outcome.is_none() && self.ply() >= n {
            self.outcome = Some(Outcome::Draw(DrawReason::MaxPlies));
        }
        self
    }

    /// The configured ply cap.
    pub fn max_plies(&self) -> Option<u32> {
        self.max_plies
    }

    /// The true position. **Referee only — never hand to an agent.**
    pub fn position(&self) -> &Position {
        &self.pos
    }

    /// The position the game started from.
    pub fn start_position(&self) -> &Position {
        &self.start
    }

    pub fn side_to_move(&self) -> Color {
        self.pos.side_to_move()
    }

    /// Legal moves of the side to move; empty once the game is over.
    pub fn legal_moves(&self) -> MoveList {
        if self.outcome.is_some() {
            MoveList::new()
        } else {
            self.pos.legal_moves()
        }
    }

    /// Plays `m` for the side to move and adjudicates the outcome.
    pub fn push(&mut self, m: Move) -> Result<(), IllegalMove> {
        if self.outcome.is_some() {
            return Err(IllegalMove::GameOver(m));
        }
        if !self.pos.is_legal(m) {
            return Err(IllegalMove::NotLegal(m));
        }
        let mover = self.pos.side_to_move();
        let info = self.pos.make_move(m);
        self.moves.push(m);
        self.keys.push(self.pos.zobrist());
        self.outcome = if info.captured.is_some_and(|p| p.kind == PieceKind::King) {
            Some(Outcome::Win { winner: mover })
        } else {
            self.draw_check()
        };
        Ok(())
    }

    fn draw_check(&self) -> Option<Outcome> {
        let reason = if self.pos.halfmove_clock() >= 100 {
            DrawReason::FiftyMove
        } else if self.repetition_count() >= 3 {
            DrawReason::Repetition
        } else if self.pos.legal_moves().is_empty() {
            DrawReason::NoLegalMoves
        } else if self.max_plies.is_some_and(|n| self.ply() >= n) {
            DrawReason::MaxPlies
        } else {
            return None;
        };
        Some(Outcome::Draw(reason))
    }

    /// How many times the current position has occurred in this game
    /// (including now). Only positions since the last capture or pawn move
    /// can repeat, so only those are scanned.
    pub fn repetition_count(&self) -> usize {
        let cur = *self.keys.last().expect("keys never empty");
        let window = (self.pos.halfmove_clock() as usize + 1).min(self.keys.len());
        self.keys[self.keys.len() - window..]
            .iter()
            .filter(|&&k| k == cur)
            .count()
    }

    pub fn outcome(&self) -> Option<Outcome> {
        self.outcome
    }

    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }

    /// Plies played so far.
    pub fn ply(&self) -> u32 {
        self.moves.len() as u32
    }

    /// Moves played so far.
    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    /// Repetition keys of every position so far (`[i]` = after `i` plies).
    pub fn position_keys(&self) -> &[u64] {
        &self.keys
    }

    /// `c`'s observation of the current state, including `ply`,
    /// `last_own_move` (`Some` iff the last ply was played by `c`) and the
    /// outcome.
    pub fn observation(&self, c: Color) -> Observation {
        let mut obs = self.pos.observation(c);
        obs.ply = self.ply();
        obs.last_own_move = match self.moves.last() {
            Some(&m) if self.pos.side_to_move() != c => Some(m),
            _ => None,
        };
        obs.outcome = self.outcome;
        obs
    }
}
