//! # fow-core — Fog of War chess rules
//!
//! Rules, move generation, visibility, observations, the referee and neural
//! network encodings for the chess.com "Fog of War" variant. See
//! `DESIGN.md` §1–§4 for the binding contract; in short:
//!
//! * no check: FoW-legal moves are pseudo-legal moves, king captures are
//!   ordinary moves, castling needs only the right and empty squares between
//!   king and rook (attacked squares are irrelevant);
//! * the game ends when a king is captured; 50-move rule, threefold
//!   repetition, "no legal moves" and an optional ply cap are draws;
//! * a player sees its own squares plus the destination of every move it
//!   would have if it were to move (and, when it can capture en passant, the
//!   capturable pawn).
//!
//! Module overview:
//!
//! | module | contents |
//! |---|---|
//! | [`types`] | `Square`, `Bitboard`, `Color`, `PieceKind`, `Piece`, square names |
//! | [`bitboard`] | masks and set-square iteration |
//! | [`attacks`] | leaper tables and magic-bitboard slider attacks |
//! | [`moves`] | `Move`, UCI, `MoveList` |
//! | [`castling`] | `CastlingRights`, castling geometry |
//! | [`position`] | `Position`: make-move, movegen, visibility, Zobrist, perft |
//! | [`fen`] | FEN parsing/formatting, `FenError` |
//! | [`observation`] | `Observation` and observation-only move generation |
//! | [`game`] | the `Game` referee, `Outcome`, `DrawReason` |
//! | [`encode`] | NN input planes and the 4672-action policy encoding |
//! | [`zobrist`] | hashing keys |
//! | [`rng`] | small deterministic PRNGs |
//!
//! ```
//! use fow_core::{Color, Game, Move};
//! let mut g = Game::new();
//! g.push(Move::from_uci("e2e4").unwrap()).unwrap();
//! let obs = g.observation(Color::Black);
//! assert_eq!(obs.legal_moves().len(), 20);
//! ```

pub mod attacks;
pub mod bitboard;
pub mod castling;
pub mod encode;
pub mod fen;
pub mod game;
mod movegen;
pub mod moves;
pub mod observation;
pub mod position;
pub mod rng;
pub mod types;
pub mod zobrist;

pub use castling::{CastleSide, CastlingRights};
pub use encode::{
    action_to_move, legal_action_mask, move_to_action, observation_planes, NUM_ACTIONS, NUM_PLANES,
};
pub use fen::FenError;
pub use game::{DrawReason, Game, IllegalMove, Outcome};
pub use moves::{Move, MoveList, ParseError, MAX_MOVES};
pub use observation::Observation;
pub use position::{MoveUndoInfo, Position, START_FEN};
pub use types::{
    file_of, flip_square, make_square, parse_square, rank_of, square_name, squares, Bitboard,
    Color, Piece, PieceKind, Square,
};
