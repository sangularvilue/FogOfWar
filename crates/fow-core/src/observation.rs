//! What one player knows at a given moment: [`Observation`].
//!
//! Observations are produced by the referee ([`crate::Game`]) after every
//! ply and at the start of the game. They are the *only* game information an
//! agent receives. The observer's legal moves are a function of the
//! observation alone ([`Observation::legal_moves`]).

use crate::bitboard::bb;
use crate::game::Outcome;
use crate::movegen::{generate, GenInput};
use crate::moves::{Move, MoveList};
use crate::types::{Bitboard, Color, Piece, PieceKind, Square};

/// One player's view of the game (DESIGN.md §3).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Observation {
    /// Whose view this is.
    pub observer: Color,
    pub side_to_move: Color,
    /// Plies played so far (0 at the start).
    pub ply: u32,
    /// `visible(p, observer)`.
    pub visible: Bitboard,
    /// Observer's pieces by kind (always fully known).
    pub own: [Bitboard; 6],
    /// Enemy pieces on visible squares, by kind.
    pub enemy_visible: [Bitboard; 6],
    /// Observer still holds `[kingside, queenside]` castling rights.
    pub own_castling: [bool; 2],
    /// Castling would be legal now if the observer were to move.
    pub castle_legal: [bool; 2],
    /// E.p. destination, only if the observer is to move and can capture e.p.
    pub ep_square: Option<Square>,
    /// `Some(m)` iff this observation immediately follows the observer's
    /// own move `m`.
    pub last_own_move: Option<Move>,
    /// Set once the game is over.
    pub outcome: Option<Outcome>,
}

impl Observation {
    /// Equality of every field except `ply`, `last_own_move` and `outcome`
    /// (the belief-consistency test).
    #[inline]
    pub fn same_info(&self, other: &Observation) -> bool {
        self.observer == other.observer
            && self.side_to_move == other.side_to_move
            && self.visible == other.visible
            && self.own == other.own
            && self.enemy_visible == other.enemy_visible
            && self.own_castling == other.own_castling
            && self.castle_legal == other.castle_legal
            && self.ep_square == other.ep_square
    }

    /// Whether the observer is to move.
    #[inline]
    pub fn is_my_turn(&self) -> bool {
        self.observer == self.side_to_move
    }

    /// All of the observer's pieces.
    #[inline]
    pub fn own_occupancy(&self) -> Bitboard {
        self.own.iter().fold(0, |a, &b| a | b)
    }

    /// All visible enemy pieces.
    #[inline]
    pub fn enemy_visible_occupancy(&self) -> Bitboard {
        self.enemy_visible.iter().fold(0, |a, &b| a | b)
    }

    /// Visible squares known to be empty.
    #[inline]
    pub fn visible_empty(&self) -> Bitboard {
        self.visible & !(self.own_occupancy() | self.enemy_visible_occupancy())
    }

    /// Squares the observer cannot see.
    #[inline]
    pub fn fog(&self) -> Bitboard {
        !self.visible
    }

    /// The piece on `sq` if it is known (own piece, or enemy on a visible
    /// square). `None` means empty or hidden; check [`Observation::visible`]
    /// to distinguish.
    pub fn known_piece_at(&self, sq: Square) -> Option<Piece> {
        let b = bb(sq);
        for k in PieceKind::ALL {
            if self.own[k.index()] & b != 0 {
                return Some(Piece::new(self.observer, k));
            }
            if self.enemy_visible[k.index()] & b != 0 {
                return Some(Piece::new(!self.observer, k));
            }
        }
        None
    }

    /// The observer's legal moves, computed from the observation alone.
    ///
    /// When the observer is to move this equals the true position's
    /// [`crate::Position::legal_moves`] (as a set). Otherwise it is the set
    /// of moves the observer would have if it were to move (no e.p.), equal
    /// to [`crate::Position::moves_for`]`(observer)`.
    pub fn legal_moves(&self) -> MoveList {
        let own_occ = self.own_occupancy();
        let enemy = self.enemy_visible_occupancy();
        let g = GenInput {
            us: self.observer,
            own: self.own,
            own_occ,
            enemy,
            empty: self.visible & !(own_occ | enemy),
            castle: self.castle_legal,
            ep: if self.is_my_turn() {
                self.ep_square
            } else {
                None
            },
        };
        let mut list = MoveList::new();
        generate(&g, &mut list);
        list
    }
}
