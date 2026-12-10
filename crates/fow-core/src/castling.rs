//! Castling rights and castling geometry.
//!
//! In FoW chess castling needs only the right (king and that rook unmoved,
//! rook not captured on its home square) and empty squares strictly between
//! king and rook; attacked squares do not matter.

use std::fmt;

use crate::bitboard::bb;
use crate::types::{squares::*, Bitboard, Color, Square};

/// Which wing to castle on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CastleSide {
    Kingside = 0,
    Queenside = 1,
}

impl CastleSide {
    /// `[Kingside, Queenside]` (the order used by `Observation` arrays).
    pub const ALL: [CastleSide; 2] = [CastleSide::Kingside, CastleSide::Queenside];

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Set of castling rights (4 bits: `K Q k q`).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct CastlingRights(u8);

impl CastlingRights {
    pub const NONE: CastlingRights = CastlingRights(0);
    pub const ALL: CastlingRights = CastlingRights(0b1111);
    pub const WHITE_KINGSIDE: u8 = 1;
    pub const WHITE_QUEENSIDE: u8 = 2;
    pub const BLACK_KINGSIDE: u8 = 4;
    pub const BLACK_QUEENSIDE: u8 = 8;

    /// From the raw 4-bit mask (higher bits are ignored).
    #[inline(always)]
    pub const fn from_bits(bits: u8) -> CastlingRights {
        CastlingRights(bits & 0b1111)
    }

    /// Raw 4-bit mask (`1 = K, 2 = Q, 4 = k, 8 = q`).
    #[inline(always)]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// The bit for one right.
    #[inline(always)]
    pub const fn flag(c: Color, side: CastleSide) -> u8 {
        1 << (c.index() * 2 + side.index())
    }

    #[inline(always)]
    pub const fn has(self, c: Color, side: CastleSide) -> bool {
        self.0 & Self::flag(c, side) != 0
    }

    #[inline(always)]
    pub const fn kingside(self, c: Color) -> bool {
        self.has(c, CastleSide::Kingside)
    }

    #[inline(always)]
    pub const fn queenside(self, c: Color) -> bool {
        self.has(c, CastleSide::Queenside)
    }

    /// Both rights of `c` as `[kingside, queenside]`.
    #[inline(always)]
    pub const fn of(self, c: Color) -> [bool; 2] {
        [self.kingside(c), self.queenside(c)]
    }

    pub fn insert(&mut self, c: Color, side: CastleSide) {
        self.0 |= Self::flag(c, side);
    }

    pub fn remove(&mut self, c: Color, side: CastleSide) {
        self.0 &= !Self::flag(c, side);
    }

    /// FEN castling field (`"KQkq"`, `"Kq"`, `"-"`, …).
    pub fn to_fen_field(self) -> String {
        let mut s = String::new();
        for (flag, ch) in [
            (Self::WHITE_KINGSIDE, 'K'),
            (Self::WHITE_QUEENSIDE, 'Q'),
            (Self::BLACK_KINGSIDE, 'k'),
            (Self::BLACK_QUEENSIDE, 'q'),
        ] {
            if self.0 & flag != 0 {
                s.push(ch);
            }
        }
        if s.is_empty() {
            s.push('-');
        }
        s
    }
}

impl fmt::Debug for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CastlingRights({})", self.to_fen_field())
    }
}

impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_fen_field())
    }
}

/// Fixed squares involved in one castling move.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CastleGeometry {
    pub king_from: Square,
    pub king_to: Square,
    pub rook_from: Square,
    pub rook_to: Square,
    /// Squares strictly between king and rook; must all be empty.
    pub between: Bitboard,
}

const GEOMETRY: [[CastleGeometry; 2]; 2] = [
    [
        CastleGeometry {
            king_from: E1,
            king_to: G1,
            rook_from: H1,
            rook_to: F1,
            between: bb(F1) | bb(G1),
        },
        CastleGeometry {
            king_from: E1,
            king_to: C1,
            rook_from: A1,
            rook_to: D1,
            between: bb(B1) | bb(C1) | bb(D1),
        },
    ],
    [
        CastleGeometry {
            king_from: E8,
            king_to: G8,
            rook_from: H8,
            rook_to: F8,
            between: bb(F8) | bb(G8),
        },
        CastleGeometry {
            king_from: E8,
            king_to: C8,
            rook_from: A8,
            rook_to: D8,
            between: bb(B8) | bb(C8) | bb(D8),
        },
    ],
];

/// Geometry of castling for `c` on `side`.
#[inline(always)]
pub const fn geometry(c: Color, side: CastleSide) -> &'static CastleGeometry {
    &GEOMETRY[c.index()][side.index()]
}

const fn rights_mask_table() -> [u8; 64] {
    let mut t = [0b1111u8; 64];
    t[E1 as usize] &= !(CastlingRights::WHITE_KINGSIDE | CastlingRights::WHITE_QUEENSIDE);
    t[H1 as usize] &= !CastlingRights::WHITE_KINGSIDE;
    t[A1 as usize] &= !CastlingRights::WHITE_QUEENSIDE;
    t[E8 as usize] &= !(CastlingRights::BLACK_KINGSIDE | CastlingRights::BLACK_QUEENSIDE);
    t[H8 as usize] &= !CastlingRights::BLACK_KINGSIDE;
    t[A8 as usize] &= !CastlingRights::BLACK_QUEENSIDE;
    t
}

/// After any move `from -> to`, rights become `rights & MASK[from] & MASK[to]`:
/// a king/rook leaving its home square or anything arriving there (a capture
/// of the rook on its home square) removes the corresponding rights.
pub static RIGHTS_MASK: [u8; 64] = rights_mask_table();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rights_bits() {
        let mut r = CastlingRights::ALL;
        assert_eq!(r.to_fen_field(), "KQkq");
        r.remove(Color::White, CastleSide::Queenside);
        r.remove(Color::Black, CastleSide::Kingside);
        assert_eq!(r.to_fen_field(), "Kq");
        assert!(r.kingside(Color::White) && !r.queenside(Color::White));
        assert_eq!(r.of(Color::Black), [false, true]);
        assert_eq!(CastlingRights::NONE.to_fen_field(), "-");
        assert_eq!(RIGHTS_MASK[E1 as usize] & 0b11, 0);
        assert_eq!(RIGHTS_MASK[H8 as usize], 0b1011);
    }
}
