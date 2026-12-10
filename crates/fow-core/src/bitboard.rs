//! Bitboard helpers: masks, shifts and iteration over set squares.

use crate::types::{Bitboard, Square};

/// Empty set.
pub const EMPTY: Bitboard = 0;
/// All 64 squares.
pub const ALL: Bitboard = !0;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_B: Bitboard = FILE_A << 1;
pub const FILE_G: Bitboard = FILE_A << 6;
pub const FILE_H: Bitboard = FILE_A << 7;

pub const RANK_1: Bitboard = 0xFF;
pub const RANK_2: Bitboard = RANK_1 << 8;
pub const RANK_3: Bitboard = RANK_1 << 16;
pub const RANK_4: Bitboard = RANK_1 << 24;
pub const RANK_5: Bitboard = RANK_1 << 32;
pub const RANK_6: Bitboard = RANK_1 << 40;
pub const RANK_7: Bitboard = RANK_1 << 48;
pub const RANK_8: Bitboard = RANK_1 << 56;

/// Mask of file `f` (`0 = a`).
#[inline(always)]
pub const fn file_mask(f: u8) -> Bitboard {
    FILE_A << f
}

/// Mask of rank `r` (`0 = rank 1`).
#[inline(always)]
pub const fn rank_mask(r: u8) -> Bitboard {
    RANK_1 << (8 * r)
}

/// Single-square bitboard.
#[inline(always)]
pub const fn bb(sq: Square) -> Bitboard {
    1u64 << sq
}

/// Whether `sq` is in `b`.
#[inline(always)]
pub const fn contains(b: Bitboard, sq: Square) -> bool {
    b & (1u64 << sq) != 0
}

/// Lowest set square. `b` must be non-empty.
#[inline(always)]
pub const fn lsb(b: Bitboard) -> Square {
    debug_assert!(b != 0);
    b.trailing_zeros() as Square
}

/// Number of squares in `b`.
#[inline(always)]
pub const fn popcount(b: Bitboard) -> u32 {
    b.count_ones()
}

/// Shift every square one rank up (towards rank 8).
#[inline(always)]
pub const fn north(b: Bitboard) -> Bitboard {
    b << 8
}

/// Shift every square one rank down (towards rank 1).
#[inline(always)]
pub const fn south(b: Bitboard) -> Bitboard {
    b >> 8
}

/// Mirror a bitboard vertically (rank 1 <-> rank 8).
#[inline(always)]
pub const fn flip_vertical(b: Bitboard) -> Bitboard {
    b.swap_bytes()
}

/// Iterator over the squares of a bitboard, in increasing order.
#[derive(Copy, Clone, Debug)]
pub struct BitIter(pub Bitboard);

impl Iterator for BitIter {
    type Item = Square;

    #[inline(always)]
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            let sq = self.0.trailing_zeros() as Square;
            self.0 &= self.0 - 1;
            Some(sq)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count_ones() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for BitIter {}

/// Iterate over the squares of `b`.
#[inline(always)]
pub const fn squares_of(b: Bitboard) -> BitIter {
    BitIter(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iteration_and_masks() {
        let b = bb(0) | bb(9) | bb(63);
        assert_eq!(squares_of(b).collect::<Vec<_>>(), vec![0, 9, 63]);
        assert_eq!(squares_of(b).len(), 3);
        assert_eq!(popcount(FILE_A), 8);
        assert_eq!(file_mask(7), FILE_H);
        assert_eq!(rank_mask(7), RANK_8);
        assert_eq!(flip_vertical(RANK_1), RANK_8);
        assert!(contains(FILE_G, 6));
        assert_eq!(lsb(RANK_2), 8);
    }
}
