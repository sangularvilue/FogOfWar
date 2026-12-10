//! Zobrist hashing keys, generated at compile time with SplitMix64.
//!
//! The position key combines piece placement, side to move and castling
//! rights; the en-passant file is mixed in only when the side to move can
//! actually capture en passant (see [`crate::Position::zobrist`]), so the key
//! doubles as the threefold-repetition key.

use crate::rng::SplitMix64;
use crate::types::{Piece, Square};

/// All Zobrist keys.
pub struct Keys {
    /// `piece_square[piece.index()][square]`.
    pub piece_square: [[u64; 64]; 12],
    /// XORed in when Black is to move.
    pub black_to_move: u64,
    /// One key per castling-rights bit mask (`0..16`).
    pub castling: [u64; 16],
    /// One key per en-passant file.
    pub ep_file: [u64; 8],
}

const fn generate() -> Keys {
    let mut rng = SplitMix64::new(0x5EED_F0C5_C4E5_5000);
    let mut piece_square = [[0u64; 64]; 12];
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (v, next) = rng.step();
            rng = next;
            piece_square[p][sq] = v;
            sq += 1;
        }
        p += 1;
    }
    let (black_to_move, next) = rng.step();
    rng = next;
    // Castling keys are XOR-combinations of four per-right keys so that
    // castling[a ^ b] == castling[a] ^ castling[b].
    let mut right_keys = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let (v, next) = rng.step();
        rng = next;
        right_keys[i] = v;
        i += 1;
    }
    let mut castling = [0u64; 16];
    let mut m = 0;
    while m < 16 {
        let mut k = 0u64;
        let mut b = 0;
        while b < 4 {
            if m & (1 << b) != 0 {
                k ^= right_keys[b];
            }
            b += 1;
        }
        castling[m] = k;
        m += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        let (v, next) = rng.step();
        rng = next;
        ep_file[f] = v;
        f += 1;
    }
    Keys {
        piece_square,
        black_to_move,
        castling,
        ep_file,
    }
}

/// The global key set.
pub static KEYS: Keys = generate();

/// Key of `piece` on `sq`.
#[inline(always)]
pub fn piece_key(piece: Piece, sq: Square) -> u64 {
    KEYS.piece_square[piece.index()][sq as usize]
}
