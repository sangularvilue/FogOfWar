//! Transposition table.
//!
//! Two-entry buckets (depth-preferred + always-replace), 16-byte entries
//! keyed by the full 64-bit Zobrist key. Clearing is O(1): every entry
//! carries the table generation it was written in, and entries of an older
//! generation are treated exactly like empty ones (for probing *and* for
//! replacement decisions), so a cleared table behaves bit-for-bit like a
//! freshly allocated one. Only when the 16-bit generation counter wraps is
//! the memory actually zeroed.
//!
//! Entries written by the exact (`score_root_moves`) search carry
//! [`Entry::EXACT_MODE`]; only those may produce cutoffs in exact mode, and
//! only at exactly the same depth (see `search.rs`).

use fow_core::{Move, PieceKind};

use crate::{MATE_BOUND, MAX_PLY};

/// Bound type of a stored score.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The true value is `<= score` (fail low).
    Upper,
    /// The true value is `>= score` (fail high).
    Lower,
    /// The true value is `score`.
    Exact,
}

/// One table entry (16 bytes).
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub struct Entry {
    key: u64,
    mv: u16,
    score: i16,
    depth: u8,
    flags: u8,
    generation: u16,
}

impl Entry {
    const BOUND_MASK: u8 = 0b11;
    /// Set on entries written by the exact search.
    pub const EXACT_MODE: u8 = 0b100;

    #[inline]
    pub fn bound(&self) -> Bound {
        match self.flags & Self::BOUND_MASK {
            1 => Bound::Upper,
            2 => Bound::Lower,
            _ => Bound::Exact,
        }
    }

    #[inline]
    pub fn depth(&self) -> i32 {
        self.depth as i32
    }

    #[inline]
    pub fn exact_mode(&self) -> bool {
        self.flags & Self::EXACT_MODE != 0
    }

    #[inline]
    pub fn best_move(&self) -> Option<Move> {
        unpack_move(self.mv)
    }

    /// Stored score converted back to "distance from the root" at `ply`.
    #[inline]
    pub fn score(&self, ply: usize) -> i32 {
        score_from_tt(self.score as i32, ply)
    }
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(32))]
struct Bucket([Entry; 2]);

/// The table.
pub struct TranspositionTable {
    buckets: Vec<Bucket>,
    generation: u16,
}

const PROMO_CODES: [Option<PieceKind>; 5] = [
    None,
    Some(PieceKind::Knight),
    Some(PieceKind::Bishop),
    Some(PieceKind::Rook),
    Some(PieceKind::Queen),
];

/// Packs a move into 15 bits (`0` is reserved for "no move"; a1a1 is never
/// a real move).
#[inline]
pub fn pack_move(m: Move) -> u16 {
    let promo = match m.promo {
        None => 0u16,
        Some(PieceKind::Knight) => 1,
        Some(PieceKind::Bishop) => 2,
        Some(PieceKind::Rook) => 3,
        Some(_) => 4,
    };
    (m.from as u16) | ((m.to as u16) << 6) | (promo << 12)
}

#[inline]
pub fn unpack_move(v: u16) -> Option<Move> {
    if v == 0 {
        return None;
    }
    let from = (v & 63) as u8;
    let to = ((v >> 6) & 63) as u8;
    let promo = PROMO_CODES[((v >> 12) & 7).min(4) as usize];
    Some(Move { from, to, promo })
}

/// King-capture scores are stored relative to the node ("capture in n plies
/// from here") so they stay valid at any ply.
#[inline]
pub fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

#[inline]
pub fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s - ply as i32
    } else if s <= -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

impl TranspositionTable {
    /// A table using about `mb` MiB (at least one bucket).
    pub fn new(mb: usize) -> TranspositionTable {
        let bytes = mb.saturating_mul(1 << 20);
        let n = (bytes / std::mem::size_of::<Bucket>()).max(1);
        TranspositionTable {
            buckets: vec![Bucket::default(); n],
            generation: 1,
        }
    }

    /// Number of entries.
    pub fn capacity(&self) -> usize {
        self.buckets.len() * 2
    }

    /// Logically empties the table (O(1) except every 65535th call).
    pub fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.buckets.fill(Bucket::default());
            self.generation = 1;
        }
    }

    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.buckets.len() as u128) >> 64) as usize
    }

    /// Hints the CPU to fetch the bucket of `key`.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `index` is always in bounds; prefetching has no
        // observable effect on memory.
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = self.buckets.as_ptr().add(self.index(key)) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    /// The live entry for `key`, if any.
    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let b = &self.buckets[self.index(key)];
        b.0.iter()
            .find(|e| e.generation == self.generation && e.key == key)
            .copied()
    }

    /// Stores a result. `score` is relative to the root (as returned by the
    /// search at `ply`); it is converted to node-relative form here.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn store(
        &mut self,
        key: u64,
        depth: i32,
        ply: usize,
        score: i32,
        bound: Bound,
        mv: Option<Move>,
        exact_mode: bool,
    ) {
        debug_assert!(ply < MAX_PLY);
        let generation = self.generation;
        let idx = self.index(key);
        let b = &mut self.buckets[idx].0;
        let live = |e: &Entry| e.generation == generation;
        // Same key: overwrite in place. Otherwise the first slot keeps the
        // deeper entry, the second is always replaced.
        let slot = if live(&b[0]) && b[0].key == key {
            0
        } else if live(&b[1]) && b[1].key == key {
            1
        } else if !live(&b[0]) || depth >= b[0].depth as i32 {
            0
        } else {
            1
        };
        let old = b[slot];
        // Keep the old move if the new result has none for the same key.
        let mv = match mv {
            Some(m) => pack_move(m),
            None if live(&old) && old.key == key => old.mv,
            None => 0,
        };
        let bound_bits = match bound {
            Bound::Upper => 1,
            Bound::Lower => 2,
            Bound::Exact => 3,
        };
        b[slot] = Entry {
            key,
            mv,
            score: score_to_tt(score, ply).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            depth: depth.clamp(0, 255) as u8,
            flags: bound_bits | if exact_mode { Entry::EXACT_MODE } else { 0 },
            generation,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::Move;

    #[test]
    fn move_packing() {
        for m in [
            Move::new(12, 28),
            Move::new(63, 0),
            Move::with_promo(52, 60, PieceKind::Queen),
            Move::with_promo(9, 0, PieceKind::Knight),
            Move::with_promo(9, 1, PieceKind::Rook),
            Move::with_promo(9, 2, PieceKind::Bishop),
        ] {
            assert_eq!(unpack_move(pack_move(m)), Some(m));
        }
        assert_eq!(unpack_move(0), None);
    }

    #[test]
    fn clear_hides_entries() {
        let mut tt = TranspositionTable::new(1);
        tt.store(42, 3, 0, 17, Bound::Exact, Some(Move::new(1, 2)), false);
        assert_eq!(tt.probe(42).map(|e| e.score(0)), Some(17));
        tt.clear();
        assert!(tt.probe(42).is_none());
    }

    #[test]
    fn mate_scores_are_ply_relative() {
        let mut tt = TranspositionTable::new(1);
        let s = crate::MATE - 7; // capture at ply 7, stored from ply 3
        tt.store(9, 2, 3, s, Bound::Exact, None, true);
        let e = tt.probe(9).unwrap();
        assert_eq!(e.score(3), s);
        assert_eq!(e.score(5), crate::MATE - 9);
        assert!(e.exact_mode());
        assert_eq!(e.bound(), Bound::Exact);
    }
}
