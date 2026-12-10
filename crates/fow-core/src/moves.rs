//! Moves, UCI notation and the fixed-capacity [`MoveList`].

use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

use crate::types::{parse_square, square_name, PieceKind, Square};

/// A move: origin, destination and optional promotion piece.
///
/// Castling is encoded as the king's two-square move (`e1g1`, `e1c1`, `e8g8`,
/// `e8c8`); en passant as the capturing pawn's diagonal move.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub promo: Option<PieceKind>,
}

/// Error returned by [`Move::from_uci`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// The offending input.
    pub input: String,
    /// Human-readable reason.
    pub reason: &'static str,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot parse move {:?}: {}", self.input, self.reason)
    }
}

impl std::error::Error for ParseError {}

impl Move {
    /// A non-promoting move.
    #[inline(always)]
    pub const fn new(from: Square, to: Square) -> Move {
        Move {
            from,
            to,
            promo: None,
        }
    }

    /// A promoting move.
    #[inline(always)]
    pub const fn with_promo(from: Square, to: Square, promo: PieceKind) -> Move {
        Move {
            from,
            to,
            promo: Some(promo),
        }
    }

    /// UCI string, e.g. `"e2e4"`, `"e7e8q"`.
    pub fn to_uci(&self) -> String {
        let mut s = square_name(self.from);
        s.push_str(&square_name(self.to));
        if let Some(p) = self.promo {
            s.push(p.to_char());
        }
        s
    }

    /// Parses a UCI move string (`"e2e4"`, `"a7a8n"`). The promotion letter
    /// may be in either case; only `q r b n` are accepted.
    pub fn from_uci(s: &str) -> Result<Move, ParseError> {
        let err = |reason| ParseError {
            input: s.to_string(),
            reason,
        };
        if !s.is_ascii() || !(s.len() == 4 || s.len() == 5) {
            return Err(err("expected 4 or 5 ASCII characters"));
        }
        let from = parse_square(&s[0..2]).ok_or_else(|| err("bad origin square"))?;
        let to = parse_square(&s[2..4]).ok_or_else(|| err("bad destination square"))?;
        if from == to {
            return Err(err("origin equals destination"));
        }
        let promo = match s.as_bytes().get(4) {
            None => None,
            Some(&c) => match PieceKind::from_char(c as char) {
                Some(
                    k
                    @ (PieceKind::Queen | PieceKind::Rook | PieceKind::Bishop | PieceKind::Knight),
                ) => Some(k),
                _ => return Err(err("bad promotion piece")),
            },
        };
        Ok(Move { from, to, promo })
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

impl std::str::FromStr for Move {
    type Err = ParseError;
    fn from_str(s: &str) -> Result<Move, ParseError> {
        Move::from_uci(s)
    }
}

/// Capacity of a [`MoveList`]. The maximum number of FoW-legal moves in any
/// position is well below this (218 is the known maximum for standard chess;
/// FoW pseudo-legal counts are bounded by the same piece-mobility limits).
pub const MAX_MOVES: usize = 320;

/// Fixed-capacity, stack-allocated list of moves. Dereferences to `[Move]`,
/// so `len()`, `iter()`, `contains()`, `sort()` etc. are available.
pub struct MoveList {
    len: usize,
    moves: [MaybeUninit<Move>; MAX_MOVES],
}

impl MoveList {
    /// An empty list.
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList {
            len: 0,
            moves: [const { MaybeUninit::uninit() }; MAX_MOVES],
        }
    }

    /// Appends a move. Panics if the list is full (cannot happen for moves
    /// generated from a real position).
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        assert!(self.len < MAX_MOVES, "MoveList overflow");
        self.moves[self.len] = MaybeUninit::new(m);
        self.len += 1;
    }

    /// Removes all moves.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Keeps only the moves satisfying `f`, preserving order.
    pub fn retain(&mut self, mut f: impl FnMut(&Move) -> bool) {
        let mut w = 0;
        for r in 0..self.len {
            let m = self[r];
            if f(&m) {
                self.moves[w] = MaybeUninit::new(m);
                w += 1;
            }
        }
        self.len = w;
    }

    /// The moves as a slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        // SAFETY: the first `len` entries have been initialised by `push`
        // (or `retain`, which only writes initialised values), and
        // `MaybeUninit<Move>` has the same layout as `Move`.
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr() as *const Move, self.len) }
    }

    /// The moves as a mutable slice.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        // SAFETY: as in `as_slice`.
        unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr() as *mut Move, self.len) }
    }

    /// The moves as a `Vec`.
    pub fn to_vec(&self) -> Vec<Move> {
        self.as_slice().to_vec()
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::new()
    }
}

impl Clone for MoveList {
    fn clone(&self) -> Self {
        let mut out = MoveList::new();
        for &m in self.iter() {
            out.push(m);
        }
        out
    }
}

impl Deref for MoveList {
    type Target = [Move];
    #[inline(always)]
    fn deref(&self) -> &[Move] {
        self.as_slice()
    }
}

impl DerefMut for MoveList {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Move] {
        self.as_mut_slice()
    }
}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for MoveList {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for MoveList {}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Owning iterator over a [`MoveList`].
pub struct MoveListIntoIter {
    list: MoveList,
    pos: usize,
}

impl Iterator for MoveListIntoIter {
    type Item = Move;
    #[inline]
    fn next(&mut self) -> Option<Move> {
        let m = self.list.as_slice().get(self.pos).copied();
        self.pos += 1;
        m
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.list.len.saturating_sub(self.pos);
        (n, Some(n))
    }
}

impl ExactSizeIterator for MoveListIntoIter {}

impl IntoIterator for MoveList {
    type Item = Move;
    type IntoIter = MoveListIntoIter;
    fn into_iter(self) -> MoveListIntoIter {
        MoveListIntoIter { list: self, pos: 0 }
    }
}

impl FromIterator<Move> for MoveList {
    fn from_iter<I: IntoIterator<Item = Move>>(iter: I) -> Self {
        let mut l = MoveList::new();
        for m in iter {
            l.push(m);
        }
        l
    }
}

impl Extend<Move> for MoveList {
    fn extend<I: IntoIterator<Item = Move>>(&mut self, iter: I) {
        for m in iter {
            self.push(m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::squares::*;

    #[test]
    fn uci_round_trip() {
        let m = Move::from_uci("e2e4").unwrap();
        assert_eq!(m, Move::new(E2, E4));
        assert_eq!(m.to_uci(), "e2e4");
        let p = Move::from_uci("a7a8n").unwrap();
        assert_eq!(p, Move::with_promo(A7, A8, PieceKind::Knight));
        assert_eq!(p.to_uci(), "a7a8n");
        assert_eq!(
            Move::from_uci("a7a8Q").unwrap().promo,
            Some(PieceKind::Queen)
        );
        for bad in ["", "e2", "e2e9", "e2e4k", "e2e4p", "e2e2", "e2e4qq", "é2e4"] {
            assert!(Move::from_uci(bad).is_err(), "{bad}");
        }
        assert_eq!("g1f3".parse::<Move>().unwrap(), Move::new(G1, F3));
    }

    #[test]
    fn move_list_basics() {
        let mut l = MoveList::new();
        assert!(l.is_empty());
        l.push(Move::new(0, 1));
        l.push(Move::new(2, 3));
        l.push(Move::new(4, 5));
        assert_eq!(l.len(), 3);
        assert!(l.contains(&Move::new(2, 3)));
        l.retain(|m| m.from != 2);
        assert_eq!(l.to_vec(), vec![Move::new(0, 1), Move::new(4, 5)]);
        let c = l.clone();
        assert_eq!(c, l);
        let v: Vec<Move> = l.into_iter().collect();
        assert_eq!(v.len(), 2);
    }
}
