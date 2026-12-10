//! The full (referee-side) board state: [`Position`].
//!
//! `Position` is a small `Clone` value (copy-make; there is no unmake). It
//! keeps per-kind and per-colour bitboards plus a mailbox for O(1)
//! [`Position::piece_at`], and an incrementally updated Zobrist key.
//!
//! All "legal moves" are FoW-legal moves: pseudo-legal moves with no notion
//! of check; castling needs only the right and empty squares between king
//! and rook; king captures are ordinary moves.

use std::fmt;

use crate::attacks::{king_attacks, knight_attacks, pawn_attacks, pawn_attacks_set, sliders};
use crate::bitboard::{bb, squares_of, RANK_3, RANK_6};
use crate::castling::{geometry, CastleSide, CastlingRights, RIGHTS_MASK};
use crate::movegen::{generate, GenInput};
use crate::moves::{Move, MoveList};
use crate::observation::Observation;
use crate::types::{file_of, Bitboard, Color, Piece, PieceKind, Square};
use crate::zobrist::{piece_key, KEYS};

/// Mailbox code for an empty square.
const NO_PIECE: u8 = 12;

const fn decode_piece(code: u8) -> Option<Piece> {
    if code >= NO_PIECE {
        None
    } else {
        let color = if code >= 6 {
            Color::Black
        } else {
            Color::White
        };
        Some(Piece::new(
            color,
            PieceKind::from_index((code % 6) as usize),
        ))
    }
}

/// What [`Position::make_move`] did; enough to interpret (or undo) the move.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MoveUndoInfo {
    /// The piece that moved (a pawn for promotions).
    pub moved: Piece,
    /// The piece captured, if any (the pawn for en passant).
    pub captured: Option<Piece>,
    /// Square the captured piece stood on (differs from `m.to` for e.p.).
    pub capture_square: Option<Square>,
    /// The move was an en-passant capture.
    pub en_passant: bool,
    /// The move was castling on this side.
    pub castling: Option<CastleSide>,
    /// The move was a pawn double push.
    pub double_push: bool,
    /// State before the move.
    pub prev_castling: CastlingRights,
    pub prev_ep: Option<Square>,
    pub prev_halfmove: u32,
}

impl MoveUndoInfo {
    #[inline]
    pub fn is_capture(&self) -> bool {
        self.captured.is_some()
    }

    /// The move captured a king (ends the game).
    #[inline]
    pub fn captured_king(&self) -> bool {
        matches!(self.captured, Some(p) if p.kind == PieceKind::King)
    }
}

/// A complete chess position (piece placement, side to move, castling
/// rights, raw en-passant square, clocks).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Position {
    by_kind: [Bitboard; 6],
    by_color: [Bitboard; 2],
    board: [u8; 64],
    side: Color,
    castling: CastlingRights,
    ep: Option<Square>,
    halfmove: u32,
    fullmove: u32,
    /// Zobrist key of placement + side + castling (no e.p.).
    key: u64,
}

impl Default for Position {
    fn default() -> Self {
        Position::startpos()
    }
}

/// Standard starting position FEN.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    /// An empty board, White to move, no rights.
    pub fn empty() -> Position {
        let mut p = Position {
            by_kind: [0; 6],
            by_color: [0; 2],
            board: [NO_PIECE; 64],
            side: Color::White,
            castling: CastlingRights::NONE,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            key: 0,
        };
        p.key = p.compute_key();
        p
    }

    /// The standard initial position.
    pub fn startpos() -> Position {
        Position::from_fen(START_FEN).expect("valid start FEN")
    }

    // ----- construction helpers (used by FEN parsing) -----

    /// Places `piece` on the empty square `sq` (updates the key).
    pub(crate) fn put_piece(&mut self, sq: Square, piece: Piece) {
        debug_assert_eq!(self.board[sq as usize], NO_PIECE);
        let b = bb(sq);
        self.by_kind[piece.kind.index()] |= b;
        self.by_color[piece.color.index()] |= b;
        self.board[sq as usize] = piece.index() as u8;
        self.key ^= piece_key(piece, sq);
    }

    /// Removes `piece` from `sq` (updates the key).
    #[inline(always)]
    fn remove_piece(&mut self, sq: Square, piece: Piece) {
        let b = bb(sq);
        self.by_kind[piece.kind.index()] ^= b;
        self.by_color[piece.color.index()] ^= b;
        self.board[sq as usize] = NO_PIECE;
        self.key ^= piece_key(piece, sq);
    }

    #[inline(always)]
    fn add_piece(&mut self, sq: Square, piece: Piece) {
        let b = bb(sq);
        self.by_kind[piece.kind.index()] |= b;
        self.by_color[piece.color.index()] |= b;
        self.board[sq as usize] = piece.index() as u8;
        self.key ^= piece_key(piece, sq);
    }

    pub(crate) fn set_state(
        &mut self,
        side: Color,
        castling: CastlingRights,
        ep: Option<Square>,
        halfmove: u32,
        fullmove: u32,
    ) {
        self.side = side;
        self.castling = castling;
        self.ep = ep;
        self.halfmove = halfmove;
        self.fullmove = fullmove;
        self.key = self.compute_key();
    }

    /// Zobrist key (without e.p.) computed from scratch.
    fn compute_key(&self) -> u64 {
        let mut k = 0;
        for sq in 0..64u8 {
            if let Some(p) = self.piece_at(sq) {
                k ^= piece_key(p, sq);
            }
        }
        if self.side == Color::Black {
            k ^= KEYS.black_to_move;
        }
        k ^ KEYS.castling[self.castling.bits() as usize]
    }

    // ----- accessors -----

    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        decode_piece(self.board[sq as usize])
    }

    /// Pieces of colour `c` and kind `k`.
    #[inline(always)]
    pub fn pieces(&self, c: Color, k: PieceKind) -> Bitboard {
        self.by_kind[k.index()] & self.by_color[c.index()]
    }

    /// Pieces of kind `k` of both colours.
    #[inline(always)]
    pub fn pieces_of_kind(&self, k: PieceKind) -> Bitboard {
        self.by_kind[k.index()]
    }

    /// All pieces of colour `c`.
    #[inline(always)]
    pub fn occupancy(&self, c: Color) -> Bitboard {
        self.by_color[c.index()]
    }

    /// All occupied squares.
    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    #[inline(always)]
    pub fn castling_rights(&self) -> CastlingRights {
        self.castling
    }

    /// Raw en-passant square: set after every double push, regardless of
    /// whether an e.p. capture is possible.
    #[inline(always)]
    pub fn ep_square(&self) -> Option<Square> {
        self.ep
    }

    #[inline(always)]
    pub fn halfmove_clock(&self) -> u32 {
        self.halfmove
    }

    #[inline(always)]
    pub fn fullmove_number(&self) -> u32 {
        self.fullmove
    }

    /// Plies played since the start of the game, derived from the fullmove
    /// number and side to move.
    pub fn ply_from_fullmove(&self) -> u32 {
        self.fullmove
            .saturating_sub(1)
            .saturating_mul(2)
            .saturating_add(self.side.index() as u32)
    }

    /// Square of `c`'s king (`None` once it has been captured).
    #[inline]
    pub fn king_square(&self, c: Color) -> Option<Square> {
        let k = self.pieces(c, PieceKind::King);
        (k != 0).then(|| k.trailing_zeros() as Square)
    }

    /// The e.p. destination square if the side to move has a pawn that can
    /// actually capture en passant right now.
    #[inline]
    pub fn ep_capture_square(&self) -> Option<Square> {
        let ep = self.ep?;
        let us = self.side;
        let them = !us;
        if pawn_attacks(them, ep) & self.pieces(us, PieceKind::Pawn) == 0 {
            return None;
        }
        let victim = ep_victim(us, ep);
        if self.pieces(them, PieceKind::Pawn) & bb(victim) == 0 || self.occupied() & bb(ep) != 0 {
            return None;
        }
        Some(ep)
    }

    /// Whether `c` could castle on `side` now (right held, king and rook on
    /// their home squares, squares strictly between them empty). Attacks are
    /// irrelevant in FoW chess.
    #[inline]
    pub fn can_castle(&self, c: Color, side: CastleSide) -> bool {
        if !self.castling.has(c, side) {
            return false;
        }
        let g = geometry(c, side);
        self.occupied() & g.between == 0
            && self.pieces(c, PieceKind::King) & bb(g.king_from) != 0
            && self.pieces(c, PieceKind::Rook) & bb(g.rook_from) != 0
    }

    /// Whether `m` (assumed legal) captures something (including e.p.).
    #[inline]
    pub fn is_capture(&self, m: Move) -> bool {
        self.board[m.to as usize] != NO_PIECE
            || (Some(m.to) == self.ep
                && self.board[m.from as usize]
                    == Piece::new(self.side, PieceKind::Pawn).index() as u8
                && file_of(m.from) != file_of(m.to))
    }

    /// Whether `m` captures a king.
    #[inline]
    pub fn captures_king(&self, m: Move) -> bool {
        matches!(self.piece_at(m.to), Some(p) if p.kind == PieceKind::King)
    }

    // ----- move generation -----

    #[inline(always)]
    fn gen_input(&self, c: Color) -> GenInput {
        let own_occ = self.by_color[c.index()];
        let mut own = [0; 6];
        for (k, o) in own.iter_mut().enumerate() {
            *o = self.by_kind[k] & own_occ;
        }
        GenInput {
            us: c,
            own,
            own_occ,
            enemy: self.by_color[(!c).index()],
            empty: !self.occupied(),
            castle: [
                self.can_castle(c, CastleSide::Kingside),
                self.can_castle(c, CastleSide::Queenside),
            ],
            ep: if c == self.side {
                self.ep_capture_square()
            } else {
                None
            },
        }
    }

    /// FoW-legal moves of the side to move.
    #[inline]
    pub fn legal_moves(&self) -> MoveList {
        self.moves_for(self.side)
    }

    /// Moves `c` would have if it were to move (en passant only if `c` is
    /// the side to move).
    #[inline]
    pub fn moves_for(&self, c: Color) -> MoveList {
        let mut list = MoveList::new();
        generate(&self.gen_input(c), &mut list);
        list
    }

    /// Whether `m` is a FoW-legal move for the side to move.
    pub fn is_legal(&self, m: Move) -> bool {
        match self.piece_at(m.from) {
            Some(p) if p.color == self.side => {}
            _ => return false,
        }
        if self.by_color[self.side.index()] & bb(m.to) != 0 {
            return false;
        }
        self.legal_moves().contains(&m)
    }

    /// Plays `m` for the side to move. `m` must be legal (see
    /// [`Position::is_legal`]); behaviour is unspecified otherwise.
    pub fn make_move(&mut self, m: Move) -> MoveUndoInfo {
        let us = self.side;
        let (from, to) = (m.from, m.to);
        let moved = self
            .piece_at(from)
            .expect("make_move: no piece on origin square");
        debug_assert_eq!(moved.color, us, "make_move: moving the opponent's piece");
        let mut info = MoveUndoInfo {
            moved,
            captured: None,
            capture_square: None,
            en_passant: false,
            castling: None,
            double_push: false,
            prev_castling: self.castling,
            prev_ep: self.ep,
            prev_halfmove: self.halfmove,
        };

        if let Some(cap) = self.piece_at(to) {
            self.remove_piece(to, cap);
            info.captured = Some(cap);
            info.capture_square = Some(to);
        } else if moved.kind == PieceKind::Pawn
            && Some(to) == self.ep
            && file_of(from) != file_of(to)
        {
            let victim_sq = ep_victim(us, to);
            let victim = Piece::new(!us, PieceKind::Pawn);
            self.remove_piece(victim_sq, victim);
            info.captured = Some(victim);
            info.capture_square = Some(victim_sq);
            info.en_passant = true;
        }

        self.remove_piece(from, moved);
        let placed = match m.promo {
            Some(k) => Piece::new(us, k),
            None => moved,
        };
        self.add_piece(to, placed);

        if moved.kind == PieceKind::King && from.abs_diff(to) == 2 {
            let side = if to > from {
                CastleSide::Kingside
            } else {
                CastleSide::Queenside
            };
            let g = geometry(us, side);
            let rook = Piece::new(us, PieceKind::Rook);
            self.remove_piece(g.rook_from, rook);
            self.add_piece(g.rook_to, rook);
            info.castling = Some(side);
        }

        if moved.kind == PieceKind::Pawn && from.abs_diff(to) == 16 {
            self.ep = Some((from + to) / 2);
            info.double_push = true;
        } else {
            self.ep = None;
        }

        let new_rights = CastlingRights::from_bits(
            self.castling.bits() & RIGHTS_MASK[from as usize] & RIGHTS_MASK[to as usize],
        );
        if new_rights != self.castling {
            self.key ^= KEYS.castling[self.castling.bits() as usize]
                ^ KEYS.castling[new_rights.bits() as usize];
            self.castling = new_rights;
        }

        if moved.kind == PieceKind::Pawn || info.captured.is_some() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.side = !us;
        self.key ^= KEYS.black_to_move;
        info
    }

    /// Copy-make convenience: the position after `m`.
    #[inline]
    pub fn after(&self, m: Move) -> Position {
        let mut p = self.clone();
        p.make_move(m);
        p
    }

    // ----- visibility & observation -----

    /// Squares visible to `c` (DESIGN.md §2): own squares, destinations of
    /// every move `c` would have if it were to move, and — when `c` is to
    /// move and can capture en passant — the e.p. destination and the square
    /// of the enemy pawn that can be captured.
    pub fn visible(&self, c: Color) -> Bitboard {
        let t = sliders();
        let own = self.by_color[c.index()];
        let enemy = self.by_color[(!c).index()];
        let occ = own | enemy;
        // Own squares are visible, so attack sets need no `& !own`.
        let mut v = own;
        for sq in squares_of(self.pieces(c, PieceKind::Knight)) {
            v |= knight_attacks(sq);
        }
        let queens = self.pieces(c, PieceKind::Queen);
        for sq in squares_of(self.pieces(c, PieceKind::Bishop) | queens) {
            v |= t.bishop(sq, occ);
        }
        for sq in squares_of(self.pieces(c, PieceKind::Rook) | queens) {
            v |= t.rook(sq, occ);
        }
        for sq in squares_of(self.pieces(c, PieceKind::King)) {
            v |= king_attacks(sq);
        }
        let pawns = self.pieces(c, PieceKind::Pawn);
        let empty = !occ;
        match c {
            Color::White => {
                let s = (pawns << 8) & empty;
                v |= s | (((s & RANK_3) << 8) & empty);
            }
            Color::Black => {
                let s = (pawns >> 8) & empty;
                v |= s | (((s & RANK_6) >> 8) & empty);
            }
        }
        v |= pawn_attacks_set(c, pawns) & enemy;
        if c == self.side {
            if let Some(ep) = self.ep_capture_square() {
                v |= bb(ep) | bb(ep_victim(c, ep));
            }
        }
        for side in CastleSide::ALL {
            if self.can_castle(c, side) {
                v |= bb(geometry(c, side).king_to);
            }
        }
        v
    }

    /// What `c` observes in this position. `last_own_move` and `outcome` are
    /// `None` and `ply` is derived from the fullmove number; use
    /// [`crate::Game::observation`] for the referee's full observation.
    pub fn observation(&self, c: Color) -> Observation {
        let visible = self.visible(c);
        let own_occ = self.by_color[c.index()];
        let enemy_occ = self.by_color[(!c).index()] & visible;
        let mut own = [0; 6];
        let mut enemy_visible = [0; 6];
        for k in 0..6 {
            own[k] = self.by_kind[k] & own_occ;
            enemy_visible[k] = self.by_kind[k] & enemy_occ;
        }
        Observation {
            observer: c,
            side_to_move: self.side,
            ply: self.ply_from_fullmove(),
            visible,
            own,
            enemy_visible,
            own_castling: self.castling.of(c),
            castle_legal: [
                self.can_castle(c, CastleSide::Kingside),
                self.can_castle(c, CastleSide::Queenside),
            ],
            ep_square: if c == self.side {
                self.ep_capture_square()
            } else {
                None
            },
            last_own_move: None,
            outcome: None,
        }
    }

    // ----- hashing -----

    /// Repetition key: piece placement, side to move, castling rights, and
    /// the e.p. file only if the side to move can capture en passant.
    #[inline]
    pub fn zobrist(&self) -> u64 {
        match self.ep_capture_square() {
            Some(ep) => self.key ^ KEYS.ep_file[file_of(ep) as usize],
            None => self.key,
        }
    }

    /// [`Position::zobrist`] recomputed from scratch (for testing the
    /// incremental update).
    pub fn zobrist_from_scratch(&self) -> u64 {
        let k = self.compute_key();
        match self.ep_capture_square() {
            Some(ep) => k ^ KEYS.ep_file[file_of(ep) as usize],
            None => k,
        }
    }

    // ----- attacks -----

    /// Whether `by` attacks `sq`, i.e. could capture a piece of the other
    /// colour standing on `sq` if `by` were to move (pawns diagonally; en
    /// passant ignored; the occupant of `sq` itself is irrelevant).
    pub fn attacks_square(&self, by: Color, sq: Square) -> bool {
        let t = sliders();
        let occ = self.occupied();
        let them = self.by_color[by.index()];
        let k = &self.by_kind;
        let diag = (k[PieceKind::Bishop.index()] | k[PieceKind::Queen.index()]) & them;
        let ortho = (k[PieceKind::Rook.index()] | k[PieceKind::Queen.index()]) & them;
        pawn_attacks(!by, sq) & k[PieceKind::Pawn.index()] & them != 0
            || knight_attacks(sq) & k[PieceKind::Knight.index()] & them != 0
            || king_attacks(sq) & k[PieceKind::King.index()] & them != 0
            || (diag != 0 && t.bishop(sq, occ) & diag != 0)
            || (ortho != 0 && t.rook(sq, occ) & ortho != 0)
    }

    /// Set of `by`'s pieces attacking `sq` (same semantics as
    /// [`Position::attacks_square`]).
    pub fn attackers_of(&self, by: Color, sq: Square) -> Bitboard {
        let t = sliders();
        let occ = self.occupied();
        let them = self.by_color[by.index()];
        let k = &self.by_kind;
        let diag = k[PieceKind::Bishop.index()] | k[PieceKind::Queen.index()];
        let ortho = k[PieceKind::Rook.index()] | k[PieceKind::Queen.index()];
        ((pawn_attacks(!by, sq) & k[PieceKind::Pawn.index()])
            | (knight_attacks(sq) & k[PieceKind::Knight.index()])
            | (king_attacks(sq) & k[PieceKind::King.index()])
            | (t.bishop(sq, occ) & diag)
            | (t.rook(sq, occ) & ortho))
            & them
    }

    // ----- perft -----

    /// Number of leaf nodes of the FoW-legal move tree of the given depth.
    /// A position in which a king has just been captured is a terminal
    /// leaf (counted once, not expanded). 50-move/repetition are ignored.
    pub fn perft(&self, depth: u32) -> u64 {
        if depth == 0 || self.pieces(self.side, PieceKind::King) == 0 {
            return 1;
        }
        let moves = self.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut n = 0;
        for &m in moves.iter() {
            if self.captures_king(m) {
                n += 1;
            } else {
                let mut child = self.clone();
                child.make_move(m);
                n += child.perft(depth - 1);
            }
        }
        n
    }

    /// Per-root-move perft counts (for debugging against other engines).
    pub fn perft_divide(&self, depth: u32) -> Vec<(Move, u64)> {
        let mut out: Vec<(Move, u64)> = self
            .legal_moves()
            .iter()
            .map(|&m| {
                let n = if depth <= 1 {
                    1
                } else {
                    self.after(m).perft(depth - 1)
                };
                (m, n)
            })
            .collect();
        out.sort();
        out
    }
}

/// Square of the pawn captured by an e.p. capture of `us` onto `ep`.
#[inline(always)]
pub(crate) const fn ep_victim(us: Color, ep: Square) -> Square {
    match us {
        Color::White => ep - 8,
        Color::Black => ep + 8,
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position({})", self.to_fen())
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8u8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8u8 {
                let c = self
                    .piece_at(rank * 8 + file)
                    .map_or('.', |p| p.to_fen_char());
                write!(f, "{c} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        write!(f, "{}", self.to_fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn incremental_zobrist_matches_recomputation() {
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
        ];
        let mut rng = Rng::new(99);
        for fen in fens {
            for _ in 0..200 {
                let mut p = Position::from_fen(fen).unwrap();
                for _ in 0..120 {
                    let moves = p.legal_moves();
                    if moves.is_empty() || p.king_square(p.side).is_none() {
                        break;
                    }
                    let m = moves[rng.below(moves.len())];
                    p.make_move(m);
                    assert_eq!(p.key, p.compute_key(), "{}", p.to_fen());
                    assert_eq!(p.zobrist(), p.zobrist_from_scratch());
                    let reparsed = Position::from_fen(&p.to_fen()).unwrap();
                    assert_eq!(reparsed.zobrist(), p.zobrist());
                }
            }
        }
    }
}
