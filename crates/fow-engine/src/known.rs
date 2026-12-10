//! The "known board": own pieces plus the enemy pieces currently visible,
//! with every fogged square assumed empty.
//!
//! Heuristic engines evaluate moves on it: attacks, hanging pieces and the
//! squares that would become visible after a move. It is built from an
//! [`Observation`] only; [`KnownBoard::from_position`] (full information) is
//! for referee-side code and cheating reference players.

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks, pawn_attacks_set, sliders};
use fow_core::bitboard::{bb, squares_of, RANK_3, RANK_6};
use fow_core::castling::{geometry, CastleSide};
use fow_core::{file_of, Bitboard, Color, Move, Observation, PieceKind, Position, Square};

/// Own pieces + known enemy pieces, by kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KnownBoard {
    /// The side whose view this is.
    pub us: Color,
    pub own: [Bitboard; 6],
    pub enemy: [Bitboard; 6],
}

/// Result of [`KnownBoard::apply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Applied {
    pub board: KnownBoard,
    /// Kind of the piece that moved (a pawn for promotions).
    pub moved: PieceKind,
    /// Kind of the piece placed on the destination.
    pub placed: PieceKind,
    /// Captured enemy piece, if any (and its square, which differs from the
    /// destination for en passant).
    pub captured: Option<(PieceKind, Square)>,
    /// The move was castling.
    pub castle: Option<CastleSide>,
}

/// Squares attacked by a piece of `kind` and colour `c` on `sq` given
/// occupancy `occ` (pawns: capture squares only).
#[inline]
pub fn piece_attacks(kind: PieceKind, c: Color, sq: Square, occ: Bitboard) -> Bitboard {
    let t = sliders();
    match kind {
        PieceKind::Pawn => pawn_attacks(c, sq),
        PieceKind::Knight => knight_attacks(sq),
        PieceKind::Bishop => t.bishop(sq, occ),
        PieceKind::Rook => t.rook(sq, occ),
        PieceKind::Queen => t.queen(sq, occ),
        PieceKind::King => king_attacks(sq),
    }
}

#[inline]
fn kind_at(set: &[Bitboard; 6], sq: Square) -> Option<PieceKind> {
    let b = bb(sq);
    PieceKind::ALL.into_iter().find(|k| set[k.index()] & b != 0)
}

impl KnownBoard {
    /// Own pieces and visible enemy pieces of an observation.
    pub fn from_observation(obs: &Observation) -> KnownBoard {
        KnownBoard {
            us: obs.observer,
            own: obs.own,
            enemy: obs.enemy_visible,
        }
    }

    /// Full-information board of `us` (every enemy piece known). **Referee /
    /// oracle use only.**
    pub fn from_position(pos: &Position, us: Color) -> KnownBoard {
        let mut own = [0; 6];
        let mut enemy = [0; 6];
        for k in PieceKind::ALL {
            own[k.index()] = pos.pieces(us, k);
            enemy[k.index()] = pos.pieces(!us, k);
        }
        KnownBoard { us, own, enemy }
    }

    #[inline]
    pub fn own_occ(&self) -> Bitboard {
        self.own.iter().fold(0, |a, &b| a | b)
    }

    #[inline]
    pub fn enemy_occ(&self) -> Bitboard {
        self.enemy.iter().fold(0, |a, &b| a | b)
    }

    #[inline]
    pub fn occ(&self) -> Bitboard {
        self.own_occ() | self.enemy_occ()
    }

    #[inline]
    pub fn own_kind_at(&self, sq: Square) -> Option<PieceKind> {
        kind_at(&self.own, sq)
    }

    #[inline]
    pub fn enemy_kind_at(&self, sq: Square) -> Option<PieceKind> {
        kind_at(&self.enemy, sq)
    }

    /// Our king's square.
    #[inline]
    pub fn king(&self) -> Option<Square> {
        let k = self.own[PieceKind::King.index()];
        (k != 0).then(|| k.trailing_zeros() as Square)
    }

    /// The (known) enemy king's square.
    #[inline]
    pub fn enemy_king(&self) -> Option<Square> {
        let k = self.enemy[PieceKind::King.index()];
        (k != 0).then(|| k.trailing_zeros() as Square)
    }

    /// Pieces of one side that attack `sq` under occupancy `occ`.
    /// `ours = true` for our pieces, `false` for the known enemy pieces.
    pub fn attackers(&self, ours: bool, sq: Square, occ: Bitboard) -> Bitboard {
        let t = sliders();
        let (p, c) = if ours {
            (&self.own, self.us)
        } else {
            (&self.enemy, !self.us)
        };
        let diag = p[PieceKind::Bishop.index()] | p[PieceKind::Queen.index()];
        let ortho = p[PieceKind::Rook.index()] | p[PieceKind::Queen.index()];
        let mut a = (pawn_attacks(!c, sq) & p[PieceKind::Pawn.index()])
            | (knight_attacks(sq) & p[PieceKind::Knight.index()])
            | (king_attacks(sq) & p[PieceKind::King.index()]);
        if diag != 0 {
            a |= t.bishop(sq, occ) & diag;
        }
        if ortho != 0 {
            a |= t.rook(sq, occ) & ortho;
        }
        a
    }

    /// Whether a known enemy piece attacks `sq` (occupancy = known board).
    #[inline]
    pub fn enemy_attacks(&self, sq: Square) -> bool {
        self.attackers(false, sq, self.occ()) != 0
    }

    /// Least valuable kind among `set`, which holds pieces of one side.
    pub fn least_kind(&self, ours: bool, set: Bitboard) -> Option<PieceKind> {
        let p = if ours { &self.own } else { &self.enemy };
        PieceKind::ALL
            .into_iter()
            .find(|k| p[k.index()] & set != 0)
    }

    /// Plays our move `m` on the known board. `ep` is the observation's
    /// en-passant square (needed to recognise e.p. captures). `m` must be
    /// one of the observation's legal moves.
    pub fn apply(&self, m: Move, ep: Option<Square>) -> Applied {
        let mut b = *self;
        let moved = self
            .own_kind_at(m.from)
            .expect("KnownBoard::apply: no own piece on origin");
        let mut captured = self.enemy_kind_at(m.to).map(|k| (k, m.to));
        if captured.is_none()
            && moved == PieceKind::Pawn
            && Some(m.to) == ep
            && file_of(m.from) != file_of(m.to)
        {
            let victim = match self.us {
                Color::White => m.to - 8,
                Color::Black => m.to + 8,
            };
            captured = Some((PieceKind::Pawn, victim));
        }
        if let Some((k, sq)) = captured {
            b.enemy[k.index()] &= !bb(sq);
        }
        let placed = m.promo.unwrap_or(moved);
        b.own[moved.index()] &= !bb(m.from);
        b.own[placed.index()] |= bb(m.to);
        let mut castle = None;
        if moved == PieceKind::King && m.from.abs_diff(m.to) == 2 {
            let side = if m.to > m.from {
                CastleSide::Kingside
            } else {
                CastleSide::Queenside
            };
            let g = geometry(self.us, side);
            let r = PieceKind::Rook.index();
            b.own[r] = (b.own[r] & !bb(g.rook_from)) | bb(g.rook_to);
            castle = Some(side);
        }
        Applied {
            board: b,
            moved,
            placed,
            captured,
            castle,
        }
    }

    /// Our visibility on the known board as if we were to move (no e.p., no
    /// castling destinations): own squares, slider rays (through fog, which
    /// is assumed empty) up to the first piece, leaper targets, pawn pushes
    /// onto empty squares and pawn captures of known enemy pieces.
    pub fn visibility(&self) -> Bitboard {
        let t = sliders();
        let own = self.own_occ();
        let enemy = self.enemy_occ();
        let occ = own | enemy;
        let mut v = own;
        for sq in squares_of(self.own[PieceKind::Knight.index()]) {
            v |= knight_attacks(sq);
        }
        let q = self.own[PieceKind::Queen.index()];
        for sq in squares_of(self.own[PieceKind::Bishop.index()] | q) {
            v |= t.bishop(sq, occ);
        }
        for sq in squares_of(self.own[PieceKind::Rook.index()] | q) {
            v |= t.rook(sq, occ);
        }
        for sq in squares_of(self.own[PieceKind::King.index()]) {
            v |= king_attacks(sq);
        }
        let pawns = self.own[PieceKind::Pawn.index()];
        let empty = !occ;
        match self.us {
            Color::White => {
                let s = (pawns << 8) & empty;
                v |= s | (((s & RANK_3) << 8) & empty);
            }
            Color::Black => {
                let s = (pawns >> 8) & empty;
                v |= s | (((s & RANK_6) >> 8) & empty);
            }
        }
        v | (pawn_attacks_set(self.us, pawns) & enemy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::types::squares::*;
    use fow_core::Game;

    #[test]
    fn apply_and_attacks() {
        let pos = Position::from_fen("4k3/8/8/3p4/4P3/8/8/R3K2R w KQ - 0 1").unwrap();
        let obs = pos.observation(Color::White);
        let kb = KnownBoard::from_observation(&obs);
        assert_eq!(kb.king(), Some(E1));
        assert_eq!(kb.enemy_kind_at(D5), Some(PieceKind::Pawn));
        assert!(kb.enemy_attacks(E4));
        let a = kb.apply(Move::new(E4, D5), obs.ep_square);
        assert_eq!(a.captured, Some((PieceKind::Pawn, D5)));
        assert_eq!(a.board.enemy_occ(), 0);
        let c = kb.apply(Move::new(E1, G1), None);
        assert_eq!(c.castle, Some(CastleSide::Kingside));
        assert_eq!(c.board.own[PieceKind::Rook.index()], bb(A1) | bb(F1));
        assert_eq!(c.board.king(), Some(G1));
        // Full-information visibility equals the referee's (no e.p./castling
        // subtleties in this position after castling).
        let full = KnownBoard::from_position(&pos, Color::White);
        assert_eq!(full.visibility() | bb(G1) | bb(C1), pos.visible(Color::White) | bb(G1) | bb(C1));
    }

    #[test]
    fn en_passant_apply() {
        let mut g = Game::from_fen("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1").unwrap();
        g.push(Move::from_uci("d7d5").unwrap()).unwrap();
        let obs = g.observation(Color::White);
        assert_eq!(obs.ep_square, Some(D6));
        let kb = KnownBoard::from_observation(&obs);
        let a = kb.apply(Move::new(E5, D6), obs.ep_square);
        assert_eq!(a.captured, Some((PieceKind::Pawn, D5)));
        assert_eq!(a.board.enemy[PieceKind::Pawn.index()], 0);
    }

    #[test]
    fn known_visibility_matches_referee_without_fog() {
        // With every enemy piece known, visibility on the known board equals
        // the referee's visibility for the non-moving side (no e.p.).
        let mut rng = fow_core::rng::Rng::new(5);
        for _ in 0..50 {
            let mut g = Game::new();
            for _ in 0..60 {
                if g.is_over() {
                    break;
                }
                let lm = g.legal_moves();
                g.push(lm[rng.below(lm.len())]).unwrap();
                let pos = g.position();
                let them = !pos.side_to_move();
                let kb = KnownBoard::from_position(pos, them);
                let mut castle = 0;
                for side in CastleSide::ALL {
                    if pos.can_castle(them, side) {
                        castle |= bb(geometry(them, side).king_to);
                    }
                }
                assert_eq!(kb.visibility() | castle, pos.visible(them), "{pos:?}");
            }
        }
    }
}
