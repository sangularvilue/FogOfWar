//! Last-resort recovery: constraint sampling of full positions from the
//! current observation plus a little remembered history (material we
//! captured, where enemy pieces were last seen).
//!
//! Fixed: our pieces, every visible square (enemy pieces shown, the rest
//! empty), castling of our side, side to move, e.p. Free: the remaining enemy
//! pieces (exact count = initial − captured by us; kinds = initial kinds
//! minus captures, with visible surpluses explained as promotions of pawns),
//! which are placed on fogged squares, preferring the squares where a piece
//! of that kind was last seen. Hard constraints known to follow from the
//! observation are honoured directly (a fogged square in front of our pawn
//! must be occupied; a fogged square diagonally in front of our pawn must be
//! empty); every candidate is finally verified with
//! `observation(me).same_info(obs)`.

use fow_core::bitboard::{bb, squares_of};
use fow_core::castling::{geometry, CastleSide};
use fow_core::rng::Rng;
use fow_core::{
    attacks::pawn_attacks_set, rank_of, Bitboard, Color, Move, Observation, Piece, PieceKind,
    Position, Square,
};

use crate::key::{same_state, state_hash};

/// What the tracker remembers besides the states (all derived from the
/// observation history only).
#[derive(Clone, Debug)]
pub struct Tracker {
    pub me: Color,
    /// Enemy pieces we captured, by kind.
    pub captured: [u32; 6],
    /// Enemy piece kind last seen on each square and the ply it was seen.
    pub last_seen: [Option<(PieceKind, u32)>; 64],
    /// We saw the enemy king's home square without the enemy king.
    pub king_left_home: bool,
    /// We saw the enemy rook home square (kingside, queenside) without an
    /// enemy rook.
    pub rook_left_home: [bool; 2],
    /// The most recent observation.
    pub last_obs: Observation,
}

impl Tracker {
    pub fn new(me: Color, start: &Position) -> Self {
        let obs = start.observation(me);
        let mut t = Tracker {
            me,
            captured: [0; 6],
            last_seen: [None; 64],
            king_left_home: false,
            rook_left_home: [false; 2],
            last_obs: obs.clone(),
        };
        // Everything in the public start position counts as "seen".
        for sq in 0..64u8 {
            if let Some(p) = start.piece_at(sq) {
                if p.color != me {
                    t.last_seen[sq as usize] = Some((p.kind, 0));
                }
            }
        }
        t.observe(&obs, None);
        t
    }

    /// Records `obs`; `own_move` is the observer's move that produced it.
    pub fn observe(&mut self, obs: &Observation, own_move: Option<Move>) {
        if let Some(m) = own_move {
            let prev = &self.last_obs;
            let to = bb(m.to);
            let mut cap = None;
            for k in PieceKind::ALL {
                if prev.enemy_visible[k.index()] & to != 0 {
                    cap = Some(k);
                }
            }
            if cap.is_none()
                && prev.own[PieceKind::Pawn.index()] & bb(m.from) != 0
                && prev.ep_square == Some(m.to)
            {
                cap = Some(PieceKind::Pawn);
            }
            if let Some(k) = cap {
                self.captured[k.index()] += 1;
            }
        }
        let opp = !self.me;
        for sq in squares_of(obs.visible) {
            let b = bb(sq);
            self.last_seen[sq as usize] = PieceKind::ALL
                .iter()
                .find(|k| obs.enemy_visible[k.index()] & b != 0)
                .map(|&k| (k, obs.ply));
        }
        let king_home = geometry(opp, CastleSide::Kingside).king_from;
        if obs.visible & bb(king_home) != 0
            && obs.enemy_visible[PieceKind::King.index()] & bb(king_home) == 0
        {
            self.king_left_home = true;
        }
        for side in CastleSide::ALL {
            let r = geometry(opp, side).rook_from;
            if obs.visible & bb(r) != 0 && obs.enemy_visible[PieceKind::Rook.index()] & bb(r) == 0 {
                self.rook_left_home[side.index()] = true;
            }
        }
        self.last_obs = obs.clone();
    }
}

/// Parameters of one constraint-sampling run.
pub struct ConstraintSampler<'a> {
    pub obs: &'a Observation,
    pub start: &'a Position,
    pub tracker: &'a Tracker,
    pub samples: usize,
    pub attempts: usize,
    pub seed: u64,
}

impl ConstraintSampler<'_> {
    /// Distinct positions consistent with `obs`, sorted by state hash
    /// (possibly empty only if the observation is self-contradictory).
    pub fn run(&self) -> Vec<Position> {
        let obs = self.obs;
        let me = obs.observer;
        let opp = !me;
        let mut rng = Rng::new(self.seed);

        // ----- hidden material -----
        let mut expected = [0i32; 6];
        for k in PieceKind::ALL {
            expected[k.index()] = self.start.pieces(opp, k).count_ones() as i32
                - self.tracker.captured[k.index()] as i32;
        }
        let mut hidden = [0i32; 6];
        let mut deficit = 0;
        for k in PieceKind::ALL {
            let v = obs.enemy_visible[k.index()].count_ones() as i32;
            let h = expected[k.index()] - v;
            if h < 0 && k != PieceKind::Pawn {
                deficit += -h; // explained by promotions
            }
            hidden[k.index()] = h.max(0);
        }
        hidden[0] = (hidden[0] - deficit).max(0);
        if obs.enemy_visible[PieceKind::King.index()] == 0 && obs.outcome.is_none() {
            hidden[PieceKind::King.index()] = 1;
        }
        let mut pieces: Vec<PieceKind> = Vec::new();
        for k in [
            PieceKind::King,
            PieceKind::Queen,
            PieceKind::Rook,
            PieceKind::Bishop,
            PieceKind::Knight,
            PieceKind::Pawn,
        ] {
            for _ in 0..hidden[k.index()] {
                pieces.push(k);
            }
        }

        // ----- square constraints -----
        let fog = !obs.visible;
        let own_pawns = obs.own[PieceKind::Pawn.index()];
        let forbidden = fog & pawn_attacks_set(me, own_pawns);
        let occupied_visible = obs.own_occupancy() | obs.enemy_visible_occupancy();
        let mut required: Bitboard = 0;
        for p in squares_of(own_pawns) {
            let (one, two, start_rank) = match me {
                Color::White => (p as i32 + 8, p as i32 + 16, 1),
                Color::Black => (p as i32 - 8, p as i32 - 16, 6),
            };
            if !(0..64).contains(&one) {
                continue;
            }
            let one = one as Square;
            if fog & bb(one) != 0 {
                required |= bb(one);
            } else if rank_of(p) == start_rank && occupied_visible & bb(one) == 0 {
                let two = two as Square;
                if fog & bb(two) != 0 {
                    required |= bb(two);
                }
            }
        }
        // Castling blocked by something we cannot see: one of the fogged
        // squares between king and rook holds an enemy piece.
        let mut one_of: Vec<Bitboard> = Vec::new();
        for side in CastleSide::ALL {
            let i = side.index();
            let g = geometry(me, side);
            if obs.own_castling[i]
                && !obs.castle_legal[i]
                && obs.own[PieceKind::King.index()] & bb(g.king_from) != 0
                && obs.own[PieceKind::Rook.index()] & bb(g.rook_from) != 0
                && occupied_visible & g.between == 0
                && fog & g.between != 0
            {
                one_of.push(fog & g.between);
            }
        }

        // ----- fixed parts of the position -----
        let mut base: [Option<Piece>; 64] = [None; 64];
        for k in PieceKind::ALL {
            for sq in squares_of(obs.own[k.index()]) {
                base[sq as usize] = Some(Piece::new(me, k));
            }
            for sq in squares_of(obs.enemy_visible[k.index()]) {
                base[sq as usize] = Some(Piece::new(opp, k));
            }
        }
        let ep: Option<Square> = if obs.side_to_move == me {
            obs.ep_square
        } else {
            // The opponent is to move: the raw e.p. square is ours if our
            // last move was a double push.
            match obs.last_own_move {
                Some(m)
                    if obs.own[PieceKind::Pawn.index()] & bb(m.to) != 0
                        && m.from.abs_diff(m.to) == 16 =>
                {
                    Some((m.from + m.to) / 2)
                }
                Some(_) => None,
                None if obs.ply == 0 => self.start.ep_square(),
                None => None,
            }
        };
        let p0 = self.start.ply_from_fullmove();
        let fullmove = (p0 + obs.ply) / 2 + 1;

        // Preferred squares per kind (last seen, still fogged, allowed).
        let allowed = fog & !forbidden;
        let mut preferred = [0u64; 6];
        for sq in squares_of(allowed) {
            if let Some((k, _)) = self.tracker.last_seen[sq as usize] {
                preferred[k.index()] |= bb(sq);
            }
        }
        const BACK_RANKS: Bitboard = 0xFF | (0xFF << 56);

        let mut found: Vec<(u64, Position)> = Vec::new();
        let mut pref_prob = 0.8;
        let mut promote_pawns = false;
        for attempt in 0..self.attempts {
            if found.len() >= self.samples {
                break;
            }
            if attempt == self.attempts / 2 && found.is_empty() {
                pref_prob = 0.0;
                promote_pawns = true;
            }
            let mut board = base;
            let mut free = allowed;
            let mut kinds = pieces.clone();
            if promote_pawns && attempt % 2 == 1 {
                for k in kinds.iter_mut() {
                    if *k == PieceKind::Pawn {
                        *k = PieceKind::Queen;
                    }
                }
            }
            // Required squares first.
            let mut req = required;
            if !one_of.is_empty() {
                for set in &one_of {
                    let sq = nth_square(*set, rng.below(set.count_ones() as usize));
                    req |= bb(sq);
                }
            }
            let mut ok = true;
            for r in squares_of(req) {
                if kinds.is_empty() {
                    ok = false;
                    break;
                }
                // Prefer a piece last seen here; pawns cannot stand on rank 1/8.
                let pawn_ok = BACK_RANKS & bb(r) == 0;
                let cands: Vec<usize> = (0..kinds.len())
                    .filter(|&i| {
                        (pawn_ok || kinds[i] != PieceKind::Pawn)
                            && (kinds[i] != PieceKind::King || kinds.len() == 1 || rng.chance(0.5))
                    })
                    .collect();
                if cands.is_empty() {
                    ok = false;
                    break;
                }
                let seen = self.tracker.last_seen[r as usize].map(|x| x.0);
                let pick = cands
                    .iter()
                    .copied()
                    .find(|&i| Some(kinds[i]) == seen && rng.chance(pref_prob))
                    .unwrap_or_else(|| cands[rng.below(cands.len())]);
                board[r as usize] = Some(Piece::new(opp, kinds[pick]));
                kinds.swap_remove(pick);
                free &= !bb(r);
            }
            if !ok {
                continue;
            }
            for &k in &kinds {
                let mut cand = free;
                if k == PieceKind::Pawn {
                    cand &= !BACK_RANKS;
                }
                if cand == 0 {
                    ok = false;
                    break;
                }
                let pref = cand & preferred[k.index()];
                let sq = if pref != 0 && rng.chance(pref_prob) {
                    nth_square(pref, rng.below(pref.count_ones() as usize))
                } else {
                    nth_square(cand, rng.below(cand.count_ones() as usize))
                };
                board[sq as usize] = Some(Piece::new(opp, k));
                free &= !bb(sq);
            }
            if !ok {
                continue;
            }
            let castling = self.castling_field(&board, opp);
            let fen = board_fen(&board, obs.side_to_move, &castling, ep, fullmove);
            let Ok(pos) = Position::from_fen(&fen) else {
                continue;
            };
            if !pos.observation(me).same_info(obs) {
                continue;
            }
            let h = state_hash(&pos);
            if !found
                .iter()
                .any(|(fh, fp)| *fh == h && same_state(fp, &pos))
            {
                found.push((h, pos));
            }
        }
        found.sort_by_key(|x| x.0);
        found.into_iter().map(|x| x.1).collect()
    }

    /// Castling field: our rights as observed; enemy rights if the start
    /// position had them and we never saw king or rook leave home.
    fn castling_field(&self, board: &[Option<Piece>; 64], opp: Color) -> String {
        let me = self.obs.observer;
        let mut s = String::new();
        for c in [Color::White, Color::Black] {
            for side in CastleSide::ALL {
                let has = if c == me {
                    self.obs.own_castling[side.index()]
                } else {
                    let g = geometry(opp, side);
                    self.start.castling_rights().has(opp, side)
                        && !self.tracker.king_left_home
                        && !self.tracker.rook_left_home[side.index()]
                        && board[g.king_from as usize] == Some(Piece::new(opp, PieceKind::King))
                        && board[g.rook_from as usize] == Some(Piece::new(opp, PieceKind::Rook))
                };
                if has {
                    let ch = match side {
                        CastleSide::Kingside => 'k',
                        CastleSide::Queenside => 'q',
                    };
                    s.push(if c == Color::White {
                        ch.to_ascii_uppercase()
                    } else {
                        ch
                    });
                }
            }
        }
        if s.is_empty() {
            s.push('-');
        }
        s
    }
}

fn nth_square(b: Bitboard, n: usize) -> Square {
    let mut b = b;
    for _ in 0..n {
        b &= b - 1;
    }
    b.trailing_zeros() as Square
}

fn board_fen(
    board: &[Option<Piece>; 64],
    side: Color,
    castling: &str,
    ep: Option<Square>,
    fullmove: u32,
) -> String {
    let mut s = String::with_capacity(90);
    for rank in (0..8u8).rev() {
        let mut empty = 0;
        for file in 0..8u8 {
            match board[(rank * 8 + file) as usize] {
                Some(p) => {
                    if empty > 0 {
                        s.push(char::from(b'0' + empty));
                        empty = 0;
                    }
                    s.push(p.to_fen_char());
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            s.push(char::from(b'0' + empty));
        }
        if rank > 0 {
            s.push('/');
        }
    }
    s.push(' ');
    s.push(if side == Color::White { 'w' } else { 'b' });
    s.push(' ');
    s.push_str(castling);
    s.push(' ');
    match ep {
        Some(e) => s.push_str(&fow_core::square_name(e)),
        None => s.push('-'),
    }
    s.push_str(&format!(" 0 {fullmove}"));
    s
}
