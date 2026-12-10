//! Neural-network encodings, always from the observer's point of view.
//!
//! Boards are flipped vertically for Black (`sq' = sq ^ 56`) so the observer
//! always plays "up the board".
//!
//! **Planes** ([`observation_planes`], `NUM_PLANES × 64` floats, plane-major,
//! index `plane * 64 + sq'`): 0–5 own P,N,B,R,Q,K; 6–11 visible enemy
//! P,N,B,R,Q,K; 12 visible mask; 13 own kingside right (constant plane);
//! 14 own queenside right; 15 all ones.
//!
//! **Actions** (AlphaZero 8×8×73): `action = from_sq' * 73 + plane`.
//! Planes 0–55 are queen-like moves `direction * 7 + (distance - 1)` with
//! directions N, NE, E, SE, S, SW, W, NW (mover's view); planes 56–63 knight
//! moves (file, rank deltas) (+1,+2), (+2,+1), (+2,−1), (+1,−2), (−1,−2),
//! (−2,−1), (−2,+1), (−1,+2); planes 64–72 under-promotions
//! `64 + 3 * piece + dir` with piece N, B, R and dir capture-left (file −1),
//! straight, capture-right (file +1). Queen promotions (and castling, as a
//! two-square king move) use the queen-like planes.

use crate::bitboard::{bb, squares_of};
use crate::moves::Move;
use crate::observation::Observation;
use crate::types::{file_of, make_square, rank_of, Bitboard, Color, PieceKind, Square};

/// Number of input planes.
pub const NUM_PLANES: usize = 16;
/// Number of policy actions (8 × 8 × 73).
pub const NUM_ACTIONS: usize = 4672;
/// Action planes per origin square.
pub const PLANES_PER_SQUARE: usize = 73;

const QUEEN_DIRS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

const UNDERPROMOTIONS: [PieceKind; 3] = [PieceKind::Knight, PieceKind::Bishop, PieceKind::Rook];

/// Square as seen by `c` (flipped vertically for Black).
#[inline(always)]
pub const fn orient(sq: Square, c: Color) -> Square {
    match c {
        Color::White => sq,
        Color::Black => sq ^ 56,
    }
}

/// Writes the observation planes into `out` (length `NUM_PLANES * 64`).
pub fn observation_planes(obs: &Observation, out: &mut [f32]) {
    assert_eq!(
        out.len(),
        NUM_PLANES * 64,
        "observation_planes: wrong buffer length"
    );
    out.fill(0.0);
    let c = obs.observer;
    let mut set = |plane: usize, b: Bitboard| {
        for sq in squares_of(b) {
            out[plane * 64 + orient(sq, c) as usize] = 1.0;
        }
    };
    for k in 0..6 {
        set(k, obs.own[k]);
        set(6 + k, obs.enemy_visible[k]);
    }
    set(12, obs.visible);
    if obs.own_castling[0] {
        set(13, !0);
    }
    if obs.own_castling[1] {
        set(14, !0);
    }
    set(15, !0);
}

/// Convenience wrapper returning a freshly allocated plane buffer.
pub fn observation_planes_vec(obs: &Observation) -> Vec<f32> {
    let mut v = vec![0.0; NUM_PLANES * 64];
    observation_planes(obs, &mut v);
    v
}

/// Action index of `m` played by `mover`, or `None` if the move's geometry
/// is not representable (never the case for generated moves).
pub fn try_move_to_action(m: Move, mover: Color) -> Option<usize> {
    let from = orient(m.from, mover);
    let to = orient(m.to, mover);
    let df = file_of(to) as i8 - file_of(from) as i8;
    let dr = rank_of(to) as i8 - rank_of(from) as i8;
    let plane = match m.promo {
        Some(k) if k != PieceKind::Queen => {
            let piece = UNDERPROMOTIONS.iter().position(|&p| p == k)?;
            if dr != 1 || df.abs() > 1 {
                return None;
            }
            64 + 3 * piece + (df + 1) as usize
        }
        _ => {
            if let Some(i) = KNIGHT_DELTAS.iter().position(|&d| d == (df, dr)) {
                56 + i
            } else {
                let dist = df.abs().max(dr.abs());
                if dist == 0 || (df != 0 && dr != 0 && df.abs() != dr.abs()) {
                    return None;
                }
                let dir = QUEEN_DIRS
                    .iter()
                    .position(|&d| d == (df.signum(), dr.signum()))?;
                dir * 7 + (dist as usize - 1)
            }
        }
    };
    Some(from as usize * PLANES_PER_SQUARE + plane)
}

/// Action index of `m` played by `mover`. Panics if the move's geometry is
/// not queen-like, knight-like or a one-step under-promotion.
pub fn move_to_action(m: Move, mover: Color) -> usize {
    try_move_to_action(m, mover).unwrap_or_else(|| panic!("move {m} has no action encoding"))
}

/// Decodes action `a` for the observer of `obs`. Returns `None` if `a` is
/// out of range or points off the board (or is an under-promotion not
/// starting on the mover's 7th rank). Queen-like moves of an own pawn to the
/// last rank become queen promotions. Legality is *not* checked: use
/// [`legal_action_mask`] / [`Observation::legal_moves`].
pub fn action_to_move(a: usize, obs: &Observation) -> Option<Move> {
    if a >= NUM_ACTIONS {
        return None;
    }
    let mover = obs.observer;
    let from = (a / PLANES_PER_SQUARE) as Square;
    let plane = a % PLANES_PER_SQUARE;
    let (ff, fr) = (file_of(from) as i8, rank_of(from) as i8);
    let (df, dr, under) = if plane < 56 {
        let (dx, dy) = QUEEN_DIRS[plane / 7];
        let dist = (plane % 7) as i8 + 1;
        (dx * dist, dy * dist, None)
    } else if plane < 64 {
        let (dx, dy) = KNIGHT_DELTAS[plane - 56];
        (dx, dy, None)
    } else {
        let p = plane - 64;
        if fr != 6 {
            return None;
        }
        ((p % 3) as i8 - 1, 1, Some(UNDERPROMOTIONS[p / 3]))
    };
    let (tf, tr) = (ff + df, fr + dr);
    if !(0..8).contains(&tf) || !(0..8).contains(&tr) {
        return None;
    }
    let to = make_square(tf as u8, tr as u8);
    let real_from = orient(from, mover);
    let real_to = orient(to, mover);
    let promo = match under {
        Some(k) => Some(k),
        None if tr == 7 && obs.own[PieceKind::Pawn.index()] & bb(real_from) != 0 => {
            Some(PieceKind::Queen)
        }
        None => None,
    };
    Some(Move {
        from: real_from,
        to: real_to,
        promo,
    })
}

/// Fills `out` (length `NUM_ACTIONS`) with `true` exactly at the actions of
/// [`Observation::legal_moves`].
pub fn legal_action_mask(obs: &Observation, out: &mut [bool]) {
    assert_eq!(
        out.len(),
        NUM_ACTIONS,
        "legal_action_mask: wrong buffer length"
    );
    out.fill(false);
    for &m in obs.legal_moves().iter() {
        out[move_to_action(m, obs.observer)] = true;
    }
}

/// The legal action indices, sorted.
pub fn legal_actions(obs: &Observation) -> Vec<usize> {
    let mut v: Vec<usize> = obs
        .legal_moves()
        .iter()
        .map(|&m| move_to_action(m, obs.observer))
        .collect();
    v.sort_unstable();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::squares::*;
    use crate::Position;

    #[test]
    fn known_actions() {
        // e2e4 for White: from e2 (12), N distance 2 -> plane 1.
        assert_eq!(move_to_action(Move::new(E2, E4), Color::White), 12 * 73 + 1);
        // e7e5 for Black is e2e4 from Black's view.
        assert_eq!(move_to_action(Move::new(E7, E5), Color::Black), 12 * 73 + 1);
        // g1f3: (-1,+2) -> knight index 7.
        assert_eq!(
            move_to_action(Move::new(G1, F3), Color::White),
            6 * 73 + 56 + 7
        );
        // a7a8n straight: 64 + 0*3 + 1.
        assert_eq!(
            move_to_action(Move::with_promo(A7, A8, PieceKind::Knight), Color::White),
            48 * 73 + 65
        );
        // b2a1r for Black: from b7' capture-left (file -1): 64 + 2*3 + 0.
        assert_eq!(
            move_to_action(Move::with_promo(B2, A1, PieceKind::Rook), Color::Black),
            49 * 73 + 70
        );
        // e1g1 castling: E distance 2 -> plane 2*7+1.
        assert_eq!(move_to_action(Move::new(E1, G1), Color::White), 4 * 73 + 15);
        assert_eq!(try_move_to_action(Move::new(A1, B4), Color::White), None);
    }

    #[test]
    fn planes_flip_for_black() {
        let p = Position::startpos();
        let obs = p.observation(Color::Black);
        let v = observation_planes_vec(&obs);
        // Black pawns appear on rank 2 from Black's view.
        for f in 0..8 {
            assert_eq!(v[make_square(f, 1) as usize], 1.0);
            assert_eq!(v[make_square(f, 6) as usize], 0.0);
        }
        // Black king e8 -> e1'.
        assert_eq!(v[5 * 64 + E1 as usize], 1.0);
        assert!(v[13 * 64..16 * 64].iter().all(|&x| x == 1.0));
    }
}
