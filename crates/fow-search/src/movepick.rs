//! Capture generation for quiescence and move ordering.

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks, sliders};
use fow_core::bitboard::{squares_of, RANK_1, RANK_2, RANK_3, RANK_6, RANK_7, RANK_8};
use fow_core::castling::geometry;
use fow_core::{file_of, Bitboard, CastleSide, Color, Move, MoveList, PieceKind, Position, Square};

/// Ordering value of a captured piece / moving piece (MVV-LVA).
const ORDER_VALUE: [i32; 6] = [1, 3, 3, 5, 9, 20];

/// Score bands (higher is searched first).
pub const TT_MOVE: i32 = 1 << 30;
pub const GOOD_TACTICAL: i32 = 1 << 28;
pub const KILLER_1: i32 = (1 << 27) + 1;
pub const KILLER_2: i32 = 1 << 27;
/// History scores are kept strictly inside `(-HISTORY_MAX, HISTORY_MAX)`.
pub const HISTORY_MAX: i32 = 1 << 24;
pub const UNDERPROMOTION: i32 = -(1 << 28);

/// The piece captured by `m` (a pawn for en passant), if any.
#[inline]
pub fn captured_kind(pos: &Position, m: Move) -> Option<PieceKind> {
    match pos.piece_at(m.to) {
        Some(p) => Some(p.kind),
        None => {
            let mover = pos.piece_at(m.from)?;
            (mover.kind == PieceKind::Pawn
                && file_of(m.from) != file_of(m.to)
                && Some(m.to) == pos.ep_square())
            .then_some(PieceKind::Pawn)
        }
    }
}

/// MVV-LVA (+ promotion) ordering score of a capture or queen promotion.
#[inline]
pub fn tactical_score(pos: &Position, m: Move) -> i32 {
    let attacker = pos
        .piece_at(m.from)
        .map_or(0, |p| ORDER_VALUE[p.kind.index()]);
    let victim = captured_kind(pos, m).map_or(0, |k| ORDER_VALUE[k.index()]);
    let promo = match m.promo {
        Some(PieceKind::Queen) => 8,
        _ => 0,
    };
    (victim + promo) * 64 - attacker
}

/// Generates the quiescence moves of the side to move: every capture
/// (including en passant; capture-promotions to a queen only) and every
/// pawn push promoting to a queen. Under-promotions are left to the main
/// search.
pub fn gen_tactical(pos: &Position, list: &mut MoveList) {
    let t = sliders();
    let us = pos.side_to_move();
    let them = !us;
    let enemy = pos.occupancy(them);
    let occ = pos.occupied();

    let pawns = pos.pieces(us, PieceKind::Pawn);
    if pawns != 0 {
        let last_rank = match us {
            Color::White => RANK_8,
            Color::Black => RANK_1,
        };
        for from in squares_of(pawns) {
            for to in squares_of(pawn_attacks(us, from) & enemy) {
                if last_rank & (1u64 << to) != 0 {
                    list.push(Move::with_promo(from, to, PieceKind::Queen));
                } else {
                    list.push(Move::new(from, to));
                }
            }
        }
        let pushes = match us {
            Color::White => (pawns << 8) & !occ & last_rank,
            Color::Black => (pawns >> 8) & !occ & last_rank,
        };
        for to in squares_of(pushes) {
            let from = match us {
                Color::White => to - 8,
                Color::Black => to + 8,
            };
            list.push(Move::with_promo(from, to, PieceKind::Queen));
        }
        if let Some(ep) = pos.ep_capture_square() {
            for from in squares_of(pawn_attacks(them, ep) & pawns) {
                list.push(Move::new(from, ep));
            }
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Knight)) {
        for to in squares_of(knight_attacks(from) & enemy) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Bishop)) {
        for to in squares_of(t.bishop(from, occ) & enemy) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Rook)) {
        for to in squares_of(t.rook(from, occ) & enemy) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Queen)) {
        for to in squares_of(t.queen(from, occ) & enemy) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::King)) {
        for to in squares_of(king_attacks(from) & enemy) {
            list.push(Move::new(from, to));
        }
    }
}

/// Generates every move not produced by [`gen_tactical`]: quiet moves
/// (castling included) and under-promotions (pushes and captures).
/// `gen_tactical` + `gen_quiet` = [`Position::legal_moves`] as a set.
pub fn gen_quiet(pos: &Position, list: &mut MoveList) {
    let t = sliders();
    let us = pos.side_to_move();
    let enemy = pos.occupancy(!us);
    let occ = pos.occupied();
    let empty = !occ;

    let pawns = pos.pieces(us, PieceKind::Pawn);
    if pawns != 0 {
        const UNDER: [PieceKind; 3] = [PieceKind::Rook, PieceKind::Bishop, PieceKind::Knight];
        let (single, double, last_rank, back) = match us {
            Color::White => {
                let s = (pawns << 8) & empty;
                (s, ((s & RANK_3) << 8) & empty, RANK_8, 8i8)
            }
            Color::Black => {
                let s = (pawns >> 8) & empty;
                (s, ((s & RANK_6) >> 8) & empty, RANK_1, -8i8)
            }
        };
        for to in squares_of(single & !last_rank) {
            list.push(Move::new((to as i8 - back) as Square, to));
        }
        for to in squares_of(double) {
            list.push(Move::new((to as i8 - 2 * back) as Square, to));
        }
        for to in squares_of(single & last_rank) {
            let from = (to as i8 - back) as Square;
            for k in UNDER {
                list.push(Move::with_promo(from, to, k));
            }
        }
        let promoting = pawns & if us == Color::White { RANK_7 } else { RANK_2 };
        for from in squares_of(promoting) {
            for to in squares_of(pawn_attacks(us, from) & enemy) {
                for k in UNDER {
                    list.push(Move::with_promo(from, to, k));
                }
            }
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Knight)) {
        for to in squares_of(knight_attacks(from) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Bishop)) {
        for to in squares_of(t.bishop(from, occ) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Rook)) {
        for to in squares_of(t.rook(from, occ) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::Queen)) {
        for to in squares_of(t.queen(from, occ) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for from in squares_of(pos.pieces(us, PieceKind::King)) {
        for to in squares_of(king_attacks(from) & empty) {
            list.push(Move::new(from, to));
        }
    }
    for side in CastleSide::ALL {
        if pos.can_castle(us, side) {
            let g = geometry(us, side);
            list.push(Move::new(g.king_from, g.king_to));
        }
    }
}

/// All legal (FoW: pseudo-legal) moves, written into `list` in place:
/// tactical moves first, then the rest.
#[inline]
pub fn gen_all(pos: &Position, list: &mut MoveList) {
    gen_tactical(pos, list);
    gen_quiet(pos, list);
}

/// Static-exchange values (the king is "priceless": recapturing with it on a
/// square the opponent still attacks loses the game).
pub const SEE_VALUE: [i32; 6] = [100, 300, 300, 500, 900, 20000];

/// Every piece of either colour attacking `sq` given occupancy `occ`.
#[inline]
fn attackers_to(pos: &Position, sq: Square, occ: Bitboard) -> Bitboard {
    let t = sliders();
    let bishops = pos.pieces_of_kind(PieceKind::Bishop) | pos.pieces_of_kind(PieceKind::Queen);
    let rooks = pos.pieces_of_kind(PieceKind::Rook) | pos.pieces_of_kind(PieceKind::Queen);
    (pawn_attacks(Color::Black, sq) & pos.pieces(Color::White, PieceKind::Pawn))
        | (pawn_attacks(Color::White, sq) & pos.pieces(Color::Black, PieceKind::Pawn))
        | (knight_attacks(sq) & pos.pieces_of_kind(PieceKind::Knight))
        | (king_attacks(sq) & pos.pieces_of_kind(PieceKind::King))
        | (t.bishop(sq, occ) & bishops)
        | (t.rook(sq, occ) & rooks)
}

/// Static exchange evaluation of the capture `m` (material balance for the
/// mover of the best capture sequence on `m.to`, both sides always
/// recapturing with their least valuable piece and free to stop). Ignores
/// promotions and en passant (callers never prune those). A pure function
/// of the position.
pub fn see(pos: &Position, m: Move) -> i32 {
    let to = m.to;
    let Some(mover) = pos.piece_at(m.from) else {
        return 0;
    };
    let victim = pos.piece_at(to).map_or(0, |p| SEE_VALUE[p.kind.index()]);
    let mut gain = [0i32; 40];
    let mut d = 0;
    gain[0] = victim;
    let mut occ = pos.occupied();
    let mut attackers = attackers_to(pos, to, occ);
    let mut from_set: Bitboard = 1u64 << m.from;
    let mut on_square = mover.kind;
    let mut side = mover.color;
    let t = sliders();
    let diag = pos.pieces_of_kind(PieceKind::Bishop) | pos.pieces_of_kind(PieceKind::Queen);
    let ortho = pos.pieces_of_kind(PieceKind::Rook) | pos.pieces_of_kind(PieceKind::Queen);
    loop {
        d += 1;
        if d >= gain.len() {
            break;
        }
        gain[d] = SEE_VALUE[on_square.index()] - gain[d - 1];
        attackers &= !from_set;
        occ &= !from_set;
        // X-rays through the piece that just captured.
        attackers |= (t.bishop(to, occ) & diag) | (t.rook(to, occ) & ortho);
        attackers &= occ;
        side = !side;
        let mine = attackers & pos.occupancy(side);
        if mine == 0 {
            break;
        }
        let mut next = None;
        for k in PieceKind::ALL {
            let b = mine & pos.pieces_of_kind(k);
            if b != 0 {
                next = Some((k, b & b.wrapping_neg()));
                break;
            }
        }
        let (k, b) = next.expect("non-empty attacker set");
        on_square = k;
        from_set = b;
    }
    while d > 1 {
        d -= 1;
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
    }
    gain[0]
}

/// Squares strictly between two squares on a common line (rank, file or
/// diagonal) given occupancy `occ`, assuming nothing in between blocks.
#[inline]
fn between(a: Square, b: Square, occ: Bitboard) -> Bitboard {
    let t = sliders();
    let same_line = file_of(a) == file_of(b) || a >> 3 == b >> 3;
    if same_line {
        t.rook(a, occ) & t.rook(b, occ)
    } else {
        t.bishop(a, occ) & t.bishop(b, occ)
    }
}

/// For a side to move whose king (on `king`) is attacked: keeps only the
/// moves that could possibly stop the king from being captured next ply —
/// king moves (castling included), and with a single attacker, captures of
/// it (en passant included) and interpositions. Every removed move leaves
/// the king capturable, so its value is exactly `-(MATE - (ply + 1))`, the
/// lowest value any move can have; dropping them never changes a minimax
/// value as long as the caller starts from that value when moves were
/// removed. Returns whether any move was removed.
pub fn retain_evasion_candidates(pos: &Position, king: Square, moves: &mut MoveList) -> bool {
    let them = !pos.side_to_move();
    let attackers = pos.attackers_of(them, king);
    let targets = if attackers.count_ones() == 1 {
        let a = attackers.trailing_zeros() as Square;
        let slider = matches!(
            pos.piece_at(a).map(|p| p.kind),
            Some(PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen)
        );
        let mut t = attackers;
        if slider {
            t |= between(a, king, pos.occupied());
        }
        if let Some(ep) = pos.ep_capture_square() {
            t |= 1u64 << ep;
        }
        t
    } else {
        0
    };
    let before = moves.len();
    moves.retain(|m| m.from == king || targets & (1u64 << m.to) != 0);
    moves.len() != before
}

/// Selection step of best-first move ordering: swaps the highest-scored
/// move among `moves[*next..]` (ties: lowest index, so iteration order is
/// deterministic) into position `*next`, advances `*next` and returns it.
/// `scores[i]` is the ordering score of `moves[i]`; both are permuted
/// together. Works in place, so no move list is ever copied.
#[inline]
pub fn pick_next(moves: &mut MoveList, scores: &mut [i32], next: &mut usize) -> Option<Move> {
    let n = moves.len();
    let i = *next;
    if i >= n {
        return None;
    }
    let live = &scores[i..n];
    let mut best = 0;
    let mut best_score = live[0];
    for (j, &s) in live.iter().enumerate().skip(1) {
        if s > best_score {
            best = j;
            best_score = s;
        }
    }
    let best = i + best;
    scores.swap(i, best);
    moves.swap(i, best);
    *next = i + 1;
    Some(moves[i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::rng::Rng;

    /// `gen_tactical` must produce exactly the captures + queen promotions
    /// among the legal moves, and `gen_all` exactly the legal moves.
    #[test]
    fn generation_matches_legal_moves() {
        let mut rng = Rng::new(7);
        for fen in [
            fow_core::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ] {
            for _ in 0..100 {
                let mut p = Position::from_fen(fen).unwrap();
                for _ in 0..rng.below(80) {
                    let moves = p.legal_moves();
                    if moves.is_empty()
                        || p.king_square(Color::White).is_none()
                        || p.king_square(Color::Black).is_none()
                    {
                        break;
                    }
                    p.make_move(moves[rng.below(moves.len())]);
                }
                let mut want: Vec<Move> = p
                    .legal_moves()
                    .iter()
                    .copied()
                    .filter(|&m| {
                        (p.is_capture(m) && matches!(m.promo, None | Some(PieceKind::Queen)))
                            || m.promo == Some(PieceKind::Queen)
                    })
                    .collect();
                let mut got = MoveList::new();
                gen_tactical(&p, &mut got);
                let mut got = got.to_vec();
                want.sort();
                got.sort();
                assert_eq!(got, want, "{}", p.to_fen());

                let mut all = MoveList::new();
                gen_all(&p, &mut all);
                let mut all = all.to_vec();
                let mut legal = p.legal_moves().to_vec();
                all.sort();
                legal.sort();
                assert_eq!(all, legal, "{}", p.to_fen());
            }
        }
    }
}
