//! Move features shared by the heuristic engines (E1–E3) and the cheating
//! `oracle-greedy` reference.
//!
//! Everything is computed on a [`KnownBoard`] (own pieces + visible enemy
//! pieces, fog assumed empty) plus what [`ObsMemory`] remembers. Values are
//! in pawns.

use fow_core::bitboard::{bb, squares_of};
use fow_core::{file_of, rank_of, Bitboard, Color, Move, PieceKind, Position, Square};

use crate::engines::GreedyConfig;
use crate::known::{Applied, KnownBoard};
use crate::memory::ObsMemory;
use crate::policy::{best_move, entropy, softmax};
use crate::AgentInfo;

/// Material values (pawns). The king's is handled by dedicated terms.
pub const PIECE_VALUE: [f32; 6] = [1.0, 3.0, 3.2, 5.0, 9.0, 0.0];

/// Value of a king used as a capturing piece in exchange estimates (it must
/// never be traded: it would be captured back and the game lost).
const KING_AS_ATTACKER: f32 = 100.0;

/// Hunt bonus decay per ply of age of the remembered enemy king square.
const HUNT_DECAY: f32 = 0.9;

/// How long (plies) a square where we lost a piece is treated as a likely
/// enemy piece location.
pub const LOSS_MEMORY_PLIES: u32 = 8;

#[inline]
fn attacker_value(k: PieceKind) -> f32 {
    if k == PieceKind::King {
        KING_AS_ATTACKER
    } else {
        PIECE_VALUE[k.index()]
    }
}

/// Per-decision context.
#[derive(Clone, Debug)]
pub struct Ctx {
    pub us: Color,
    pub board: KnownBoard,
    /// Squares we cannot see now.
    pub fog: Bitboard,
    /// En-passant square of the observation.
    pub ep: Option<Square>,
    pub ply: u32,
    /// Upper bounds on enemy pieces by kind.
    pub enemy_max: [u32; 6],
    /// Remembered enemy pieces on fogged squares: `(square, kind, age)`.
    pub hidden: Vec<(Square, PieceKind, u32)>,
    /// Union of the squares in `hidden`.
    pub hidden_occ: Bitboard,
    /// Remembered (not visible) enemy king square and its age.
    pub enemy_king_hint: Option<(Square, u32)>,
    /// Fogged squares where we recently lost a piece: `(square, age)`.
    pub recent_losses: Vec<(Square, u32)>,
}

impl Ctx {
    /// Context of the memory's current observation.
    pub fn from_memory(mem: &ObsMemory) -> Option<Ctx> {
        let obs = mem.current()?;
        let fog = !obs.visible;
        let hidden: Vec<(Square, PieceKind, u32)> = mem
            .remembered_hidden()
            .map(|(sq, s)| (sq, s.kind, mem.age(s)))
            .collect();
        let hidden_occ = hidden.iter().fold(0, |a, h| a | bb(h.0));
        let board = KnownBoard::from_observation(obs);
        let enemy_king_hint = if board.enemy_king().is_some() {
            None
        } else {
            mem.enemy_king_hint()
        };
        let recent_losses = mem
            .lost()
            .iter()
            .filter(|l| fog & bb(l.square) != 0 && obs.ply - l.ply <= LOSS_MEMORY_PLIES)
            .map(|l| (l.square, obs.ply - l.ply))
            .collect();
        Some(Ctx {
            us: obs.observer,
            board,
            fog,
            ep: obs.ep_square,
            ply: obs.ply,
            enemy_max: mem.enemy_max(),
            hidden,
            hidden_occ,
            enemy_king_hint,
            recent_losses,
        })
    }

    /// Full-information context for the side to move of `pos` (no fog).
    /// **Cheating reference players only.**
    pub fn full_information(pos: &Position) -> Ctx {
        let us = pos.side_to_move();
        let board = KnownBoard::from_position(pos, us);
        Ctx {
            us,
            board,
            fog: 0,
            ep: pos.ep_capture_square(),
            ply: 0,
            enemy_max: PieceKind::ALL.map(|k| pos.pieces(!us, k).count_ones()),
            hidden: Vec::new(),
            hidden_occ: 0,
            enemy_king_hint: None,
            recent_losses: Vec::new(),
        }
    }

    /// Whether the enemy may still have a piece of `kind`.
    #[inline]
    pub fn may_have(&self, kind: PieceKind) -> bool {
        self.enemy_max[kind.index()] > 0
    }
}

/// Greedy features of one move.
#[derive(Clone, Debug)]
pub struct MoveEval {
    pub m: Move,
    pub applied: Applied,
    /// Our king's square after the move.
    pub king_after: Option<Square>,
    /// The move captures the (visible) enemy king.
    pub king_capture: bool,
    /// Value of the captured piece.
    pub gain: f32,
    /// Value gained by promotion (`value(promo) - value(pawn)`).
    pub promo_gain: f32,
    pub castle: bool,
    /// Piece-square delta.
    pub pst: f32,
    /// Worst expected loss of one of our (non-king) pieces to a visible
    /// attacker after the move (SEE-lite).
    pub hang: f32,
    /// Our king is attacked by a visible enemy piece after the move.
    pub king_attacked: bool,
    /// Best expected gain of a capture we threaten after the move.
    pub threat: f32,
    /// We attack the visible enemy king after the move.
    pub check: bool,
    /// We attack the remembered enemy king square (decayed by age).
    pub hunt: f32,
}

/// Piece-square value (development / centre) for `us`.
pub fn pst(us: Color, kind: PieceKind, sq: Square) -> f32 {
    let f = file_of(sq) as f32;
    let r = rank_of(sq) as f32;
    let rr = match us {
        Color::White => rank_of(sq),
        Color::Black => 7 - rank_of(sq),
    } as usize;
    let centre = (3.5 - (f - 3.5).abs()) + (3.5 - (r - 3.5).abs()) - 4.0; // -3..3
    let back = if rr == 0 { 0.15 } else { 0.0 };
    match kind {
        PieceKind::Pawn => {
            const ADV: [f32; 8] = [0.0, 0.0, 0.05, 0.12, 0.2, 0.35, 0.6, 0.0];
            let fw = match file_of(sq) {
                3 | 4 => 1.5,
                2 | 5 => 1.0,
                _ => 0.6,
            };
            ADV[rr] * fw
        }
        PieceKind::Knight => 0.08 * centre - back,
        PieceKind::Bishop => 0.04 * centre - back,
        PieceKind::Rook => {
            if rr == 6 {
                0.15
            } else {
                0.0
            }
        }
        PieceKind::Queen => 0.02 * centre,
        PieceKind::King => {
            if rr == 0 {
                if matches!(file_of(sq), 1 | 2 | 6) {
                    0.15
                } else {
                    0.0
                }
            } else {
                -0.25 * rr as f32
            }
        }
    }
}

/// Worst expected loss of one of our non-king pieces on `b` with the enemy
/// to move: undefended → its value; defended → value minus the cheapest
/// attacker's value (if positive).
pub fn hanging_loss(b: &KnownBoard) -> f32 {
    let occ = b.occ();
    let mut worst = 0.0f32;
    for k in &PieceKind::ALL[..5] {
        for sq in squares_of(b.own[k.index()]) {
            let att = b.attackers(false, sq, occ);
            if att == 0 {
                continue;
            }
            let v = PIECE_VALUE[k.index()];
            let loss = if b.attackers(true, sq, occ) != 0 {
                let a = b.least_kind(false, att).expect("attacker exists");
                (v - attacker_value(a)).max(0.0)
            } else {
                v
            };
            worst = worst.max(loss);
        }
    }
    worst
}

/// Best expected gain among captures we threaten on `b` (as if we moved
/// again), and whether we attack the visible enemy king.
pub fn threats(b: &KnownBoard) -> (f32, bool) {
    let occ = b.occ();
    let mut best = 0.0f32;
    for k in &PieceKind::ALL[..5] {
        for sq in squares_of(b.enemy[k.index()]) {
            let ours = b.attackers(true, sq, occ);
            if ours == 0 {
                continue;
            }
            let v = PIECE_VALUE[k.index()];
            let g = if b.attackers(false, sq, occ) != 0 {
                let a = b.least_kind(true, ours).expect("attacker exists");
                (v - attacker_value(a)).max(0.0)
            } else {
                v
            };
            best = best.max(g);
        }
    }
    let check = b
        .enemy_king()
        .is_some_and(|k| b.attackers(true, k, occ) != 0);
    (best, check)
}

/// Evaluates the greedy features of our legal move `m`.
pub fn evaluate(ctx: &Ctx, m: Move) -> MoveEval {
    let applied = ctx.board.apply(m, ctx.ep);
    let after = &applied.board;
    let captured = applied.captured.map(|c| c.0);
    let king_capture = captured == Some(PieceKind::King);
    let gain = captured.map_or(0.0, |k| PIECE_VALUE[k.index()]);
    let promo_gain = m
        .promo
        .map_or(0.0, |k| PIECE_VALUE[k.index()] - PIECE_VALUE[0]);
    let mut pst_delta =
        pst(ctx.us, applied.placed, m.to) - pst(ctx.us, applied.moved, m.from);
    if let Some(side) = applied.castle {
        let g = fow_core::castling::geometry(ctx.us, side);
        pst_delta += pst(ctx.us, PieceKind::Rook, g.rook_to) - pst(ctx.us, PieceKind::Rook, g.rook_from);
    }
    let king_after = after.king();
    let occ = after.occ();
    let king_attacked = king_after.is_some_and(|k| after.attackers(false, k, occ) != 0);
    let hang = hanging_loss(after);
    let (threat, check) = threats(after);
    let hunt = match ctx.enemy_king_hint {
        Some((s, age)) => {
            let occ_h = occ | (ctx.hidden_occ & !bb(s));
            if after.attackers(true, s, occ_h) != 0 {
                HUNT_DECAY.powi(age.min(200) as i32)
            } else {
                0.0
            }
        }
        None => 0.0,
    };
    MoveEval {
        m,
        applied,
        king_after,
        king_capture,
        gain,
        promo_gain,
        castle: applied.castle.is_some(),
        pst: pst_delta,
        hang,
        king_attacked,
        threat,
        check,
        hunt,
    }
}

/// The E1 score of a move.
pub fn greedy_score(cfg: &GreedyConfig, ev: &MoveEval) -> f32 {
    let mut s = ev.gain + cfg.promo * ev.promo_gain + cfg.dev * ev.pst - cfg.risk * ev.hang
        + cfg.threat * ev.threat
        + cfg.hunt * ev.hunt;
    if ev.castle {
        s += cfg.castle;
    }
    if ev.king_attacked {
        s -= cfg.king;
    }
    if ev.check {
        s += cfg.check;
    }
    s
}

/// Result of [`decide`].
#[derive(Clone, Debug)]
pub struct Decision {
    pub policy: Vec<(Move, f32)>,
    pub info: AgentInfo,
}

/// Builds a heuristic policy over `moves` (canonical order):
///
/// 1. if a king capture is available, uniform over the king captures;
/// 2. otherwise softmax(`greedy_score + extra`, `base.temp`), where `extra`
///    returning `None` forbids a move (ignored if it would forbid all);
/// 3. `base.mix` mixes in a uniform distribution over the allowed moves.
pub fn decide(
    ctx: &Ctx,
    moves: &[Move],
    base: &GreedyConfig,
    extra: &dyn Fn(&Ctx, &MoveEval) -> Option<f32>,
) -> Decision {
    if moves.is_empty() {
        return Decision {
            policy: Vec::new(),
            info: AgentInfo::default(),
        };
    }
    let evals: Vec<MoveEval> = moves.iter().map(|&m| evaluate(ctx, m)).collect();
    let kc = evals.iter().filter(|e| e.king_capture).count();
    if kc > 0 {
        let p = 1.0 / kc as f32;
        let policy = evals
            .iter()
            .map(|e| (e.m, if e.king_capture { p } else { 0.0 }))
            .collect();
        return Decision {
            policy,
            info: AgentInfo {
                value: Some(1.0),
                belief_size: None,
                notes: "king capture".to_string(),
            },
        };
    }
    let mut scores: Vec<f32> = evals
        .iter()
        .map(|e| match extra(ctx, e) {
            Some(x) => greedy_score(base, e) + x,
            None => f32::NEG_INFINITY,
        })
        .collect();
    if scores.iter().all(|s| !s.is_finite()) {
        scores = evals.iter().map(|e| greedy_score(base, e)).collect();
    }
    let mut probs = softmax(&scores, base.temp);
    let mix = base.mix.clamp(0.0, 1.0);
    if mix > 0.0 {
        let allowed = scores.iter().filter(|s| s.is_finite()).count().max(1);
        let u = mix / allowed as f32;
        for (p, s) in probs.iter_mut().zip(&scores) {
            if s.is_finite() {
                *p = (1.0 - mix) * *p + u;
            }
        }
    }
    let policy: Vec<(Move, f32)> = moves.iter().copied().zip(probs).collect();
    let (bm, bp) = best_move(&policy).expect("non-empty");
    let bi = moves.iter().position(|&m| m == bm).unwrap_or(0);
    let notes = format!(
        "best={} score={:.2} p={:.2} H={:.2}",
        bm,
        scores[bi],
        bp,
        entropy(&policy)
    );
    Decision {
        policy,
        info: AgentInfo {
            value: None,
            belief_size: None,
            notes,
        },
    }
}

/// Chebyshev distance.
#[inline]
pub fn chebyshev(a: Square, b: Square) -> u8 {
    file_of(a).abs_diff(file_of(b)).max(rank_of(a).abs_diff(rank_of(b)))
}

/// Squares within Chebyshev distance `r` of `sq`.
pub fn zone(sq: Square, r: u8) -> Bitboard {
    (0..64u8)
        .filter(|&s| chebyshev(s, sq) <= r)
        .fold(0, |a, s| a | bb(s))
}

/// The enemy half of the board for `us` (ranks 5–8 for White).
#[inline]
pub fn enemy_half(us: Color) -> Bitboard {
    match us {
        Color::White => 0xFFFF_FFFF_0000_0000,
        Color::Black => 0x0000_0000_FFFF_FFFF,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::types::squares::*;
    use fow_core::Game;

    fn ctx_after(moves: &[&str], who: Color) -> Ctx {
        let mut g = Game::new();
        let mut mem = ObsMemory::new(who);
        mem.update(&g.observation(who));
        for m in moves {
            g.push(Move::from_uci(m).unwrap()).unwrap();
            mem.update(&g.observation(who));
        }
        Ctx::from_memory(&mem).unwrap()
    }

    #[test]
    fn hanging_and_threat_features() {
        // 1.e4 d5: exd5 wins a pawn, the e4 pawn hangs if left.
        let ctx = ctx_after(&["e2e4", "d7d5"], Color::White);
        let take = evaluate(&ctx, Move::new(E4, D5));
        assert_eq!(take.gain, 1.0);
        let other = evaluate(&ctx, Move::new(G1, F3));
        // e4 is attacked by d5 and defended by nobody -> hangs a pawn.
        assert_eq!(other.hang, 1.0);
        // Bb5 is attacked by nothing visible.
        let bb5 = evaluate(&ctx, Move::new(F1, B5));
        assert!(!bb5.king_attacked);
        // Bb5 attacks the remembered king square e8 only through fog with
        // the remembered d7 pawn gone (d5 sighting dropped d7) and the
        // remembered c6 square empty: the hunt term fires.
        assert!(bb5.hunt > 0.0);
        let cfg = GreedyConfig::default();
        assert!(greedy_score(&cfg, &take) > greedy_score(&cfg, &other));
    }

    #[test]
    fn king_capture_is_taken() {
        // 1.c4 d5 2.Qa4 d4?? 3.Qxe8: after 2...d4 the queen sees e8.
        let ctx = ctx_after(&["c2c4", "d7d5", "d1a4", "d5d4"], Color::White);
        let moves: Vec<Move> = {
            let mut g = Game::new();
            for m in ["c2c4", "d7d5", "d1a4", "d5d4"] {
                g.push(Move::from_uci(m).unwrap()).unwrap();
            }
            let mut v = g.observation(Color::White).legal_moves().to_vec();
            v.sort();
            v
        };
        let d = decide(&ctx, &moves, &GreedyConfig::default(), &|_, _| Some(0.0));
        let kc = Move::new(A4, E8);
        for (m, p) in &d.policy {
            assert_eq!(*p, if *m == kc { 1.0 } else { 0.0 });
        }
    }

    #[test]
    fn king_attack_is_avoided() {
        // Black queen on h4 (seen by the f3 knight) attacks the white king on
        // e1 along h4-e1 (no f2 pawn): every safe reply beats every unsafe
        // one.
        let g = Game::from_fen("rnb1kbnr/pppp1ppp/8/4p3/7q/5N2/PPPPP1PP/RNBQKB1R w KQkq - 0 1")
            .unwrap();
        let mut mem = ObsMemory::new(Color::White);
        mem.update(&g.observation(Color::White));
        let ctx = Ctx::from_memory(&mem).unwrap();
        assert!(ctx.board.enemy_attacks(E1));
        let mut moves = g.observation(Color::White).legal_moves().to_vec();
        moves.sort();
        let d = decide(&ctx, &moves, &GreedyConfig::default(), &|_, _| Some(0.0));
        let safe_mass: f32 = d
            .policy
            .iter()
            .filter(|(m, _)| !evaluate(&ctx, *m).king_attacked)
            .map(|x| x.1)
            .sum();
        assert!(safe_mass > 0.999, "{safe_mass}");
        // g3 blocks, Nxh4 removes the attacker, Kf2 stays on the line.
        assert!(!evaluate(&ctx, Move::new(G2, G3)).king_attacked);
        assert!(!evaluate(&ctx, Move::new(F3, H4)).king_attacked);
        assert!(evaluate(&ctx, Move::new(E1, F2)).king_attacked);
    }

    #[test]
    fn zones() {
        assert_eq!(zone(A1, 1).count_ones(), 4);
        assert_eq!(zone(E4, 2).count_ones(), 25);
        assert_eq!(enemy_half(Color::White) & bb(E5), bb(E5));
        assert_eq!(chebyshev(A1, H8), 7);
    }
}
