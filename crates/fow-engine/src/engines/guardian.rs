//! E3 — greedy + king safety.
//!
//! On the known board after the move, with our king on `k`:
//!
//! * **fog lines**: currently fogged squares from which a hypothetical enemy
//!   bishop/rook/queen (open line to `k`), knight or pawn could capture the
//!   king — the opponent moves next, so a hidden piece there wins at once.
//!   Each kind counts only while the enemy may still own one (material
//!   upper bounds from [`crate::memory::ObsMemory`]).
//! * **blind**: the same count over the squares we will *not* see after the
//!   move (a hidden piece could step there unnoticed).
//! * **remembered threats**: remembered hidden enemy pieces whose last-seen
//!   square attacks `k` (× `decay^age`), plus squares where we recently lost
//!   a piece (unknown capturer, half weight) on a queen line / knight jump.
//! * **shield**: own pieces adjacent to the king (interposition).
//!
//! The king never voluntarily steps onto a square attacked by a visible
//! enemy piece (such moves are forbidden unless every move is).

use fow_core::attacks::{king_attacks, knight_attacks, pawn_attacks, sliders};
use fow_core::bitboard::bb;
use fow_core::{Bitboard, PieceKind};

use crate::engine_config;
use crate::engines::{GreedyConfig, Heuristic};
use crate::eval::{Ctx, MoveEval};
use crate::known::piece_attacks;

engine_config! {
    /// E3 = E1 + king-safety terms.
    pub struct GuardianConfig: "guardian" extends GreedyConfig {
        safety: f32 = 0.1, "penalty per fogged square from which a possible enemy piece could capture our king";
        blind: f32 = 0.05, "penalty per line/knight/pawn square to our king that stays fogged after the move";
        memory: f32 = 3.0, "penalty per remembered hidden enemy piece attacking our king (x decay^age)";
        decay: f32 = 0.85, "per-ply decay of remembered threats";
        shield: f32 = 0.05, "bonus per own piece adjacent to our king";
    }
}

/// King-exposure features of a move (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exposure {
    pub fog_lines: f32,
    pub blind: f32,
    pub remembered: f32,
    pub shield: u32,
    /// The move is a king move onto a square attacked by a visible enemy.
    pub steps_into_attack: bool,
}

/// Computes the [`Exposure`] of our king after `ev`'s move (`None` if we
/// have no king, which cannot happen in a running game).
pub fn king_exposure(ctx: &Ctx, ev: &MoveEval, decay: f32) -> Option<Exposure> {
    let k = ev.king_after?;
    let after = &ev.applied.board;
    let occ = after.occ();
    let t = sliders();
    let diag = t.bishop(k, occ);
    let ortho = t.rook(k, occ);
    let knight = knight_attacks(k);
    let pawn = pawn_attacks(ctx.us, k);
    let q = ctx.may_have(PieceKind::Queen);
    let w = |b: bool| if b { 1.0 } else { 0.0 };
    let (wd, wo) = (
        w(q || ctx.may_have(PieceKind::Bishop)),
        w(q || ctx.may_have(PieceKind::Rook)),
    );
    let (wn, wp) = (w(ctx.may_have(PieceKind::Knight)), w(ctx.may_have(PieceKind::Pawn)));
    let count = |fog: Bitboard| {
        wd * (diag & fog).count_ones() as f32
            + wo * (ortho & fog).count_ones() as f32
            + wn * (knight & fog).count_ones() as f32
            + wp * (pawn & fog).count_ones() as f32
    };
    let fog_lines = count(ctx.fog);
    let blind = count(!after.visibility());

    let mut remembered = 0.0f32;
    let them = !ctx.us;
    for &(s, kind, age) in &ctx.hidden {
        if piece_attacks(kind, them, s, occ | bb(s)) & bb(k) != 0 {
            remembered += decay.powi(age.min(200) as i32);
        }
    }
    for &(s, age) in &ctx.recent_losses {
        if (t.queen(s, occ) | knight_attacks(s)) & bb(k) != 0 {
            remembered += 0.5 * decay.powi(age as i32);
        }
    }
    let shield = (king_attacks(k) & after.own_occ()).count_ones();
    let steps_into_attack = ev.applied.moved == PieceKind::King
        && !ev.king_capture
        && after.attackers(false, k, occ) != 0;
    Some(Exposure {
        fog_lines,
        blind,
        remembered,
        shield,
        steps_into_attack,
    })
}

impl Heuristic for GuardianConfig {
    fn base(&self) -> &GreedyConfig {
        &self.base
    }

    fn extra(&self, ctx: &Ctx, ev: &MoveEval) -> Option<f32> {
        let Some(e) = king_exposure(ctx, ev, self.decay) else {
            return Some(0.0);
        };
        if e.steps_into_attack {
            return None;
        }
        Some(
            -(self.safety * e.fog_lines + self.blind * e.blind + self.memory * e.remembered)
                + self.shield * e.shield as f32,
        )
    }
}
