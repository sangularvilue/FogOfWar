//! E2 — greedy + information: rewards moves that light up fogged squares.

use fow_core::Bitboard;

use crate::engine_config;
use crate::engines::{GreedyConfig, Heuristic};
use crate::eval::{enemy_half, zone, Ctx, MoveEval};

engine_config! {
    /// E2 = E1 + `info` × weighted count of newly visible squares.
    pub struct ScoutConfig: "scout" extends GreedyConfig {
        info: f32 = 0.01, "weight per currently fogged square that becomes visible after the move";
        zone: f32 = 6.0, "extra weight for such squares within distance 2 of our king";
        half: f32 = 0.1, "extra weight for such squares in the enemy half";
    }
}

/// Currently fogged squares that our move would reveal (visibility of the
/// known board after the move, fog assumed empty).
pub fn newly_visible(ctx: &Ctx, ev: &MoveEval) -> Bitboard {
    ev.applied.board.visibility() & ctx.fog
}

/// Weighted count `Σ (1 + zone·[near king] + half·[enemy half])` over the
/// newly visible squares.
pub fn info_gain(ctx: &Ctx, ev: &MoveEval, zone_w: f32, half_w: f32) -> f32 {
    let new = newly_visible(ctx, ev);
    let near = ev.king_after.map_or(0, |k| zone(k, 2));
    new.count_ones() as f32
        + zone_w * (new & near).count_ones() as f32
        + half_w * (new & enemy_half(ctx.us)).count_ones() as f32
}

impl Heuristic for ScoutConfig {
    fn base(&self) -> &GreedyConfig {
        &self.base
    }

    fn extra(&self, ctx: &Ctx, ev: &MoveEval) -> Option<f32> {
        Some(self.info * info_gain(ctx, ev, self.zone, self.half))
    }
}
