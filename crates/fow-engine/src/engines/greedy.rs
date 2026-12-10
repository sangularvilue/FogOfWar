//! E1 — greedy one-ply heuristic.
//!
//! King capture if available (probability 1). Otherwise softmax over
//!
//! ```text
//! gain(captured) + promo·promotion_gain + castle·[castling] + dev·ΔPST
//!   − risk·worst_hanging_loss − king·[our king attacked by a visible piece]
//!   + threat·best_threatened_capture + check·[we attack the visible king]
//!   + hunt·[we attack the remembered enemy king square]·0.9^age
//! ```
//!
//! all on the known board (fog assumed empty). The `king` term makes the
//! agent capture / block / step away from a visible attacker of its king.

use crate::engine_config;
use crate::engines::Heuristic;
use crate::eval::{Ctx, MoveEval};

engine_config! {
    /// E1 weights (pawn units). Also the base of E2/E3.
    pub struct GreedyConfig: "greedy" {
        temp: f32 = 0.1, "softmax temperature in pawns (0 = uniform over the best moves)";
        mix: f32 = 0.0, "uniform mixing weight over allowed moves";
        risk: f32 = 1.0, "weight of the worst expected loss of a piece to a visible attacker";
        king: f32 = 20.0, "penalty if our king is attacked by a visible enemy piece after the move";
        promo: f32 = 1.0, "weight of the promotion gain";
        castle: f32 = 0.6, "castling bonus";
        dev: f32 = 1.0, "weight of the development/centre piece-square delta";
        threat: f32 = 0.15, "weight of the best capture we threaten after the move";
        check: f32 = 3.0, "bonus for attacking the visible enemy king";
        hunt: f32 = 0.3, "bonus for attacking the remembered enemy king square (x0.9^age)";
    }
}

impl Heuristic for GreedyConfig {
    fn base(&self) -> &GreedyConfig {
        self
    }

    fn extra(&self, _ctx: &Ctx, _ev: &MoveEval) -> Option<f32> {
        Some(0.0)
    }
}
