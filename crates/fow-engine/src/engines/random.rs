//! E0 — uniform random over the legal moves.

use fow_core::rng::Rng;
use fow_core::{Color, Move, Observation};

use crate::engine_config;
use crate::policy::{sorted_moves, uniform_policy};
use crate::registry::FromConfig;
use crate::{Agent, Limits};

engine_config! {
    /// E0 has no parameters.
    pub struct RandomConfig: "random" {}
}

/// E0: uniform over the legal moves of the current observation.
#[derive(Clone, Debug)]
pub struct RandomAgent {
    rng: Rng,
    last: Option<Observation>,
}

impl FromConfig for RandomAgent {
    type Config = RandomConfig;
    fn from_config(_: RandomConfig) -> Self {
        RandomAgent {
            rng: Rng::new(0),
            last: None,
        }
    }
}

impl Agent for RandomAgent {
    fn name(&self) -> String {
        "random".to_string()
    }

    fn new_game(&mut self, _color: Color, seed: u64) {
        self.rng = Rng::new(seed);
        self.last = None;
    }

    fn observe(&mut self, obs: &Observation) {
        self.last = Some(obs.clone());
    }

    fn policy(&mut self, _limits: &Limits) -> Vec<(Move, f32)> {
        match &self.last {
            Some(o) if o.is_my_turn() && o.outcome.is_none() => uniform_policy(&sorted_moves(o)),
            _ => Vec::new(),
        }
    }

    fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }
}
