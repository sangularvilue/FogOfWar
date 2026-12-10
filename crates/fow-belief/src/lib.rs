//! # fow-belief — belief tracking for Fog of War chess
//!
//! Maintains, from **one player's observation stream only**, the set P of
//! full positions consistent with everything that player has observed,
//! weighted by the posterior probability under an opponent move model
//! (DESIGN.md §6, §8).
//!
//! ## Update semantics
//!
//! Feed every [`Observation`] exactly as [`fow_core::Game::observation`]
//! produces it (one at the start, then one after every ply):
//!
//! * **start / same ply** — states not reproducing the observation are
//!   dropped (feeding the start observation, or any observation twice, is
//!   harmless);
//! * **own move** (`last_own_move = Some(m)`) — `m` is applied to every
//!   state (it is legal in all of them: legal moves are a function of the
//!   observation), then states whose `observation(me)` does not
//!   [`same_info`](Observation::same_info) the received one are dropped (our
//!   move can reveal squares);
//! * **opponent move** — every state is expanded by every opponent legal
//!   move; children reproducing the observation are kept with weight
//!   `parent weight × π(move | parent)`. Opponent king captures are pruned
//!   automatically (we would see our king missing). Transpositions (same
//!   placement, side to move, castling rights and **raw** e.p. square; clocks
//!   ignored, the first-generated representative's clocks are kept) are
//!   merged by **summing** weights. Nothing is pruned by weight.
//!
//! Weights are renormalised after every update. If P exceeds
//! [`BeliefConfig::max_states`] it is resampled (unbiased,
//! weight-proportional, without duplicates, seeded) to
//! [`BeliefConfig::resample_target`] and marked [`BeliefStatus::Sampled`].
//!
//! ## Recovery
//!
//! If P becomes empty (only possible once it was sampled — or if the stream
//! is inconsistent): (1) a sampled belief is rebuilt by replaying the
//! stored observation history with a different seed (bounded attempts); (2)
//! otherwise, or if that fails, states are constraint-sampled from the
//! current observation (our pieces and visible squares fixed, remaining
//! enemy material placed in the fog, last-seen squares preferred, every
//! candidate verified with `same_info`) and the belief is marked
//! [`BeliefStatus::Approximate`]. P is non-empty after every update unless
//! the game is over.
//!
//! ## Determinism
//!
//! Identical observation streams + config + seed ⇒ bit-identical states and
//! weights, regardless of thread count: rayon is only used with fixed
//! chunking and order-preserving collection, followed by sequential merging;
//! sorting uses unique keys; no hash-map iteration order and no wall-clock
//! time influences any result.
//!
//! ## Example
//!
//! ```
//! use fow_belief::{Belief, BeliefConfig};
//! use fow_core::{Color, Game, Move};
//!
//! let mut game = Game::new();
//! let mut white = Belief::new(Color::White, BeliefConfig::default());
//! white.update(&game.observation(Color::White));
//! game.push(Move::from_uci("e2e4").unwrap()).unwrap();
//! white.update(&game.observation(Color::White));
//! assert_eq!(white.len(), 1);
//! game.push(Move::from_uci("h7h6").unwrap()).unwrap();
//! white.update(&game.observation(Color::White));
//! assert!(white.len() > 1 && white.is_exact());
//! ```
//!
//! Evaluation harnesses that know the true position may use the
//! [`eval`] module; playing agents must not.
//!
//! ## Cost model
//!
//! A state is a full [`fow_core::Position`] (152 bytes) plus an `f64`
//! weight: 160 bytes. During an opponent-ply expansion every consistent
//! child is first a 32-byte [`key::Entry`] (128-bit exact state key, parent
//! index + move, weight); only the merged (and, above the cap, resampled)
//! representatives are materialised. Once the cap has been hit, a checkpoint
//! of the last exact set (≤ `max_states` states) is kept for replays.
//!
//! The modules [`expand`], [`key`] and [`resample`] are low-level building
//! blocks, public for benchmarks and tests.

mod belief;
pub mod expand;
pub mod key;
pub mod prior;
mod recovery;
pub mod resample;

pub use belief::{Belief, BeliefConfig, BeliefStats, BeliefStatus, EnemyMarginals, PhaseTimes};
pub use expand::ExpandCounts;
pub use fow_core::Observation;
pub use prior::{
    FeatureWeights, MovePrior, PriorConfig, PriorKind, SoftmaxPrior, UniformPrior, FEATURE_NAMES,
    NUM_FEATURES,
};

/// **Evaluation-only helpers.** They take the *true* position and are meant
/// for test and evaluation harnesses (the referee checking a belief after
/// the fact). Playing agents must never call them.
pub mod eval {
    use crate::key::{same_state, state_hash};
    use crate::Belief;
    use fow_core::Position;

    /// Index of `truth` in [`Belief::states`] (state-key equality: clocks
    /// ignored).
    pub fn index_of(b: &Belief, truth: &Position) -> Option<usize> {
        let h = state_hash(truth);
        b.states()
            .iter()
            .position(|s| state_hash(s) == h && same_state(s, truth))
    }

    /// Whether the true position is in P.
    pub fn contains(b: &Belief, truth: &Position) -> bool {
        index_of(b, truth).is_some()
    }

    /// Natural log of the belief weight of the true position (`None` if it
    /// is not in P).
    pub fn log_prob(b: &Belief, truth: &Position) -> Option<f64> {
        index_of(b, truth).map(|i| b.weights()[i].ln())
    }

    /// Number of states with strictly larger weight than the true one.
    pub fn rank(b: &Belief, truth: &Position) -> Option<usize> {
        let i = index_of(b, truth)?;
        let w = b.weights()[i];
        Some(b.weights().iter().filter(|&&x| x > w).count())
    }

    /// Fraction of the observer's fogged squares on which the belief's most
    /// likely occupant (empty or an enemy piece kind, from
    /// [`Belief::marginals`]) matches the truth. `None` if nothing is fogged.
    pub fn fog_square_accuracy(b: &Belief, truth: &Position) -> Option<f64> {
        let me = b.me();
        let fog = !truth.visible(me);
        if fog == 0 {
            return None;
        }
        let m = b.marginals();
        let mut hit = 0usize;
        let mut n = 0usize;
        for sq in 0..64u8 {
            if fog & (1u64 << sq) == 0 {
                continue;
            }
            n += 1;
            let mut best = (m.empty[sq as usize], None);
            for k in fow_core::PieceKind::ALL {
                let p = m.piece[k.index()][sq as usize];
                if p > best.0 {
                    best = (p, Some(k));
                }
            }
            let actual = truth.piece_at(sq).filter(|p| p.color != me).map(|p| p.kind);
            if best.1 == actual {
                hit += 1;
            }
        }
        Some(hit as f64 / n as f64)
    }
}
