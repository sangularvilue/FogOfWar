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
//! With [`BeliefConfig::max_parents`] below `max_states` ("delayed
//! resampling") the children of an expansion are kept up to `max_states`,
//! our next own-move observation filters them for free, and only the
//! survivors are cut to `max_parents` before the next expansion.
//!
//! ### Exact fast path of the opponent-ply expansion
//!
//! Building every child and recomputing our observation is the dominant
//! cost of an update, and most children never change what we see. For each
//! parent the expansion computes its *sensitivity set* S: the squares
//! whose contents feed our visible set (the rays of our sliders up to the
//! first blocker, our pawns' capture targets and push squares, the
//! squares our castling needs). An opponent move that captures nothing and
//! whose from/to squares (and, for a double push, the passed square) avoid
//! S leaves our visible set and everything on it exactly as in the
//! parent, so it is consistent **iff** the parent's own view already
//! equals the new observation (checked once per parent). Such moves are
//! accepted or rejected without building the child, and the child's
//! 128-bit state key is updated incrementally from the parent's; all other
//! moves are checked by building the child as before. The decisions are
//! exact (tested against building every child on random games and on
//! positions with castling rights, en passant, promotions and more than
//! 16 enemy pieces). On recorded E5 games 45% of the opponent moves are
//! decided by the fast path and only 6% still need a built child (53%
//! before; the rest are rejected by the cheap per-move prefilter).
//!
//! ## Recovery
//!
//! If P becomes empty (only possible once it was sampled — or if the stream
//! is inconsistent): (0) with [`BeliefConfig::lookback`] on, P is regrown
//! from the state set kept right before one of the last resamplings
//! (newest first), re-running the stored observations with a new seed;
//! (1) a sampled belief is rebuilt by replaying the
//! stored observation history with a different seed (bounded attempts); (2)
//! otherwise, or if that fails, states are constraint-sampled from the
//! current observation (our pieces and visible squares fixed, remaining
//! enemy material placed in the fog, last-seen squares preferred, every
//! candidate verified with `same_info`) and the belief is marked
//! [`BeliefStatus::Approximate`]. P is non-empty after every update unless
//! the game is over.
//!
//! Why lookback works: on recorded E5 games every loss of the true state
//! happened at a resampling (none elsewhere), the lost truth was a
//! typical state (median weight ≈ ½ of the average, its move ≈ ½ of
//! uniform), and P only ran empty ~20 plies later. Snapshots before the
//! resamplings let the belief redo that stretch with the observations now
//! known, instead of falling back to constraint sampling.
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
//! of the last exact set (≤ `max_states` states) is kept for replays;
//! lookback keeps up to `lookback` more sets of ≤ `max_states` states.
//!
//! One opponent-ply expansion of 109 341 parents (3.9 M moves, 2.35 M
//! consistent children merging into 812 k states), one thread: generating
//! and checking the children takes 0.12 s with the softmax prior (0.24 s
//! before the fast path; 0.08 s vs 0.25 s with the uniform prior); 27 k
//! instead of 2.35 M children are built. Grouping the 2.35 M entries takes
//! 0.13 s and materialising 0.11 s (only the ≤ `max_states` survivors of
//! the cap are materialised in practice). See `examples/belief_bench.rs`;
//! `examples/belief_fingerprint.rs` hashes every state and weight of
//! random games (used to check that speedups change no result).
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
    FeatureWeights, MixtureComponent, MixturePrior, MixtureSpec, MovePrior, PriorConfig, PriorKind,
    RichPrior, RichWeights, SoftmaxPrior, UniformPrior, FEATURE_NAMES, NUM_FEATURES, NUM_RICH,
    RICH_NAMES,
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
