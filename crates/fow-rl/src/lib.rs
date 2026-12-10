//! # fow-rl — batched RL environment for Fog of War chess (DESIGN.md §6 Phase IV)
//!
//! [`VecEnv`] runs `N` independent games for one **learner** seat each,
//! steps them in parallel on its own rayon pool and writes the learner's
//! network inputs straight into flat buffers:
//!
//! * per-seat inputs from a pluggable [`SeatEncoder`] fed **only that
//!   seat's own observations** ([`ObsEncoding`], chosen at construction):
//!   feature planes of [`fow_data::FeatureEncoder`] (v2 by default, v1
//!   selectable), quantised to `u8` exactly like the imitation data
//!   (`round(255·v)`); or **raw** observation streams ([`RawBatch`]: the
//!   seat's new observations since its previous decision, as a
//!   struct-of-arrays, for sequence models); or a custom encoder;
//! * legal-action masks over the 4672-action space;
//! * rewards `+1 / 0 / −1` at the end of an episode (no shaping),
//!   `terminated` / `truncated` (a `max_plies` draw) flags, automatic reset
//!   and one [`EpisodeRecord`] per finished episode.
//!
//! **Opponents.** Each episode draws its opponent from a weighted mix
//! ([`VecEnv::set_opponents`]) of
//!
//! * registry engines (`"guardian"`, `"bayes:states=30000"`, … — anything
//!   [`fow_agents::make_agent`] accepts), played inside the env, and
//! * **external** opponents (`"external"` or `"external:<label>"`), whose
//!   moves come from the caller: self-play, frozen league snapshots. When an
//!   external opponent is to move, the env stops and reports it
//!   ([`VecEnv::pending_external`]); the caller reads that seat's own inputs
//!   and mask ([`VecEnv::write_external_inputs`] / [`VecEnv::external_raw`])
//!   — from a second encoder that sees only the opponent's observations —
//!   and answers with
//!   [`VecEnv::step_external`]. A learner step is complete when nothing is
//!   pending: the learner-centric results (reward, flags, episodes) of the
//!   learner's last action then cover every opponent move in between.
//!
//! **Information isolation.** Network inputs are a pure function of one
//! seat's own observation stream (tested in `tests/anticheat.rs` with pairs
//! of games whose hidden states differ but whose learner observations do
//! not). The true board leaves the env only through the explicit label
//! method [`VecEnv::write_belief_targets`] (for an auxiliary belief loss) and
//! the referee accessor [`VecEnv::referee`] (tests / evaluation harnesses).
//!
//! **Determinism.** Episode `k` of env `i` is a pure function of `(seed, i,
//! k, opponent mix, actions)`: its seed is `mix_seed(mix_seed(seed, i), k)`,
//! from which the opponent draw, the learner colour (if random) and the
//! engine's seed derive. Envs never share state, so the output does not
//! depend on the number of threads or on the number of other envs (tested in
//! `tests/determinism.rs`).

pub mod encoder;
pub mod vecenv;

pub use encoder::{
    EncoderFactory, InputKind, ObsEncoding, PlanesEncoder, RawBatch, RawEncoder, SeatEncoder, RAW_NONE,
};
pub use vecenv::{
    default_agent_factory, AgentFactory, EpisodeRecord, LearnerColor, OpponentKind, StepCounters,
    VecEnv, VecEnvConfig, Waiting,
};
