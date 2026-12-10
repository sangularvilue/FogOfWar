# NN input features (`fow-data::features`, versions 1 and 2)

The network input for Fog of War chess is computed by
`fow_data::features::FeatureEncoder` — one Rust implementation used both when
training data is generated (`fow_data::datagen`, Python
`fogchess.generate_games`) and when a trained network plays (Python
`fogchess.FeatureEncoder` inside `fogchess.nn.NNAgent`). There is no Python
re-implementation, hence no train/serve skew.

| version | planes | content |
|---|---|---|
| 1 | 32 | current observation, memory of fogged enemy pieces, material, staleness (below) |
| **2** (default) | 41 | the 32 v1 planes **+ 9 belief planes**: a `fow_belief::Belief` run on the player's own observation stream — P(enemy P..K on the square), P(empty), belief log-size, belief status |

Both versions stay selectable (`FeatureConfig` / Python
`FeatureEncoder(version=1|2, belief_states=N)`); data shards and
checkpoints record the version, the plane count and (v2) the belief cap,
and `NNAgent` (hence the GUI) builds the matching encoder from the
checkpoint, so v1 and v2 networks both keep working. The first 32 v2
planes are bit-identical to v1: `train.py --features 1` on v2 data trains a
v1 network on exactly the same decisions.

## Information isolation

* The encoder is stateful and is fed **only the player's own
  `Observation`s, in order**: `reset(color)`, then `observe(obs)` for the
  start observation and for the observation after *every* ply (own plies
  included — the observation right after one's own move carries
  information).
* Its output is a pure function of that stream — for v2 too: the belief
  tracker behind planes 32–40 is fed the same observations and nothing
  else, and its random choices (resampling at the cap, recovery) use a
  constant seed. This is tested with the engine's anti-cheat harness
  (`crates/fow-data/tests/anticheat.rs`, v1 and v2: an agent whose policy
  is a hash of the planes passes; a deliberately peeking extra-plane
  provider is caught on top of v1 and of v2) and in Python
  (`python/tests/test_features.py`, v1 and v2: identical observation
  streams from different hidden states give bit-identical planes).
* The true board appears only as a **label** (`hidden_label`,
  `hidden_mask`) written by the data generator for the belief head.

## Layout

`num_planes × 64` values in `[0, 1]`, plane-major, index `plane * 64 + sq'`
where `sq' = sq` for White and `sq ^ 56` for Black — the orientation of
`fow_core::encode` (as a `(C, 8, 8)` array: `[plane, rank, file]`, rank 0 =
the observer's back rank, files never mirrored). This matches the policy
encoding: action `= from_sq' * 73 + plane` with the same `sq'`.

Storage / network input: `q = round(v · 255)` as uint8 (half away from
zero); the network computes `q / 255` itself (`FogNet.forward`), and
`NNAgent` feeds `FeatureEncoder.planes_u8()`, so training and play see the
exact same numbers. Binary planes are exact; decayed values are quantised
to 1/255.

| plane | name | value |
|---|---|---|
| 0–5 | `own_*` | own P, N, B, R, Q, K (1 on the piece's square) |
| 6–11 | `enemy_visible_*` | enemy P..K on currently visible squares |
| 12 | `visible` | currently visible squares |
| 13, 14 | `own_castle_*` | constant: own kingside / queenside castling right still held |
| 15 | `ones` | constant 1 (marks the board edge for zero-padded convolutions) |
| 16–21 | `remembered_*` | enemy P..K remembered on squares that are **currently fogged**: `DECAY^age`, age = opponent moves since the piece was last seen there |
| 22 | `visible_after_own_move` | visible mask of the observation right after our own last move (0 before our first move) |
| 23 | `lost_last_opponent_ply` | square(s) where we lost a piece on the most recent opponent ply (persists until the next opponent ply) |
| 24–28 | `enemy_*_not_captured` | constant: `max(initial_k − captured_k, 0) / initial_k` for k = P, N, B, R, Q (initial 8, 2, 2, 2, 1) |
| 29 | `ply` | constant: `min(ply / 300, 1)` |
| 30 | `enemy_promotion_bound` | constant: upper bound on enemy pawns that may have promoted, `/ 8` |
| 31 | `fog_staleness` | on currently fogged squares: `DECAY^age` since the square was last visible (0 if never) |

Planes 0–15 are exactly `Observation.planes()` / `fow_core::encode::observation_planes`.

Definitions:

* `DECAY = 0.9` per opponent move; `age = ceil((ply_now − ply_then) / 2)` —
  at a decision, the number of opponent moves since `ply_then`. Powers come
  from a const table built with f64 multiplications (identical on every
  platform).
* Remembered pieces come from `fow_engine::memory::ObsMemory` (last-seen
  enemy pieces, dropped when the square is seen again or when the material
  bound would be exceeded). From the standard initial position the enemy
  setup counts as seen at ply 0 and the whole board as visible at ply 0
  (rules knowledge, not peeking).
* Material: the enemy can have at most `planes[24] · 8` pawns and at most
  `planes[24+k] · initial_k + planes[30] · 8` pieces of kind `k ∈ {N, B, R, Q}`
  (`ObsMemory::enemy_max_of_kind`). Assumes the standard initial material.

### Changes relative to the original proposal

* **22**: the visible mask right after our *own last move* rather than at
  our previous decision. Its difference to plane 12 is caused by the
  opponent's move alone (pieces appearing in front of our sliders, our pawn
  captures becoming available, …), which is the most informative signal;
  the previous-decision mask mixes in the effect of our own move.
* **24–28 + 30**: the combined upper bound (initial − captured + possible
  promotions) is almost always loose after five enemy moves (any piece kind
  "may" exist again). Splitting it into "not yet captured" per kind and one
  promotion-bound plane keeps the information the network actually needs
  (e.g. "we took their queen").
* **29**: `ply / 300` instead of `/ 200`, so that the default
  `max_plies = 300` truncation draw stays visible.
* **31** (new): staleness of fogged squares — distinguishes "seen empty a
  move ago" from "never seen"; complements the remembered-piece planes,
  which only track pieces.

## v2: belief planes (32–40)

v2 appends 9 planes to the 32 above (`fow_data::belief_planes::BeliefPlanes`,
the built-in `ExtraPlanes` provider):

| plane | name | value |
|---|---|---|
| 32–37 | `belief_*` | P(enemy P, N, B, R, Q, K on the square) under the belief |
| 38 | `belief_empty` | P(square empty) — the seven planes 32–38 sum to 1 on every square without an own piece and are 0 on own pieces; 0/1 on visible squares |
| 39 | `belief_log_size` | constant: `min(ln |P| / ln 10⁶, 1)`, `|P|` = positions held (cap-independent normaliser) |
| 40 | `belief_status` | constant: 1 exact (P is the information set), 0.5 sampled (the cap was hit; unbiased sample), 0 approximate (rebuilt by constraint sampling after losing every state) |

The v2 belief: `fow_belief::Belief` with `max_states = belief_states`
(default `DEFAULT_BELIEF_STATES = 20 000`; resampled to half beyond the
cap), the fitted opponent prior (`fow_agents::presets::fitted`, E4/E5's
default when v2 was defined; the engines now default to `prior=adapt`, the
planes keep `fitted`), no replays, constant seed. Cost: ~1–2 ms per ply at the default cap in
E4/E5 games (one opponent-ply expansion per ply; marginals are computed
only when planes are requested). The final observation of a game is not
tracked (no decision follows). The tracker assumes the standard initial
position; from a FEN start it degrades to "approximate" (constraint
sampling).

Caveats: the v2 values depend on the `fow-belief` implementation and on
the fitted prior. Changes there (e.g. a better belief) shift the inputs of
already-trained v2 networks slightly — usually towards more accurate
marginals, but regenerate data / retrain after major belief changes for an
exact match. The belief cap is part of the feature definition; `NNAgent`
uses the cap recorded in the checkpoint (`belief_states=` overrides it).

Effect (`python/README.md`, *Round 2*): on one E5/E4 dataset (264k
decisions), two identical 6×64 networks trained with the same budget —
v2 vs v1: teacher top-1 0.565 vs 0.534, hidden-square belief accuracy
0.910 vs 0.869 (the arg-max of the input planes alone: 0.888), score vs
guardian 0.91 vs 0.77, vs bayes 0.41 vs 0.14, head-to-head 71 % for v2.
In those games 52 % of the decisions had an exact belief, 41 % a sampled
one (cap hit), 7 % approximate.

## Versioning and the extension hook

`FEATURES_VERSION = 2` (the latest; the default of `FeatureEncoder::new`
and `FeatureConfig::default`), `SUPPORTED_VERSIONS = [1, 2]`,
`NUM_V1_PLANES = 32`, `NUM_V2_PLANES = NUM_FEATURE_PLANES = 41` (Rust:
`fow_data::{FEATURES_VERSION, SUPPORTED_VERSIONS, NUM_FEATURE_PLANES,
PLANE_NAMES, V1_PLANE_NAMES, num_planes_of, plane_names_of, FeatureConfig,
DEFAULT_BELIEF_STATES}`; Python: `fogchess.{FEATURES_VERSION,
FEATURE_VERSIONS, NUM_FEATURE_PLANES, FEATURE_PLANE_NAMES,
DEFAULT_BELIEF_STATES, feature_plane_names(v), num_feature_planes(v)}` —
the constants describe the latest version). Any change to the planes must
bump the version and keep the old ones selectable. Data shards
(`meta.json`: `features_version`, `num_planes`, `plane_names`,
`belief_states`, `feature_id`) and checkpoints (`features: {version,
num_planes, belief_states}`) record the feature set; `train.py` refuses
data and `NNAgent` refuses checkpoints of versions the running build
cannot compute.

```rust
let enc = FeatureEncoder::new(Color::White);                         // v2, 41 planes, cap 20 000
let enc = FeatureEncoder::v1(Color::White);                          // v1, 32 planes
let enc = FeatureEncoder::with_config(c, &FeatureConfig::v2(50_000)); // v2 with another belief cap
enc.version_id();  // "v1" / "v2";  enc.belief() -> Option<&Belief> (diagnostics)
```

Further planes plug in through `fow_data::ExtraPlanes` (the v2 belief
planes are its built-in provider):

```rust
pub trait ExtraPlanes: Send {
    fn id(&self) -> String;                 // e.g. "belief-marginals-1"
    fn num_planes(&self) -> usize;          // e.g. 6
    fn reset(&mut self, color: Color);
    fn observe(&mut self, obs: &Observation);   // the same stream as the encoder
    fn write_planes(&self, out: &mut [f32]);    // num_planes*64 values in [0,1], plane*64 + orient(sq)
}
let enc = FeatureEncoder::v1(color).with_extra(Box::new(provider));
// enc.num_planes() == 32 + provider.num_planes(); enc.version_id() == "v1+<id>"
```

Extra planes are appended after the planes of the version. To generate
data with them, call `fow_data::generate_with(cfg, agent_factory, &|c|
FeatureEncoder::with_config(c, &cfg.features).with_extra(...))`; to play,
expose the same encoder construction in `crates/fow-py/src/features.rs`;
make them a new version once they become the default.

The teachers' beliefs (E4/E5) and the feature belief are separate objects
(the `Agent` trait does not expose an engine's belief), so a v2 decision
with an E4/E5 teacher tracks two beliefs. The feature belief uses a
smaller cap (20k vs the engines' 30k–100k): v2 costs ~17% more
data-generation time than v1 with E5/E4 teachers (same 20 games, one
thread: 31.7 s vs 27.1 s).
