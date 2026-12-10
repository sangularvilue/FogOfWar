# NN input features (`fow-data::features`, version 1)

The network input for Fog of War chess is computed by
`fow_data::features::FeatureEncoder` — one Rust implementation used both when
training data is generated (`fow_data::datagen`, Python
`fogchess.generate_games`) and when a trained network plays (Python
`fogchess.FeatureEncoder` inside `fogchess.nn.NNAgent`). There is no Python
re-implementation, hence no train/serve skew.

## Information isolation

* The encoder is stateful and is fed **only the player's own
  `Observation`s, in order**: `reset(color)`, then `observe(obs)` for the
  start observation and for the observation after *every* ply (own plies
  included — the observation right after one's own move carries
  information).
* Its output is a pure function of that stream. This is tested with the
  engine's anti-cheat harness (`crates/fow-data/tests/anticheat.rs`: an
  agent whose policy is a hash of the planes passes; a deliberately
  peeking extra-plane provider is caught) and in Python
  (`python/tests/test_features.py`: identical observation streams from
  different hidden states give bit-identical planes).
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

## Versioning and the v2 hook

`FEATURES_VERSION = 1`, `NUM_FEATURE_PLANES = 32` (Rust:
`fow_data::{FEATURES_VERSION, NUM_FEATURE_PLANES, PLANE_NAMES}`, Python:
`fogchess.{FEATURES_VERSION, NUM_FEATURE_PLANES, FEATURE_PLANE_NAMES}`).
Any change to the planes must bump the version. Data shards
(`meta.json`) and checkpoints record `features_version` and the plane
count; `train.py` refuses data and `NNAgent` refuses checkpoints that do
not match the running build.

Extra planes (planned v2: per-square marginals `P(enemy kind k on sq)` of a
belief tracker, possibly its entropy / log-size) plug in through
`fow_data::ExtraPlanes`:

```rust
pub trait ExtraPlanes: Send {
    fn id(&self) -> String;                 // e.g. "belief-marginals-1"
    fn num_planes(&self) -> usize;          // e.g. 6
    fn reset(&mut self, color: Color);
    fn observe(&mut self, obs: &Observation);   // the same stream as the encoder
    fn write_planes(&self, out: &mut [f32]);    // num_planes*64 values in [0,1], plane*64 + orient(sq)
}
let enc = FeatureEncoder::new(color).with_extra(Box::new(provider));
// enc.num_planes() == 32 + provider.num_planes(); enc.version_id() == "v1+<id>"
```

The extra planes are appended after plane 31. To generate data with them,
call `fow_data::generate_with(cfg, agent_factory, &|c| FeatureEncoder::new(c)
.with_extra(...))`; to play, expose the same encoder construction in
`crates/fow-py/src/features.rs`. When the v2 set becomes the default, bump
`FEATURES_VERSION` to 2 and record the extra id in the metadata. A belief
tracker used by the teacher (E4/E5) and one used for features should be the
same object (or at least the same code and seed) to avoid computing it
twice per decision.
