# fogchess.seq — a transformer over the raw observation stream

The network sees **only its own raw observation stream**: what the player
sees each ply, from its own point of view, as tokens. No engine-derived
input (no belief planes, no remembered pieces, no material counts, no
staleness), and each ply contributes only what is new. Attention has to
learn which pieces relate and do the inference itself. The engines (E4/E5)
keep their belief tracker; the true board appears only as a training
target of an optional belief head. (Decision: `DESIGN.md` §9.)

Contents: [token format](#token-format) · [data](#data) · [model](#model) ·
[training and evaluation](#training-and-evaluation) ·
[results](#results-the-honest-comparison) · [on the Mac](#on-the-mac-apple-silicon-mps) ·
[next steps](#next-steps-scaling-and-rl).

## Token format

`fow-data::tokens` (Rust; `TOKEN_FORMAT_VERSION = 1`), exposed as
`fogchess.Tokenizer`. A stateful per-player tokenizer is fed that player's
`Observation`s in order — the start observation, then the observation after
**every** ply, own plies included — and emits, per observation, only what
changed since the previous one:

1. one **square token** per square whose content changed, in ascending
   oriented square order. Content ∈ 14 classes: `fog`, `empty` (visible),
   `own_pawn` … `own_king`, `enemy_pawn` … `enemy_king` (visible enemy).
   Before the first observation every square counts as fog, so the start
   observation is a full snapshot (32 square tokens from the initial
   position);
2. one **step token**: kind (start / after our move / after the opponent's
   move), ply, whether we are to move, our move when we just moved (from,
   to, promotion), our castling rights, which castlings are legal now, the
   e.p. square (only when we may capture e.p.), the outcome once the game is
   over; the start token also says whether we are Black.

Nothing else. What we captured is the target square's content before our
move; what we lost is an own piece turning into something else: both follow
from earlier tokens, so they are left to the network. The step token
restates the observation's few non-board fields because it is emitted every
ply anyway (it marks time and is the decision read-out); delta-coding them
would save no tokens.

**Orientation**: squares are oriented for the observer exactly as in
`fow_core::encode` (`sq' = sq` for White, `sq ^ 56` for Black: ranks
flipped, files kept), so square `sq'` of a token is the origin `sq'` of the
AlphaZero action `sq' * 73 + plane`. In that frame both colours start from
the same picture (king e1, queen d1).

**Rows** (`Tokenizer.observe(obs)` returns int32 `(k, 8)`):

| col | `type` | `ply` | `square` | `content` | `promo` | `flags` | `ep` | `outcome` |
|---|---|---|---|---|---|---|---|---|
| square token | 0 | ply | `sq'` 0..63 | 0..13 | 0 | 0 | 0 | 0 |
| step token | 1 start, 2 own move, 3 opponent move | ply | own move: from' (else 64) | own move: to' (else 64) | 0 none, 1 N, 2 B, 3 R, 4 Q | bits: 1 own O-O right, 2 own O-O-O right, 4 O-O legal, 8 O-O-O legal, 16 we are to move, 32 we are Black (start only) | 0 none, else 1 + e.p. `sq'` | 0 running, 1 we won, 2 we lost, 3 fifty-move, 4 repetition, 5 no legal moves, 6 max plies |

Guarantees (tests: `crates/fow-data/src/tokens.rs`,
`crates/fow-data/tests/token_anticheat.rs`, `python/tests/test_seq.py`):

* **Invertible**: `fogchess.decode_tokens(rows)` (Rust `Detokenizer`)
  rebuilds every observation exactly (`==`, hence `same_info`) — random,
  FEN (castling, e.p., promotions) and engine games, both colours.
* **Pure function of the player's own observations**: an agent whose policy
  is perturbed by a hash of its token stream passes the engine's anti-cheat
  harness (80 pairs, 66 with diverged hidden states, 0 mismatches); a token
  source that peeks at the true board is caught. Python: identical
  observation streams from different hidden states give identical rows.

**Token counts** (Round 2 E5/E4 games, 4,200 games, both players; human
games in brackets):

| | mean | p95 | max |
|---|---|---|---|
| tokens per ply (one observation, incl. its step token) | 4.9 [4.5] | 13 [11] | 32 [35] |
| square tokens per ply | 3.9 [3.5] | 12 [10] | 31 [34] |
| start snapshot | 33 | 33 | 33 |
| tokens per player stream (one game) | 342 [295] | 565 [545] | 1,173 [1,368] |
| tokens per game (both streams) | 684 [590] | 1,120 [1,085] | 2,062 [2,606] |
| plies per game | 62.9 [58.6] | 103 [111] | 211 [256] |

A stream is short (one game ≈ 340 tokens for one player), so full causal
attention over a whole game is cheap; the recurrent variant (64 latent
square slots updated per ply) was not needed.

## Data

Zero redundancy in storage too (`fogchess.seq.data`): a games directory is
`meta.json` + `games.npz` with only

* per game: `plies` (game boundaries), `game_index` (source id: split,
  provenance), `white` / `black` (teacher spec index);
* per decision (one per ply): `action` (move played, 4672 action in the
  mover's orientation), `value` (teacher value estimate, NaN if none),
  `random_move`, `policy_count`;
* per teacher-policy entry: `policy_action`, `policy_prob` — the teacher's
  policy restricted to its non-zero entries (1.9 per decision on average);
* only for sources whose games do not all end on the board (human games):
  `result`, `termination`.

Everything else is **replayed in Rust when loading** (`fogchess.replay_games`,
4,200 games in < 1 s): both players' token streams, the legal actions of
every decision (from the mover's observation), the outcome, and the
hidden-board label. `meta.json` keeps the ply cap (max-plies draws), the
specs and, as a checksum, the W/B/D counts the replay must reproduce.

```bash
# Round 2 imitation shards (55.6 MB) -> 1.84 MB; verifies by replay that the
# recorded actions reproduce every game's length, result, reason, legal sets
# and hidden labels (all 4,200 games, 264,234 decisions: bit-exact)
python -m fogchess.seq.data imitation /path/to/runs/data/e5e4_v2 runs/games/e5e4_v2
# chess.com human games (docs/HUMAN_GAMES.md) -> 258 kB; target = the human move
python -m fogchess.seq.data human /path/to/runs/human/chesscom_fow.jsonl runs/games/human
python -m fogchess.seq.data stats runs/games/e5e4_v2      # the token table above
```

`load_seq_data(dirs)` → `SeqData` (streams `2·g + colour`, per-decision
targets); `collate(data, streams)` → one batch of whole streams (padded;
per-decision step-token index, the 64 slot indices, dense policy target and
legal mask, value / belief targets). The validation games are chosen
exactly as `fogchess.nn.data.FogData.split_by_game` does on the same game
ids, so the Round 2 conversion gets the ResNets' 210 held-out games
(13,459 decisions).

## Model

`SeqNet` (`model.py`), defaults (the README's "arch2"): d = 128, 6 trunk
layers, 4 heads, MLP 4×, two slot layers — **1.81M parameters** (the first
architecture, `--first-architecture`: 1.56M; the Round 2 ResNets: 1.02M /
1.03M).

* **Embedding**: square tokens `square + content`; step tokens `kind +
  from + to + promotion + flags + e.p. + outcome`; every token `+ type +
  linear(sinusoidal ply features)`.
* **Trunk**: pre-LN causal self-attention blocks with rotary embeddings
  whose position is the **ply** (tokens of one observation share it).
  Square links (`square_link`, default on): each block first adds a
  projection of its input at the *previous token about the same square*,
  so a square's history is one hop per layer away.
* **Decisions** are read at the step tokens where the player is to move.
  A square-slot decoder builds 64 slots: slot `s` starts from the trunk
  state at the latest token about square `s` (a learned "never seen" vector
  before any; this pointer is an index over the tokens, not a feature),
  + square embedding + a projection of the decision token; then
  `decoder_layers` (default 2) slot layers = self-attention among the 64
  slots and the decision token + MLP, optionally preceded by
  cross-attention from the slots to the causal prefix (`decoder_cross`,
  keys up to the decision token; the first architecture: one layer with
  it). The slots are the network's board.
* **Heads**: policy — each slot's 73 move-type logits for moves *from* its
  square, i.e. exactly the 4672 AlphaZero layout `sq' * 73 + plane`, plus
  (`pair_policy`, default on) an attention score `q(slot_from) ·
  k(slot_to)` of the move's two squares; masked by the legal moves (which
  follow from the observation alone: `replay_games` in training,
  `obs.legal_actions()` in play); value — W/D/L from the decision token
  after the decoder; belief (switch `--no-belief`, default on) — 7 classes
  per square vs the true board on hidden squares.
* **Training efficiency**: one forward pass over a batch of whole streams
  gives every decision of those games (trunk once per token, decoder once
  per decision).
* **Play efficiency**: `init_state` / `extend(state, rows)` /
  `decide(state)` keep a KV cache per layer (plus the block inputs for the
  square links and the decoder's memory keys with cross-attention), so a
  move costs the new tokens plus one read-out. Incremental and
  full-sequence outputs agree to ~1e-6 (`test_incremental_equals_full_sequence`).
* Float32 only; ops available on CPU, CUDA and MPS (SDPA with boolean
  masks, gather, embedding, layer norm).

Checkpoints (`best.pt` by validation loss, `last.pt`) record `format:
"fogchess-seq"`, `model_type: "seq-transformer"`, `token_format_version`,
the model config, arguments and metrics. `SeqAgent` (`agent.py`) has the
`Opponent` protocol of `fogchess.nn.NNAgent` (`reset`, `observe`, `act`,
`policy`, `evaluate`, `value`, `last_info`) and refuses checkpoints of a
token format this build does not produce. `fogchess.nn.agent.load_checkpoint`
/ `load_agent` load either kind, so `python -m fogchess.nn.evaluate`,
`scripts/nn_head_to_head.py` and the GUI (`models/*/best.pt`) play
sequence models; ResNet checkpoints are unchanged.

## Training and evaluation

```bash
python -m fogchess.seq.train --games runs/games/e5e4_v2 --out runs/seq/e5e4_arch2 \
    --tokens 4096 --steps 3000 --warmup 150 --lr 1e-3 --dropout 0.1 \
    --value-blend 0.3 --belief-weight 0.5 --threads 1 --eval-every 375
python -m fogchess.nn.evaluate --checkpoint runs/seq/e5e4_arch2/best.pt \
    --opponents guardian bayes --games 200 --temperature 0 --seed 1
python scripts/nn_head_to_head.py runs/seq/e5e4_arch2/best.pt models/e5e4-imitation-v2-6x64/best.pt --games 200
python scripts/human_move_agreement.py runs/games/human runs/seq/e5e4_arch2/best.pt models/e5e4-imitation-v2-6x64/best.pt
python scripts/seq_move_cost.py runs/seq/e5e4_arch2/best.pt    # ms per move, incremental vs full re-run
scripts/seq_experiment.sh                                      # every run below, in order
```

Options: `--tokens` (padded tokens per batch; ~350 decisions at 4096),
`--steps` / `--epochs` / `--minutes`, `--d-model --layers --heads
--mlp-ratio --decoder-layers`, `--[no-]decoder-cross`, `--[no-]square-link`,
`--[no-]pair-policy`, `--first-architecture`, `--no-belief`,
`--value-blend`, `--timeout-value-weight` (human games lost on time; default
0 = no value target), `--train-games N` (data scaling: N of the training
games, same validation games), `--init CKPT` (fine-tune), `--max-decisions`
(subsample decisions per stream), `--device`, `--amp`.

## Results: the honest comparison

`scripts/seq_experiment.sh`, on the Round 2 data: the same 4,200 E5/E4
games and the same 210 held-out games (13,459 decisions) as the ResNets
(`python/README.md`, *Round 2*). Every run: 3,000 steps of ~354 decisions
(4.2 epochs; the ResNets had 5.1), AdamW lr 1e-3 (cosine to 2 %, warm-up
150, weight decay 0.05), dropout 0.1, `--value-blend 0.3`,
`--belief-weight 0.5`, seed 0, **one CPU thread**: ~170–220 decisions/s,
80–105 min per run on the shared machine (the ResNets: ~455 samples/s,
47 min). Best checkpoint by validation loss (here always the last one).

Two architectures:

* **first** (`--first-architecture`): one slot-decoder layer with
  cross-attention to the stream, per-slot 73-plane policy (1.56M
  parameters);
* **arch2** (now the defaults; spelled out `--square-link --pair-policy
  --decoder-layers 2 --no-decoder-cross`; 1.81M parameters, 198 vs 220
  decisions/s): trunk blocks read the previous token about the same
  square, the policy adds a from-slot · to-slot attention score, and two
  slot ("board") layers replace the one with cross-attention. Designed
  after the first model's diagnostics (below) — each change targets one
  of its failures.

**Validation** (13,459 decisions of the 210 held-out games):

| | seq, first | seq, arch2 | ResNet v1 (32 planes) | ResNet v2 (41 planes incl. belief) |
|---|---|---|---|---|
| input | raw tokens | raw tokens | engineered planes | planes + belief tracker |
| parameters | 1.56M | 1.81M | 1.02M | 1.03M |
| top-1 agreement with the teacher | 0.453 | 0.502 | 0.534 | **0.565** |
| agreement with the move played | 0.376 | 0.425 | 0.454 | **0.483** |
| policy KL to the teacher | 1.93 | 1.75 | 1.58 | **1.44** |
| value accuracy (game result) | 0.643 | 0.686 | 0.694 | **0.701** |
| belief accuracy, hidden squares (predict empty: 0.661) | 0.811 | 0.834 | 0.869 | **0.910** |
| hidden enemy pieces located | 0.595 | 0.674 | 0.730 | **0.828** |

**Arena** (200 colour-balanced games per cell, arg-max play, seed 1, as in
Round 2; score ± 95 % CI, W/D/L) and head-to-head
(`scripts/nn_head_to_head.py`, 200 games, 2 random opening moves per side):

| network | vs guardian | vs bayes (E4) | vs v2 ResNet | vs v1 ResNet | ms/move |
|---|---|---|---|---|---|
| seq, first | 0.180 ± 0.052 (34/4/162) | 0.015 ± 0.015 (2/2/196) | 0.100 ± 0.041 (19/2/179) | | 6–8 |
| seq, arch2 | 0.662 ± 0.063 (126/13/61) | 0.125 ± 0.042 (18/14/168) | 0.188 ± 0.051 (31/13/156) | 0.312 ± 0.062 (55/15/130) | 7–9 |
| ResNet v1 (Round 2) | 0.770 ± 0.058 (152/4/44) | 0.135 ± 0.045 (23/8/169) | 0.290 ± 0.060 | — | 2–3 |
| ResNet v2 (Round 2, `models/e5e4-imitation-v2-6x64`) | **0.912 ± 0.038** (181/3/16) | **0.412 ± 0.059** (58/49/93) | — | 0.710 ± 0.060 | 3–17 |

(v1 vs v2 is the Round 2 head-to-head seen from v1's side.)

**Diagnostics** (validation positions; `arg-max` moves; the true board only
for scoring):

| | seq, first | seq, arch2 | ResNet v1 | ResNet v2 | teacher |
|---|---|---|---|---|---|
| takes an available capture of the visible king (203 positions) | **0.64** | 1.00 | 0.99 | 1.00 | 1.00 |
| moves that let the opponent capture our king at once | 4.4 % | 4.0 % | 3.6 % | 3.0 % | 1.5 % |
| belief on hidden squares where an enemy piece was last seen ("last seen" rule: 0.580) | 0.583 | 0.735 | | | |

**What this says**

* **The raw-stream transformer trails both ResNets, plainly**, on every
  validation metric and in play: arch2 is about v1's level against E4
  (0.125 vs 0.135) but below it against guardian (0.66 vs 0.77) and
  head-to-head (0.31, −137 Elo), and far below v2 (0.19 head-to-head,
  −255 Elo; 0.125 vs 0.41 against E4). Same data, similar size, similar
  steps: the networks with engineered inputs get the board, the
  remembered pieces and (v2) a belief handed to them; the transformer has
  to learn all of it, and at this budget (one CPU core, 3,000 steps) it
  has not finished: it was still improving, and half the games gave the
  same result (ablations below).
* **The first architecture's failures were structural, and cheap to fix.**
  It took an available king capture only 64 % of the time (a per-slot
  73-way head cannot easily see *what* is on the target square) and its
  belief on squares where it had last seen an enemy piece was no better
  than the trivial "last seen" rule (finding a square's history by
  content-based attention is hard to learn). arch2 takes every available
  king capture and its last-seen belief rises to 0.735; overall it gains
  +0.05 top-1, +0.04 value accuracy and +0.48 against guardian at the same
  cost. The three changes were made together (one run each was all the
  budget allowed), so their shares are not measured; each addresses one
  of the failures directly (pair term → target square in the logit,
  square links → per-square history).
* Both were still improving at the end (validation loss falling every
  evaluation): the budget, not over-fitting, limits these runs — unlike
  the ResNets' value heads, which over-fitted after ~2 epochs (see also
  the half-data run below).

**Ablations on arch2** (same settings, 3,000 steps each; validation on the
Round 2 held-out games):

| | arch2 | no belief head | human pretraining → fine-tuning | half the games |
|---|---|---|---|---|
| training | 3,000 steps, 3,990 games | 3,000 steps, no belief target | 1,000 steps on human games, then 2,000 on the engine games | 3,000 steps, 1,995 games |
| top-1 agreement with the teacher | 0.502 | 0.506 | 0.497 | 0.499 |
| agreement with the move played | 0.425 | 0.427 | 0.420 | 0.421 |
| value accuracy | 0.686 | 0.661 | 0.672 | 0.684 |
| belief accuracy, hidden squares | 0.834 | — | 0.833 | 0.833 |
| vs guardian | 0.662 ± 0.063 | 0.655 ± 0.064 | 0.632 ± 0.066 | 0.652 ± 0.065 |
| vs bayes (E4) | 0.125 ± 0.042 | 0.033 ± 0.017 | 0.072 ± 0.028 | 0.138 ± 0.043 |
| vs v2 ResNet | 0.188 ± 0.051 | 0.203 ± 0.052 | 0.220 ± 0.055 | 0.160 ± 0.047 |

* **The belief head helps, mostly the value and the play against E4**: the
  policy is the same without it (0.506 vs 0.502 top-1, within noise), but
  value accuracy drops 0.686 → 0.661 and the score against bayes 0.125 →
  0.033 (CIs disjoint); guardian and head-to-head are unchanged. Keep it
  on (it costs almost nothing: one small linear layer per slot).
* **Data scaling: half the games, the same result.** 1,995 instead of
  3,990 training games, same 3,000 steps (8.5 instead of 4.2 epochs):
  every metric within noise (top-1 0.499 vs 0.502, value 0.684 vs 0.686,
  guardian 0.65 vs 0.66, bayes 0.14 vs 0.125, head-to-head 0.16 vs 0.19).
  At this budget the runs are **compute-limited, not data-limited**: even
  8.5 epochs over 2k games did not over-fit (validation loss fell at
  every evaluation). More games pay off only together with (much) longer
  training — the first thing to scale on the Mac.

**Human games** (3,154 chess.com games, `docs/HUMAN_GAMES.md`; read from
the local JSONL, never committed): agreement with the **human** move on
158 held-out games (9,599 decisions; split by game with `--val-frac 0.05
--seed 0`, so the pretrained model never saw them), ± 95 % CI:

| network | human-move top-1 | after ply 10 |
|---|---|---|
| ResNet starter (guardian/greedy imitation) | 0.215 ± 0.008 | |
| ResNet v2 (E5/E4 imitation) | 0.290 ± 0.009 | 0.301 |
| seq, first architecture (E5/E4) | 0.248 ± 0.009 | 0.252 |
| seq, arch2 (E5/E4) | 0.292 ± 0.009 | 0.304 |
| seq, arch2 pretrained on human games only (1,000 steps) | **0.333 ± 0.009** | 0.324 |
| seq, arch2 human → engine fine-tuned | 0.297 ± 0.009 | 0.307 |

* Engine imitation transfers to human moves about equally for the ResNet
  v2 and arch2 (0.29); 1,000 steps on the human games alone give 0.333.
  The human targets are one-hot (no teacher policy) and the value target
  drops the 226 timeouts (`--timeout-value-weight 0`).
* **Pretraining on the human games did not help the engine-imitation
  task at equal total steps**: −0.005 top-1, −0.014 value accuracy, the
  same belief accuracy, and no better in play (guardian and head-to-head
  within the CIs, E4 bayes 0.07 vs 0.125). The runs are compute-limited
  (see the half-data run), so the 1,000 human steps are mostly 1,000
  engine steps fewer. Pretraining may pay off *in addition to* a full
  engine schedule, or where engine data becomes the limit — which this
  budget could not test. On the Mac: `train --games runs/games/human
  --steps 3000 --out runs/seq/human_pre`, then `train --games
  runs/games/e5e4_v2 --init runs/seq/human_pre/last.pt --steps 3000`
  vs 3,000 steps from scratch (both with the settings above).

## On the Mac (Apple silicon, MPS)

Everything here was measured on a shared Linux CPU with **one thread**; no
Mac was available, so the MPS numbers below are estimates — measure with a
short run (`--steps 50`) before a long one. The code is float32 only and
uses no op that MPS lacks (the decision-layout index bookkeeping runs on
the CPU), so `--device auto` picks MPS and nothing needs
`PYTORCH_ENABLE_MPS_FALLBACK`.

Setup (as in `python/README.md`): native arm64 Python, `pip install maturin
numpy torch pytest`, `maturin develop --release`, then
`pytest python/tests/test_seq.py` (28 tests, about a minute).

**1. Train longer on the games you have.** The half-data run says the
4,200 Round 2 games are not the limit at 3,000 steps (1M decisions seen):
the runs here are compute-limited. On MPS, give the same games 5–10× the
decisions, with a larger batch, and watch the validation loss
(`best.pt` keeps the best evaluation):

```bash
python -m fogchess.seq.train --games runs/games/e5e4_v2 --out runs/seq/e5e4_long \
    --tokens 16384 --steps 6000 --warmup 300 --lr 1e-3 --dropout 0.1 \
    --value-blend 0.3 --belief-weight 0.5 --eval-every 500 --threads 4
```

(6,000 steps × ~1,400 decisions ≈ 8.4M decisions ≈ 33 epochs; stop or add
data once the validation loss turns up — for the ResNets' value heads
that was after ~2 epochs; the transformer showed no sign of it yet, even
at 8.5 epochs over half the games.)

**2. Then more games.** Generate E5/E4 games with all performance cores,
`--features 1` (the sequence model does not use the planes; v1 skips the
feature belief, ~17 % faster), a new seed per batch of games, then convert
(seconds; the games format is ~440 bytes per game):

```bash
python -m fogchess.nn.gen_data --out runs/data/e5e4_r3 --games 20000 --threads 10 \
    --teachers search:worlds=16,kcworlds=256,states=30000 search:worlds=16,kcworlds=256,states=30000 \
               bayes:states=30000 \
    --opening-random-plies 8 --opening-random-prob 0.5 --seed 2027 --shard-games 200 --features 1
python -m fogchess.seq.data imitation runs/data/e5e4_r3 runs/games/e5e4_r3
```

At ~40 decisions/s per core (Round 2), 10 cores give ~400 decisions/s:
20,000 games (1.26M decisions) in ~55 min. `--resume` continues.

**3. Then a bigger model.** Several games directories can be given at
once (`--games runs/games/e5e4_v2 runs/games/e5e4_r3`; every game stays
wholly in train or validation). Suggested settings, by data size:

| data | model | batch | steps | params |
|---|---|---|---|---|
| ≤ 5k games (Round 2) | defaults (d 128, 6 layers, 4 heads, 2 slot layers) | `--tokens 4096`–`16384` | 3000 here; 6000 × 16k tokens on the Mac | 1.8M |
| ~20k games | `--d-model 192 --layers 8 --heads 6 --decoder-layers 3` | `--tokens 16384` | 10–15k | 5.4M |
| ≥ 50k games | `--d-model 256 --layers 8 --heads 8 --decoder-layers 3` | `--tokens 32768` | 20k+ | 9.5M |

```bash
python -m fogchess.seq.train --games runs/games/e5e4_v2 runs/games/e5e4_r3 --out runs/seq/r3_d192 \
    --d-model 192 --layers 8 --heads 6 --decoder-layers 3 --tokens 16384 --steps 12000 --warmup 500 --lr 1e-3 \
    --dropout 0.1 --value-blend 0.3 --belief-weight 0.5 --eval-every 1000 --threads 4
```

* `--tokens` is the padded token count per batch (~350 decisions per 4096
  tokens). On MPS, larger batches pay off: the default model at 4096 tokens
  is too small to fill the GPU (expect roughly CPU speed); from 16k tokens
  and d ≥ 192 the GPU should be several times faster than one CPU core
  (estimate: ~2–5k decisions/s for d 192 × 8 at 16k tokens on an M-series
  Pro). Raise `--lr` no further than ~1.5e-3 with a larger batch; keep a
  warm-up of ~5 % of the steps.
* `--threads 4` is for the CPU side (collate / prefetch thread and the
  index bookkeeping); the network runs on the GPU.
* `--amp auto` (fp16 on MPS with a grad scaler) is supported but was not
  tested here; start with `--amp off` (float32) and compare a short run.
* Memory: activation memory is ~`tokens × d × layers` plus the decoder's
  `decisions × 65 × d` per layer; 32k tokens at d 256 fit easily in 16 GB.
* **Play / evaluation: use the CPU.** A move costs the new tokens (~5) plus
  one decoder read-out at batch 1 — a few hundred small kernels, where MPS
  launch latency dominates. On one core here the trained default model
  takes 6–9 ms per move (observe + act, on the loaded machine; re-running
  the whole stream instead: 9–12 ms); an M-series performance core should be
  ~1.5–2× faster, and MPS no faster at batch 1. `fogchess.nn.evaluate`
  defaults to the CPU; the GUI picks MPS when available — start it with
  `FOGCHESS_DEVICE=cpu` to play on the CPU.

## Next steps: scaling and RL

**Scaling (in this order).**

1. **Longer training first.** Every run here was still improving at the
   end, and half the games gave the same result: the 3,000 one-core steps
   are the limit. On the Mac: 5–10× the decisions on the same games.
2. **Then more games**, once the validation loss stops falling. E5/E4
   games are the expensive part (~40 decisions/s per core; 20k games are
   about an hour on 10 cores) — or RL (below), which needs no E5 search.
3. **Then width/depth and batch** (table above). Keep the arch2 options
   (the defaults); with more compute try `--decoder-layers 3–4` (the slot
   layers are the board the policy reads) before more trunk layers.
4. **Watch the tactics, not only top-1**: arg-max top-1 hides blunders.
   The diagnostics above (taking an available king capture, moves that
   let the king be captured) separated the architectures much more
   clearly than top-1, and track the arena results.

**Combining with RL** (`fogchess.rl`, PPO). The trainer's policy interface
already anticipates this (`encoding="raw"`, per-env state). A sequence
policy needs:

* **acting**: one `fogchess.Tokenizer` per env seat and a KV-cache state
  per env (`SeqNet.init_state / extend / decide`). For a batch of envs,
  batch the `extend` calls (pad the 1–35 new tokens per env) or, on a GPU,
  simply re-run the whole stream of every env each step (≤ 1–2k tokens:
  cheap, and no cache bookkeeping);
* **the update**: store only each episode's token rows and the decision
  indices; recompute log-probs, values and entropies with the **training
  path** (`SeqNet.forward`: one pass per stream gives every decision), so
  the PPO ratio uses exactly the network that is being optimised. The
  incremental path is only for acting; `test_incremental_equals_full_sequence`
  guarantees the two agree;
* the W/D/L value head matches the trainer's `value_logits`; keep the
  belief head as an auxiliary loss during RL (the label is free from the
  referee at training time and is never an input);
* initialise from the imitation checkpoint and keep a KL anchor to it (or
  mix in imitation batches): imitation gives the opening and the tactics,
  RL the rest. Self-play needs no E5 search, so RL data is cheap where
  imitation data is not — that is where the extra data for this
  architecture can come from.
