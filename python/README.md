# fogchess — Python bindings

Fog of War chess (chess.com rules: no check, capture the king to win) with a
Rust core (`crates/fow-core`) and a Python package for training neural
networks: a referee `Game`, per-player `Observation`s, NN encodings and
gym-style environments. See `DESIGN.md` at the repository root for the exact
rules, the observation contract and the action encoding.

**Information isolation.** A playing agent only ever gets `Observation`
objects — its own. The true board is reachable only through the referee
`Game`; methods that reveal it are marked *REFEREE ONLY* and the environments
never hand a `Game` to an agent.

## Install / build

Requirements: Rust ≥ 1.85 (`rustup`), CPython ≥ 3.9, a C toolchain.
The extension is built as an `abi3` wheel: one build works on every CPython
≥ 3.9 of the same platform.

**Linux**

```bash
cd fogchess                                   # repository root
python3 -m venv .venv && source .venv/bin/activate
pip install maturin numpy                     # + pytest gymnasium for the tests
maturin develop --release                     # builds and installs `fogchess` into the venv
```

**macOS (Apple silicon or Intel)**

```bash
xcode-select --install                        # once: C toolchain / linker
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # once: Rust
cd fogchess
python3 -m venv .venv && source .venv/bin/activate
python -c "import platform; print(platform.machine())"   # should print arm64 on Apple silicon
pip install maturin numpy
maturin develop --release
```

Use a native (arm64) Python on Apple silicon — an x86_64 Python under
Rosetta gets an x86_64 extension. PyTorch with MPS works with the same venv
(`pip install torch`).

Other ways to build:

* `pip install .` (or `pip install -e .`) — uses maturin as the PEP 517 backend.
* `maturin build --release` — wheel in `target/wheels/`; on macOS
  `maturin build --release --target universal2-apple-darwin` for a fat wheel
  (after `rustup target add x86_64-apple-darwin aarch64-apple-darwin`).
* After changing Rust code, re-run `maturin develop --release`; Python-only
  changes in `python/fogchess/` are picked up directly (editable install).

Tests:

```bash
pip install pytest gymnasium                  # gymnasium is optional at runtime
pytest python/tests -s                        # -s shows the throughput report
cargo test -p fow-py                          # Rust-side tests (needs a Python with libpython)
```

`gymnasium` is optional: without it everything works except
`fogchess.SingleAgentGymEnv` (`fogchess.HAS_GYMNASIUM` tells which).

## Quick start

```python
import numpy as np
import fogchess as fc

env = fc.FogChessEnv(max_plies=300)          # two-player referee loop
obs, info = env.reset()                       # obs: the player to move's own view
done = False
while not done:
    planes = obs.planes()                     # float32 (16, 8, 8), mover's orientation
    mask = info["legal_action_mask"]          # bool (4672,), AlphaZero 8x8x73 actions
    action = int(np.random.choice(np.flatnonzero(mask)))  # <- your policy here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated            # truncated = draw by max_plies
print(env.outcome)                            # Outcome(winner=..., reason=..., result=...)
print(info["observations"][fc.BLACK])         # Black's view: '?' fog, '·' visible empty
# Gym-style single agent against an opponent that sees only its own observations.
env = fc.SingleAgentEnv(fc.RandomOpponent(), agent_color=None, max_plies=300)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(obs.legal_actions()[0])
x = fc.stack_planes(info["new_observations"])    # (N, 16, 8, 8) -> torch.from_numpy(x).to("mps")
label = env.referee.true_board_planes(env.agent_color)  # belief-head target, never an input
```

Two-player loops must give player `c` only `info["observations"][c]` (and do
so after every ply); never pass the whole `info` to one player. `play_game(white,
black)` does this for two `Opponent`s.

## API

| Object | Members |
|---|---|
| `Game(fen=None, max_plies=None)` — referee | `fen()`, `start_fen()`, `turn`, `ply`, `max_plies`, `halfmove_clock`, `legal_moves()` (UCI), `legal_actions()`, `push(uci)`, `push_action(a) -> uci`, `observation(color)`, `observations() -> (white, black)`, `outcome`, `is_over()`, `result()`, `moves()`, `copy()`, `Game.from_moves(moves, fen, max_plies)`, pickling; REFEREE ONLY: `__repr__` (true board), `board()`, `piece_at(sq)`, `true_board_planes(color)` (12,8,8), `hidden_enemy_planes(color)` (6,8,8), `repetition_count()` |
| `Observation` — immutable, hashable, picklable | `observer`, `side_to_move`, `ply`, `is_my_turn`, `is_terminal`, `visible` (bool 8×8), `visible_squares()`, `is_visible(sq)`, `own_pieces()`, `visible_enemy_pieces()`, `known_piece_at(sq)`, `own_castling`, `castle_legal`, `ep_square`, `last_own_move`, `outcome`, `bitboards()`, `planes()` (float32 16×8×8), `legal_moves()`, `legal_actions()`, `legal_action_mask()` (bool 4672), `action_to_move(a, legal_only=False)`, `move_to_action(uci)`, `same_info(other)`, `to_bytes()` / `Observation.from_bytes(b)` (115 bytes), `==` |
| `Outcome` | `winner` (0/1/None), `reason` (`king_captured`, `fifty_move`, `repetition`, `no_legal_moves`, `max_plies`), `result` (`"1-0"`…), `is_draw`, `is_truncation`, `score_for(c)`, `reward_for(c)`, `to_dict()` |
| batch encoders | `stack_planes(obs_iterable, out=None)` (N,16,8,8), `stack_masks(..., out=None)` (N,4672), `encode_batch(..., planes_out=None, masks_out=None)` → both; pass reusable `out` buffers in training loops (≈1.5× faster than fresh arrays) |
| `FogChessEnv(max_plies=None, fen=None)` | `reset(seed=None, fen=None)`, `step(a) -> (obs, reward_for_mover, terminated, truncated, info)`, `to_play`, `ply`, `outcome`, `observation(c)`, `referee` |
| `SingleAgentEnv(opponent=None, agent_color=0, max_plies=None, fen=None, illegal_action="raise")` | `reset(seed=None, options=None)`, `step(a)`, `agent_color`, `legal_action_mask()`, `render()`, `referee`; info: `legal_action_mask`, `to_play`, `ply`, `agent_color`, `outcome`, `new_observations`, `illegal_action` |
| `SingleAgentGymEnv(...)` (needs gymnasium; also `gymnasium.make("fogchess/FogChess-v0")`) | obs `{"planes": Box(16,8,8), "action_mask": MultiBinary(4672)}`, `Discrete(4672)`, `action_masks()`, `info["observation"]` |
| agents | `Opponent` protocol (`reset(color, seed)`, `observe(obs)`, `act(obs) -> int`), `RandomOpponent(seed)`, `CallableOpponent(fn)`, `as_opponent(x)`, `play_game(white, black, fen=, max_plies=, seed=) -> Game` |
| `Engine(spec, seed=0, nodes=None, depth=None, time_ms=None)` — Rust engines (`engine_names()`: random, greedy, scout, guardian, bayes (E4), search (E5); `engine_help()` lists parameters; `engine_info()` → `[{name, id, summary, params: [{key, default, help}]}]`, all from the one registry `build_agent` uses) | `Opponent` protocol: `reset(color, seed=None)`, `observe(obs)`, `act(obs) -> int`; `policy(obs)` → float32 (4672,) dense, `policy_moves(obs)` → `[(uci, p)]`, `last_info()` → `{value, belief_size, notes}` or None, `name`, `spec`, `seed`, `color`, `limits` → `{nodes, depth, time_ms}`. Accepts **only** `Observation`s (a `Game` raises `TypeError`); `act`/`policy` first feed `obs` if it is new |
| `Belief(color, max_states=100000, seed=0)` — the set of true positions consistent with one player's observations (`fow-belief`) | `update(obs)` (every observation of `color`, in order; anything but an `Observation` raises `TypeError`, the other colour's `ValueError`), `marginals()` → float32 (7,8,8) in the observer's orientation: planes 0–5 P(enemy P..K on the square), 6 P(empty); `len(b)` (positions tracked), `status` (`exact` / `sampled` / `approximate`), `entropy()`, `color`, `ply` |
| `FeatureEncoder(color=None, version=None, belief_states=None)` — NN features (`docs/FEATURES.md`): v1 32 planes, **v2 (default)** 41 = v1 + belief marginals | `reset(color)`, `observe(obs)` (every observation, in order; GIL released), `planes()` float32 (C,8,8), `planes_u8()` uint8 (the stored training form), `num_planes`, `version`, `version_id`, `belief_states` (v2 belief cap, None for v1), `plane_names`, `config()` → `{version, num_planes, belief_states}`, `belief_info()` → `{len, status, entropy}` (v2), `color`, `ply` |
| `generate_games(white_specs, black_specs, games, seed=0, threads=0, max_plies=300, opening_random_plies=0, opening_random_prob=1.0, temperature=1.0, game_offset=0, nodes=None, depth=None, features_version=None, belief_states=None)` | parallel engine-vs-engine imitation data → dict of NumPy arrays (see *Training*); GIL released; one core per thread; deterministic per `(seed, game index)` |
| misc | `render_observation(obs, perspective="observer"/"rotated"/"white", unicode=False)`, `IllegalMoveError` (a `ValueError`), `NUM_PLANES` = 16, `NUM_ACTIONS` = 4672, `NUM_FEATURE_PLANES` = 41, `FEATURES_VERSION` = 2, `FEATURE_VERSIONS` = [1, 2], `FEATURE_PLANE_NAMES` (v2), `feature_plane_names(version)`, `num_feature_planes(version)`, `DEFAULT_BELIEF_STATES` = 20000, `WHITE` = 0, `BLACK` = 1, `START_FEN`, `OBS_BYTES_LEN` |

Conventions:

* Colours are ints: `WHITE = 0`, `BLACK = 1`. Square names and UCI strings
  are absolute (`"e2e4"`, castling as `"e1g1"`, promotions `"a7a8q"`).
* Board arrays are `[plane, rank, file]` from the observer's side: rank index
  0 is the observer's back rank (rows flipped vertically for Black), file 0 is
  the a-file (never mirrored). Black's king starts at `planes()[5, 0, 4]`.
* Planes: 0–5 own P,N,B,R,Q,K; 6–11 visible enemy P..K; 12 visible squares;
  13/14 own kingside/queenside castling right; 15 ones.
* Actions: AlphaZero 8×8×73 from the mover's view
  (`action = from_sq' * 73 + plane`, DESIGN.md §4); queen-plane pawn moves to
  the last rank are queen promotions.
* `Observation.legal_moves()` is a function of the observation alone. For the
  player not to move it lists the moves it *would* have; it is not emptied
  when the game ends (the env masks are).
* `SingleAgentEnv` reports every observation the learner received since the
  previous call in `info["new_observations"]`, including the one right after
  its own move — feed all of them to recurrent / belief-tracking agents.
* `max_plies` draws are truncations (`truncated=True`, `outcome.is_truncation`).

Throughput (one core, Linux x86-64 dev box, `pytest -s python/tests/test_throughput.py`):
~430k random plies/s via `Game`, ~200–270k plies/s via the envs, ~1.1M
observations/s for `planes()` + `legal_action_mask()` (single calls, or
batched into reused `out=` buffers; ~0.7M/s batched into fresh arrays).

## Play in a window (`fogchess.play`)

A desktop GUI for a human against any engine of the registry or any trained
network: fog rendering, click or drag moves, promotion picker, castling by
moving the king two squares, a move list with `?` for the opponent's moves,
captured/lost material, and after the game the true board, the full move
list and a replay of the true board next to your foggy view (←/→). Light
and dark themes. Optional assist: "show my belief" shades fogged squares by
the probability of an enemy piece (`Belief` above; only your observations
go in).

```bash
pip install pywebview                 # optional: native window (else your browser)
pip install torch                     # optional: neural-network opponents
python -m fogchess.play               # or: fogchess-play  [--browser] [--port N] [--models DIR] [--no-open]
```

On a Mac, `installer/macos/install.sh` builds and installs it as an app
(see `installer/macos/README.md`).

* Opponents: the engines come from `engine_info()` at run time (new engines
  in the registry appear automatically, with their parameters as options
  and node/depth/time limits); networks are the `*.pt` files in the models
  folder (`--models`, else `$FOGCHESS_MODELS`, else
  `~/Library/Application Support/FogOfWarChess/models` on macOS,
  `~/.local/share/fogofwarchess/models` elsewhere), then the networks
  shipped in the checkout (`models/*/best.pt`: `e5e4-imitation-v2-6x64`,
  the strongest, `starter-imitation-6x64` (see *Round 2*) and
  `seq-e5e4-imitation-arch2`, the transformer on raw observation tokens
  (`fogchess/seq/README.md`)) and its
  `runs/train/*/best.pt`, described from their `summary.json`. They are offered
  only if `torch` imports, and load lazily on `cuda`, else `mps`, else
  `cpu` (`FOGCHESS_DEVICE` overrides).
* Architecture: `fogchess/play/server.py` is a standard-library
  `ThreadingHTTPServer` on 127.0.0.1 (random port, per-run token, Host
  check, strict CSP) serving one self-contained page
  (`static/index.html`, no CDN) and a small JSON API; the opponent thinks
  in a background thread and the page long-polls `/api/state`. The window
  is pywebview when importable (closing it stops the server), else the
  default browser plus an in-page Quit button / Ctrl-C.
* No cheating for the human: `GameSession` owns the referee `Game`; while a
  game runs, responses contain only the human's own `Observation` data
  (own pieces, visible squares, visible enemy pieces, own legal moves) and
  `?` for every opponent move. The true board, the hidden pieces and the
  opponent's moves are sent only once the game is over (`reveal`,
  `/api/replay`). The opponent follows `play_game` semantics: it receives
  each of its observations, including the one right after its own move.
  `python/tests/test_play.py` checks every response against the human's
  observation and plays scripted games that differ only behind the fog to
  check that the responses are identical.

## Training (supervised imitation, Phase III)

Pipeline: Rust engines play each other (`generate_games`), every decision of
both players is recorded, and a PyTorch ResNet learns the teacher's policy,
the game result and the hidden board. Code: `python/fogchess/nn/`
(`model.py`, `data.py`, `gen_data.py`, `train.py`, `agent.py`,
`evaluate.py`). PyTorch is optional: `import fogchess` and the data tools
work without it.

**Sequence models on the raw observation stream** (`python/fogchess/seq/`,
the direction for new networks, `DESIGN.md` §9): a causal transformer
whose only input is the player's own observations as change tokens
(`fogchess.Tokenizer`), trained from compact move-list game files replayed
in Rust. Token format, model, results against the ResNets below and how to
train on a Mac: **[`python/fogchess/seq/README.md`](fogchess/seq/README.md)**.
`fogchess.nn.evaluate`, `scripts/nn_head_to_head.py` and the GUI load both
kinds of checkpoint.

**Information isolation.** The network's *inputs* are
`FeatureEncoder` planes computed from the player's own observation stream —
by the same Rust code at data-generation time and at play time (`NNAgent`
feeds `planes_u8()`, exactly what was stored). The true board appears only
as the belief-head *label*. See `docs/FEATURES.md` for the planes: v1 (32)
and v2 (41 = v1 + 9 planes of a belief tracker run on the same
observation stream; the default). Data and checkpoints record the feature
set; `NNAgent` and the GUI build the matching encoder from the checkpoint,
so v1 and v2 networks both work.

### Setup

```bash
source .venv/bin/activate
maturin develop --release                     # after any Rust change
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux, CPU only
# macOS (Apple silicon): plain `pip install torch` — the default wheel includes MPS
python -c "import torch; print(torch.backends.mps.is_available())"   # True on Apple silicon
```

### 1. Generate data

```bash
python -m fogchess.nn.gen_data --out runs/data/gg3k --games 3000 \
    --teachers guardian greedy --opening-random-plies 8 --opening-random-prob 0.5 \
    --seed 1 --shard-games 500
```

* `--teachers` (or separate `--white` / `--black` lists): per game, each
  colour's engine is drawn uniformly from its list (any `fogchess.Engine`
  spec, e.g. `guardian:temp=0.3`).
* `--opening-random-plies K --opening-random-prob P`: each of the first K
  plies is a uniformly random legal move with probability P (the teacher's
  policy is still recorded as the target; such records have `random_move=1`).
* `--temperature`: 1 samples the teacher's policy, 0 plays its arg-max.
* `--features 1|2` (default 2) and `--belief-states N` (v2 feature-belief
  cap, default 20 000): the recorded planes. v2 data contains v1: train
  either from it (`train.py --features 1|2`).
* Deterministic per `(seed, game index)`, independent of `--threads`
  (each thread plays its games, beliefs included, on one core);
  `--resume` continues an interrupted run. Throughput: ~200k decisions/s on
  4 cores with the heuristic teachers and v1 features (3000 games ≈ 152k
  decisions in 4 s); with E5/E4 teachers see *Round 2* below.

Strong teachers (E5 `search`, E4 `bayes`; their `AgentInfo.value` — the
win probability of the chosen move — is stored in `value`):

```bash
python -m fogchess.nn.gen_data --out runs/data/e5e4_v2 --games 6000 --threads 3 \
    --teachers search:worlds=16,kcworlds=256,states=30000 search:worlds=16,kcworlds=256,states=30000 \
               bayes:states=30000 \
    --opening-random-plies 8 --opening-random-prob 0.5 --seed 2026 --shard-games 200 \
    --features 2 --belief-states 20000
```

E5 teacher config: `search:worlds=16,kcworlds=256,states=30000` is 2.8×
faster than the default (27 vs 76 ms/move: 18 + 9 ms search + belief vs
58 + 18) and scored 41.2 ± 13.0% against it (40 games, −61 Elo, 95% CI
[−162, +29]) — a small strength loss for much more data; listing it twice
next to E4 makes ~2/3 of the decisions E5's.

### 2. Train

```bash
python -m fogchess.nn.train --data runs/data/gg3k --out runs/train/gg3k_6x64 \
    --blocks 6 --channels 64 --minutes 12        # time budget; cosine LR schedule on wall-clock time
# or: --steps N / --epochs E;  default model: --blocks 8 --channels 96 (~2.0M params)
```

* Device: `--device auto` picks CUDA, then Apple **MPS**, then CPU.
  Mixed precision (`--amp auto`): bf16 on CUDA (fp16 + GradScaler on older
  GPUs), fp16 on MPS (with GradScaler where supported), off on CPU; the
  choice is probed at start-up and falls back to float32. `--amp off`
  forces float32.
* Optimiser: AdamW (no decay on biases/BN), linear warm-up + cosine decay,
  gradient clipping. Train/val split by game (`--val-frac 0.05`).
* Losses: soft-target cross-entropy of the teacher's policy over the
  **legal** actions + value cross-entropy (win/draw/loss for the mover) +
  `--belief-weight` × belief cross-entropy on the **not visible** squares.
* `--value-blend λ`: value target `(1 − λ)·onehot(result) + λ·(v, 0, 1 − v)`
  with `v` the teacher's value estimate (E4/E5; records without one keep
  the result). Lower-variance targets from strong teachers; value accuracy
  is still measured against the result.
* `--features 1|2`: feature set (default: the data's). `--features 1` on v2
  data uses the first 32 planes — a v1 network on the same decisions.
* Logs (stdout and `log.jsonl`): loss components, policy KL to the
  teacher, top-1 agreement with the teacher (the net's best legal move is one
  of the teacher's best), agreement with the move played, value accuracy,
  belief accuracy on hidden squares vs the "predict empty" baseline, recall
  of hidden enemy pieces, samples/s. Outputs: `best.pt` (lowest val loss),
  `last.pt`, `summary.json`. A checkpoint holds the model config, the feature
  version / plane count, the arguments and the metrics.

macOS / MPS notes:

* Use a native arm64 Python (see *Install*); `--device mps` (or `auto`).
* The first MPS steps are slow (kernel compilation). With `--minutes`
  alone the LR schedule follows wall-clock time, so slow phases do not
  leave the run with an undecayed LR; use `--steps` / `--epochs` for
  step-reproducible schedules.
* If an op is unsupported on your torch version, run with
  `PYTORCH_ENABLE_MPS_FALLBACK=1` (falls back to CPU for that op) or
  `--amp off` (fp16 issues). Bigger batches (`--batch-size 512`–`1024`)
  use the GPU better; scale `--lr` roughly with the batch size.
* Data generation is CPU-bound Rust (all cores); generate first, then train.

### 3. Evaluate / play

```bash
python -m fogchess.nn.evaluate --checkpoint runs/train/gg3k_6x64/best.pt \
    --opponents random greedy guardian --games 200 --baseline guardian greedy \
    --out runs/eval/gg3k_6x64.json
```

Colour-balanced games through `play_game` (each side sees only its own
observations); prints W/D/L, score ± 95 % CI, Elo difference, the score
by colour and the NN's time per move. `--baseline` plays the given engines
against the same opponents for reference. `--jobs N` splits the games over
N worker processes (one torch / rayon thread each; identical results, since
every game depends only on its index and `--seed`). In code:

```python
from fogchess.nn import NNAgent
agent = NNAgent("runs/train/gg3k_6x64/best.pt", device="cpu", temperature=0.0)
game = fc.play_game(agent, fc.Engine("guardian"), max_plies=300, seed=1)
agent.value(obs)   # {'win':…, 'draw':…, 'loss':…, 'score':…}; agent.evaluate(obs)["belief"] (7,8,8)
```

### Reference smoke run

`runs/smoke.sh` (the three commands above; 4-core CPU shared with other
jobs): 3000 games / 152k decisions of guardian + greedy, 6×64 net (1.02M
parameters), 12 min → 1024 steps of 256 (1.8 epochs; ~410 samples/s
under CPU contention, ~1,600 samples/s on an idle machine). Validation
(held-out games): top-1 agreement with the teacher 0.81 (0.54 with the move
actually played; KL 0.22), value accuracy 0.65, belief accuracy on hidden
squares 0.883 vs 0.735 for "predict empty", 69 % of hidden enemy pieces
located. Arena (200 colour-balanced games each):

| | vs random | vs greedy | vs guardian |
|---|---|---|---|
| NN, T = 0 (arg-max) | 1.000 | 0.472 ± 0.068 | 0.407 ± 0.064 |
| NN, T = 1 (sampled) | 1.000 | 0.453 ± 0.069 | 0.365 ± 0.066 |
| guardian (teacher) | 1.000 | 0.652 ± 0.066 | 0.500 |
| greedy (teacher) | 1.000 | 0.500 | 0.347 ± 0.066 |

i.e. after 12 CPU minutes the net plays at about greedy level (between its
two teachers); NN move time ≈ 2 ms on CPU (batch 1).

### Round 2: E5/E4 teachers, v1 vs v2 features

`scripts/v2_experiment.sh` (4-core CPU shared with another job; at most 3
cores used). Results in `runs/v2exp/`, `runs/eval/v2exp_*.json`.

**Data** (`runs/data/e5e4_v2`): each colour's teacher drawn from
[E5, E5, E4] with E5 = `search:worlds=16,kcworlds=256,states=30000`, E4 =
`bayes:states=30000`; opening randomisation (8 plies, p = 0.5), teacher
policy sampled (T = 1), v2 planes (cap 20 000). Stopped by the time budget
after 21 of 30 shards: **4,200 games, 264,234 decisions** (64 % E5, 36 %
E4), mean 63 plies, W/B/D 2200/1823/177; 55.6 MB on disk (210 B/record).
Throughput **~86 decisions/s on 3 threads** (63–133/s per shard depending
on the load of the shared machine; ≈ 125/s uncontended): ~51 min of
generation, vs ~200k decisions/s for the heuristic teachers — the E5
search (~16–27 ms/move) dominates; the v2 feature belief adds ~17 %
(1–2 ms/ply). Inside the data, E5 scored 60.7 ± 2.2 % against E4 (1,919
mixed games). Both teachers beat guardian 200–0 (E5) and 199½–½ (E4)
(200 colour-balanced games each).

**Training**: two 6×64 networks (1.02M / 1.03M parameters) with identical
arguments — batch 256, AdamW lr 2e-3 with cosine decay, 5000 steps
(5.1 epochs), warm-up 200, `--value-blend 0.3`, `--belief-weight 0.5`,
seed 0 (same split and data order) — `--features 1` and `--features 2`,
run concurrently with one CPU thread each: **~455 samples/s each**, 47 min
per run (v2's 9 extra planes cost nothing measurable; the planes are
precomputed). Best checkpoints (lowest validation loss): v1 step 3750, v2
step 4375.

Validation (13,459 records of 210 held-out games):

| | v1 | v2 | reference |
|---|---|---|---|
| top-1 agreement with the teacher | 0.534 | **0.565** | |
| agreement with the move played | 0.454 | **0.483** | |
| policy KL to the teacher | 1.58 | **1.44** | teacher entropy 0.12 |
| value accuracy (game result) | 0.694 | 0.701 | |
| belief accuracy, hidden squares | 0.869 | **0.910** | predict empty 0.661; arg-max of the v2 input planes 0.888 |
| hidden enemy pieces located | 0.730 | **0.828** | input planes 0.783 |
| belief cross-entropy, hidden squares | 0.381 | **0.257** | input planes 0.323 |

Arena: 200 colour-balanced games per cell, arg-max play (T = 0), seed 1;
score ± 95 % CI (W/D/L); time per move on the loaded machine:

| network | vs random | vs guardian | vs bayes (E4) | vs search (E5) | ms/move |
|---|---|---|---|---|---|
| starter (`models/starter-imitation-6x64`: v1, guardian + greedy, 152k decisions) | 1.000 (200/0/0) | 0.407 ± 0.064 (70/23/107) | 0.000 (0/0/200) | 0.000 (0/0/200) | 4 |
| E5/E4 imitation, v1 | 0.998 ± 0.005 (199/1/0) | 0.770 ± 0.058 (152/4/44) | 0.135 ± 0.045 (23/8/169) | 0.055 ± 0.030 (9/4/187) | 2–3 |
| E5/E4 imitation, v2 (`models/e5e4-imitation-v2-6x64`) | **1.000** (200/0/0) | **0.912 ± 0.038** (181/3/16) | **0.412 ± 0.059** (58/49/93) | **0.120 ± 0.041** (16/16/168) | 3–17 |
| teacher E5 `search:worlds=16,kcworlds=256,states=30000` | | 1.000 (200/0/0) | | | 20 |
| teacher E4 `bayes:states=30000` | | 0.998 ± 0.005 (199/1/0) | | | 1 |

Head-to-head (`scripts/nn_head_to_head.py`, 200 games, 2 random opening
moves per side): **v2 scores 0.710 ± 0.060 against v1** (133/18/49,
+156 Elo).

* **The belief input helps, clearly**: same data, architecture and budget,
  and v2 is better on every policy and belief metric, +0.14 vs guardian,
  +0.28 vs bayes, +0.07 vs search and 71 % head-to-head. Its belief head
  even improves on the marginals it is given (0.910 vs 0.888 accuracy) by
  combining them with the board. The value head is about equal. The cost is
  play time: the feature belief is tracked during play (1–2 ms per ply on an
  idle core, more in long, uncertain games).
* **Imitating E5/E4 beats guardian**: 0.91 (v2) / 0.77 (v1) vs 0.41 for the
  starter, which imitated guardian (and greedy) itself. It is still far
  below its teachers (they score ~100 % vs guardian; the net 0.41 vs bayes
  and 0.12 vs search): one forward pass does not replace E5's search.
* Over-fitting: the held-out value loss is lowest at steps 1250–1875 and
  then rises slightly (0.61 → 0.65; train 0.50 at the end: 4,200 games are
  few for a per-game target), while the policy keeps improving to the
  end. More games, or a larger `--value-blend`, before a bigger network.

### Data format

A data directory holds `meta.json` and `shard_00000.npz`, … (`np.savez_compressed`,
one `generate_games` call each, consecutive `game_offset` ranges). Per
decision record (N per shard):

| key | dtype / shape | content |
|---|---|---|
| `planes` | uint8 (N, C, 8, 8) | `round(255 ·` FeatureEncoder planes`)` of the mover — the only network input; C = 32 (v1) or 41 (v2) |
| `legal_offsets` | int64 (N+1,) | CSR row pointers into the next two arrays |
| `legal_actions` | int16 (M,) | every legal action of the record, sorted |
| `legal_probs` | float32 (M,) | the teacher's probability of each legal action (sums to 1) |
| `action` | int16 (N,) | action actually played |
| `outcome` | int8 (N,) | final result for the mover: +1 / 0 / −1 |
| `hidden_label` | uint8 (N, 8, 8) | TRUE board (label only), observer orientation: 0 empty or own, 1–6 enemy P, N, B, R, Q, K |
| `hidden_mask` | uint64 (N,) | bit `rank*8+file` set iff that square is **not** visible (belief-loss mask) |
| `ply`, `game`, `color`, `teacher` | uint16, int64, uint8, uint8 | ply, global game index, mover, index into `meta.json` `specs` |
| `value` | float32 (N,) | teacher's `last_info().value` (NaN if none) |
| `random_move` | uint8 (N,) | 1 iff the move was an opening-randomisation move |

Per game (G): `game_index`, `game_white`, `game_black` (spec indices),
`game_result` (White's view), `game_reason` (1/2 White/Black captured the
king, 3 fifty-move, 4 repetition, 5 no legal moves, 6 max plies),
`game_plies`. `meta.json`: format version, `features_version`,
`num_planes`, `plane_names`, `belief_states` (v2 feature-belief cap),
`feature_id`, `specs`, `agent_names` (full configs), the generation
arguments, per-shard counts / sizes / timing and a summary.

Size per record in memory: ~2.3 KB with v1 (2048 B planes + 64 B label +
CSR ≈ 6 B per legal action), ~2.9 KB with v2 (2624 B planes); on disk
**~163 B (v1) / ~210 B (v2)** per record (the planes are sparse and
compress well). `fogchess.nn.data.load_data(dirs)` loads one or
more directories into memory (re-numbering games, merging spec lists);
`load_data(dirs, features_version=1)` on v2 data keeps the first 32
planes. `collate(data, idx, value_blend=0)` builds a batch with dense
`policy_target` / `legal_mask` (B, 4672), `value_target` (0 win / 1 draw /
2 loss), `value_soft` (B, 3; only with `value_blend > 0`), `belief_target`
and `belief_mask` (B, 8, 8); `FogDataset` wraps it for a
`torch.utils.data.DataLoader`.
