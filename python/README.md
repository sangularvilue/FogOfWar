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
| misc | `render_observation(obs, perspective="observer"/"rotated"/"white", unicode=False)`, `IllegalMoveError` (a `ValueError`), `NUM_PLANES` = 16, `NUM_ACTIONS` = 4672, `WHITE` = 0, `BLACK` = 1, `START_FEN`, `OBS_BYTES_LEN` |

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
