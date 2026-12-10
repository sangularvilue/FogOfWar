# fogchess

A strong, **non-cheating** Fog of War chess engine in Rust, with Python bindings
for training neural networks against it.

* Rules: chess.com Fog of War (no check; win by capturing the king; you see the
  squares your pieces can move to). Verified against an independent Python
  reference implementation on 200k+ plies with zero mismatches.
* Non-cheating by construction: engines only ever receive their own
  `Observation`s; an anti-cheat harness checks that every engine's move
  distribution is identical in games that look identical to it but differ
  behind the fog.
* Engines: E0 random, E1 greedy, E2 scout, E3 guardian (heuristics),
  E4 bayes (belief + one-ply objective), E5 search (belief + determinized
  alpha-beta), E6 issearch (E5 + observation-grouped subgames at the root),
  and a clearly-labelled cheating oracle as a ceiling reference.

See [DESIGN.md](DESIGN.md) for the rules, contracts, roadmap and lessons from
prior work (the Obscuro paper and the obscuro-chess JS engine).
[docs/STATUS.md](docs/STATUS.md) says where the work stands and what is next.

## Current strength (colour-balanced matches, 95% CIs)

| Matchup | Score |
|---|---|
| E3 guardian vs E1 greedy | 59–61% (+75 Elo) |
| E4 bayes vs guardian / greedy | 99–100% |
| E5 search vs guardian / greedy / random | 100% |
| E5 search vs E4 bayes | 73.2 ± 5.5% (+175 Elo) |
| oracle-search (CHEATS: sees the true board) vs E5 search | 99.5% |
| E5 search, re-tuned belief, vs E4 bayes | 80.0 ± 4.0% (+241 Elo) |
| E6 issearch vs E5 search | 55.8 ± 4.9% (+40 Elo, 400 games) |
| E6 issearch vs E5 search with 2× worlds (equal nodes and time per move) | 56.7 ± 4.0% (+47 Elo, 500 games) |
| E6 issearch / E5 search vs E4 bayes (default, same 200 seeds) | 74.5 ± 5.4% / 76.5 ± 5.5% |
| E6 issearch vs guardian | 99.5% (99 wins, 1 draw) |
| NN `e5e4-imitation-v2-6x64` vs guardian / E4 bayes / E5 search | 91% / 41% / 12% |
| NN v2 (belief input planes) vs NN v1 (same data, no belief planes) | 71.0 ± 6.0% (+156 Elo) |
| NN `ppo-e5e4-v2-6x64` (PPO from the v2 net, league of engines + own snapshots) vs guardian / E4 bayes / E5 search | 95% / 70.3 ± 6.0% / 61.0 ± 6.6% |
| NN `ppo-e5e4-v2-6x64` vs its imitation init | 57.5 ± 6.4% (+53 Elo) |
| NN transformer on raw observation tokens `seq-e5e4-imitation-arch2` (imitation, same games as v2) vs guardian / E4 bayes / NN v2 | 66% / 12.5% / 19% |
| E5 search with the new opponent model (`prior=adapt`, now the default) vs the old E5 / E4 / E6 / NN `ppo-e5e4-v2-6x64` | 64.0 ± 5.9% (+100 Elo) / 87.0 ± 4.3% / 60.0 ± 6.0% / 58.5 ± 5.8% (old E5 on the same seeds: — / 78.5 / 46.2 / 38.5%) |
| E4 bayes with `prior=adapt` (now the default) vs the old E4 / E5 / E6 / NN `ppo-e5e4-v2-6x64` | 56.0 ± 4.9% (+42 Elo) / 44.8 ± 5.6% / 41.5 ± 6.3% / 66.5 ± 4.0% (old E4 on the same seeds: — / 21.5 / 22.8 / 24.0%) |
| E6 issearch with `prior=adapt` (now the default) vs the old E6 / E4 / E5 / NN `ppo-e5e4-v2-6x64` | 63.2 ± 6.2% (+94 Elo) / 88.0 ± 4.1% / 64.8 ± 5.9% / 64.2 ± 6.4% (old E6 on the same seeds: — / 77.2 / 53.8 / 32.5%) |

Every row above the last three was measured with the earlier default
opponent model, `prior=fitted`. Each of the last three is 200 games per
match on fresh seeds.

E5 leaves its king capturable on ~0–0.5% of moves (guardian ~4%). The
re-tuned belief keeps the true position in P on 72% of E5's decisions against
E4 (was 60%) and 81% in E5 self-play (was 77%), but that gain is not
significant in strength (head-to-head with the old settings: 48.0 ± 5.6%).

E6 `issearch` adds search over the information set at the root. For E5's
best moves it solves the subgame in which our next move may depend only on
what we will actually observe (no strategy fusion at that move). That beats
E5 head-to-head, also at equal compute, and is level with it against E4.
A softer subgame opponent (`solver=cfr,soft=0.3`) beat E5 by +57 Elo but lost
17 points against E4: it is an exploit of E5, not strength.

The referee-side diagnosis also shows that the belief under-predicts king
losses 2–3×. Choosing a riskier move than necessary explains only ~1/6 of
them, so the opponent model is the next lever.

The opponent model was the lever. It was refit on engine, network and
human games, with richer features. It is now a mixture whose weights
the belief updates from our own observations (`prior=adapt`, see
[the fow-agents README](crates/fow-agents/README.md#opponent-model-v2-examplesprior_labrs-refit-rich-features-online-mixture)).
- The true position stays in P on 99% of decisions instead of 82%.
- Against the old E5, E5 and E6 leave their king capturable about half
  as often (12 vs 22 and 11 vs 23 events in 40 diagnosis games each).
- E4, E5 and E6 with it are each significantly stronger against each of
  the old E4, E5, E6 and the PPO network. It is now their default.
- The network's edge over the engines mostly came from exploiting their old
  opponent model.
- Part of the gain is specific to these opponents: the mixture has
  components fitted on games of the old E4, E5, E6 and the PPO network (on
  other seeds than the confirmation matches). Against an opponent it has no
  games of, the pooled, engine and human components are what it has.

See [crates/fow-agents/README.md](crates/fow-agents/README.md) for every
sweep (depth, worlds, prior, belief size, E6 variants) and the loss
diagnosis, and [python/README.md](python/README.md) for the network
experiments.

The PPO network was the first network to beat E5 (with the old opponent
model, `prior=fitted`). A re-check on other game seeds (100 games each) gave
71.5 ± 8.3% against that E4 and 57.0 ± 9.6% against that E5. Against the new
defaults it loses: 33.5% against E4, 41.5% against E5 and 35.8% against E6
(200 games each). Much of its gain is against the engines it trained with: head-to-head
against its imitation init it scores only 57.5%. It comes from one 150-minute
run on about 1.5 CPU cores, so it is a first data point, not a ceiling.

## Layout

| Crate / dir | What |
|---|---|
| `crates/fow-core` | Rules, bitboards, visibility, `Observation`, referee `Game`, NN encodings |
| `crates/fow-belief` | Belief tracker: set of positions consistent with a player's observations |
| `crates/fow-search` | Perfect-information alpha-beta with king-capture rules |
| `crates/fow-engine` | `Agent` trait, heuristic engines E0–E3, observation memory, anti-cheat harness |
| `crates/fow-agents` | E4 bayes, E5 search, E6 issearch, search oracle, full engine registry |
| `crates/fow-arena` | `fow-arena` CLI: matches, round robins, Elo, anti-cheat, watch a game |
| `crates/fow-data` | NN feature encoder (v1; v2 = v1 + belief-marginal planes) and training-data generation |
| `crates/fow-rl` | Batched RL environment `VecEnv` (engine / external opponents, per-seat encoders: planes or raw observation streams) |
| `crates/fow-py` + `python/fogchess` | Python package (PyO3/maturin): referee, observations, envs, engines, PyTorch training |
| `tools/reference` | Independent Python rules implementation + dump checker |

## Quick start

```bash
cargo test --workspace --release
cargo run --release -p fow-arena -- list
cargo run --release -p fow-arena -- play guardian greedy --seed 1
cargo run --release -p fow-arena -- roundrobin random greedy scout guardian --games 400
cargo run --release -p fow-arena -- anticheat all --pairs 300
```

Python (Linux or macOS):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin numpy pytest gymnasium
maturin develop --release
pytest python/tests
```

See [python/README.md](python/README.md) for the Python API and training.

## Play it (desktop app)

A GUI to play Fog of War against any engine or trained network. While the
game runs you see only what your pieces see; after it ends you get the true
board and a side-by-side replay.

```bash
./installer/macos/install.sh            # macOS: builds and installs ~/Applications/Fog of War Chess.app
./installer/linux/install.sh            # Linux: fogchess-play command + menu entry (opens in the browser)
python -m fogchess.play                 # or, from a dev venv (pip install pywebview for a window)
```

See [installer/macos/README.md](installer/macos/README.md) and the *Play*
section of [python/README.md](python/README.md).

| | |
|---|---|
| ![Start as White](docs/screenshots/01-start-white.png) | ![Mid-game fog](docs/screenshots/02-midgame-fog.png) |
| ![Game over: the fog lifts](docs/screenshots/04-game-over.png) | ![Replay: true board and your view](docs/screenshots/05-replay.png) |

## Rules cross-check

```bash
cargo run --release -p fow-core --example dump_games -- --games 1000 --seed 1 --out /tmp/d.jsonl
python3 tools/reference/check_dump.py /tmp/d.jsonl
```

Real games: `scripts/convert_chesscom_crawl.py` replays a crawl of chess.com
Fog of War games through the referee (see [docs/HUMAN_GAMES.md](docs/HUMAN_GAMES.md)).
On 3,154 games by top players (184,723 moves) every move resolved to exactly
one legal move, and all 1,952 games that ended by king capture ended on the same
move with the same result.
