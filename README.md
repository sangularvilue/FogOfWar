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
  alpha-beta), and a clearly-labelled cheating oracle as a ceiling reference.

See [DESIGN.md](DESIGN.md) for the rules, contracts, roadmap and lessons from
prior work (the Obscuro paper and the obscuro-chess JS engine).

## Layout

| Crate / dir | What |
|---|---|
| `crates/fow-core` | Rules, bitboards, visibility, `Observation`, referee `Game`, NN encodings |
| `crates/fow-belief` | Belief tracker: set of positions consistent with a player's observations |
| `crates/fow-search` | Perfect-information alpha-beta with king-capture rules |
| `crates/fow-engine` | `Agent` trait, heuristic engines E0–E3, observation memory, anti-cheat harness |
| `crates/fow-agents` | E4 bayes, E5 search, search oracle, full engine registry |
| `crates/fow-arena` | `fow-arena` CLI: matches, round robins, Elo, anti-cheat, watch a game |
| `crates/fow-data` | NN feature encoder and training-data generation |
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

## Rules cross-check

```bash
cargo run --release -p fow-core --example dump_games -- --games 1000 --seed 1 --out /tmp/d.jsonl
python3 tools/reference/check_dump.py /tmp/d.jsonl
```
