# Status and hand-off (2026-12-10)

Where the project stands, for a session that picks it up without the history
of the one that wrote this.

## Branches

| branch | what it holds |
|---|---|
| `stable` | what the installed app runs. It updates itself from `origin/stable` at start and on command (`python/fogchess/play/updater.py`). Holds the self-updater, the PPO network and E6. |
| `main` | everything finished, including work not yet on `stable`. Now also the sequence model (`python/fogchess/seq/`). |
| `wip/opponent-prior` | work in progress: a richer opponent move model for the engines' belief (see below). Not merged. |

`stable` must only move forward. Advance it by merging `main` into it
(`git merge --no-ff main`), never by resetting or force-pushing, or installed
copies stop updating. Anything pushed to `stable` is built and run on the
user's Mac at the next start, so advance it only after the full checks below
pass on the exact commit.

## Checks before advancing `stable`

```bash
cargo test --workspace --release
cargo clippy --workspace --all-targets --release -- -D warnings
maturin develop --release
python -m pytest -q python/tests
```

For a change to any engine, also run the no-cheating check: the engine must
make the same decision in games that look the same to it but have different
hidden positions.

```bash
cargo run --release -p fow-arena -- anticheat <engine spec> --pairs 100 --seed 777
```

## Rules the project keeps

- **No cheating.** Engines and networks get only their own observations. The
  true board is used only as a training label (the belief head's targets) and
  in `oracle-search`, which is a reference, not an opponent.
- **Human games stay local.** `runs/human/chesscom_fow.jsonl` comes from a
  chess.com crawl. It and anything derived from it (including networks trained
  on it) are not committed or published. `runs/` is git-ignored.
  Rebuild it from the crawl in the opowell/obscuro-chess project with
  `scripts/convert_chesscom_crawl.py` (`docs/HUMAN_GAMES.md`). Treat that
  project as data only; don't run its code.
- **Change a default only on evidence.** A new engine setting becomes the
  default only if it wins significantly overall and is not significantly
  worse against any one of E4, E5, E6 and the PPO network.

## Strongest players (details in `README.md`)

- E6 `issearch` beats E5 `search` 55.8 ± 4.9% (400 games). It is not better
  than E5 against E4.
- The PPO network `models/ppo-e5e4-v2-6x64` beats E5 61.0 ± 6.6% (57.0 ± 9.6%
  on other seeds) and E4 about 70%.
- The sequence model `models/seq-e5e4-imitation-arch2` (a transformer on raw
  observation tokens) is weaker than the ResNets at the same training budget:
  66% vs guardian, 19% vs the v2 ResNet. Its runs were limited by compute, not
  data; half the games gave the same result. Details in
  `python/fogchess/seq/README.md`.

## Open work, in order of expected value

1. **Opponent move model (`wip/opponent-prior`).** E6's measurements showed
   the belief under-predicts the opponent moves that leave our king capturable
   by about 3×. The branch adds a richer prior (`prior=rich`), online
   adaptation from the engine's own observations (`prior=adapt`) and refitted
   weights. Every default is still `prior=fitted`. The interim results and
   what is still to measure are in `crates/fow-agents/README.md`. Finish the
   confirmation matches, apply the default rule above, then merge.
2. **Train the sequence model longer on the Mac.** Suggested first run, on
   the same games:
   `python -m fogchess.seq.train --games data/games/e5e4_v2 --out runs/seq/e5e4_long --tokens 16384 --steps 6000 --amp off`
   Measure a 50-step run first; the MPS speeds in the README are estimates.
3. **PPO for the sequence model.** Act with one `Tokenizer` and one KV cache
   per environment, recompute log-probs with the full forward pass in the
   update, keep the belief loss as an auxiliary and a KL anchor to the
   imitation checkpoint. Self-play needs no E5 search, so it is the cheap
   source of the extra data this model needs.
4. **Longer PPO run on the Mac** from the v2 network:
   `OUT=runs/train/ppo-mac THREADS=8 JOBS=8 ENVS=256 MINIBATCH=2048 LR=6e-5 MINUTES=240 scripts/rl_ppo_run.sh`
   (`DEVICE=cpu` if MPS misbehaves).
5. Open question for the owner: the licence. Cargo metadata says MIT, but
   there is no LICENSE file.

## Data in the repository

`data/games/e5e4_v2/` holds the 4,200 engine games (E5 and E4 playing each
other) that the v2 ResNet and the sequence model were trained on, as move
lists with the teachers' sparse policies (1.8 MB). The sequence model's
loader replays them in Rust. The ResNet training data
(`runs/data/e5e4_v2`, 54 MB of feature planes) is not committed; regenerate
it with `python -m fogchess.nn.gen_data` as in `python/README.md`.
