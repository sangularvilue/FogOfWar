# Status and hand-off (2026-12-10)

Where the project stands, for a session that picks it up without the history
of the one that wrote this.

## Branches

| branch | what it holds |
|---|---|
| `stable` | what the installed app runs. It updates itself from `origin/stable` at start and on command (`python/fogchess/play/updater.py`). |
| `main` | everything finished, including work not yet on `stable`. |
| `wip/opponent-prior` | the opponent-model work, now merged into `main`. Kept only as a record. |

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

- **The engines' new opponent model is the default** (`prior=adapt`): a
  mixture of opponent move models whose weights the belief updates from the
  engine's own observations (`crates/fow-agents/README.md`, "Opponent model
  v2"). With it E5 beats the old E5 64.0 ± 5.9% and E6 beats the old E6
  63.2 ± 6.2%, and each of E4, E5 and E6 is significantly better against
  every old engine and the PPO network. `prior=fitted` gives the old engines
  exactly.
- Not measured yet: the new engines against each other (is E6 still better
  than E5 when both use `adapt`?).
- The PPO network `models/ppo-e5e4-v2-6x64` beat the old engines (E5 61%, E4
  about 70%) but loses to the new ones: 41.5% against E5, 33.5% against E4,
  35.8% against E6. Its edge came mostly from exploiting the old opponent
  model.
- The sequence model `models/seq-e5e4-imitation-arch2` (a transformer on raw
  observation tokens) is weaker than the ResNets at the same training budget:
  66% vs guardian, 19% vs the v2 ResNet. Its runs were limited by compute, not
  data; half the games gave the same result. Details in
  `python/fogchess/seq/README.md`.

## Open work, in order of expected value

1. **PPO against the new engines, on the Mac.** The league in
   `scripts/rl_ppo_run.sh` uses the registry defaults, so it now plays the
   `adapt` engines. Mac settings:
   `OUT=runs/train/ppo-mac THREADS=8 JOBS=8 ENVS=256 MINIBATCH=2048 LR=6e-5 MINUTES=240 scripts/rl_ppo_run.sh`
   (`DEVICE=cpu` if MPS misbehaves). Starting from the PPO network instead
   of the imitation network (`INIT=models/ppo-e5e4-v2-6x64/best.pt`) is
   worth a try. The network's belief input planes still use `fitted`, because
   it was trained with them; retraining with `adapt` planes is open.
2. **Measure the new engines against each other** (E6 vs E5, both on the new
   default), 200+ games, before calling either the strongest.
3. **The chosen move's king-capture risk is still underestimated about 2×**,
   because the search picks the moves that look safest in the belief
   (selection bias). Correcting for it is the next lever for E5's king
   losses (`crates/fow-agents/README.md`, "Not done / left to try").
4. **Train the sequence model longer on the Mac.** Suggested first run, on
   the same games:
   `python -m fogchess.seq.train --games data/games/e5e4_v2 --out runs/seq/e5e4_long --tokens 16384 --steps 6000 --amp off`
   Measure a 50-step run first; the MPS speeds in the README are estimates.
5. **PPO for the sequence model.** Act with one `Tokenizer` and one KV cache
   per environment, recompute log-probs with the full forward pass in the
   update, keep the belief loss as an auxiliary and a KL anchor to the
   imitation checkpoint. Self-play needs no E5 search, so it is the cheap
   source of the extra data this model needs.
6. Open question for the owner: the licence. Cargo metadata says MIT, but
   there is no LICENSE file.

## Data in the repository

`data/games/e5e4_v2/` holds the 4,200 engine games (E5 and E4 playing each
other) that the v2 ResNet and the sequence model were trained on, as move
lists with the teachers' sparse policies (1.8 MB). The sequence model's
loader replays them in Rust. The ResNet training data
(`runs/data/e5e4_v2`, 54 MB of feature planes) is not committed; regenerate
it with `python -m fogchess.nn.gen_data` as in `python/README.md`.
