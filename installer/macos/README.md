# Fog of War Chess on macOS

This builds the game from your checkout and installs it as
**~/Applications/Fog of War Chess.app**. You can then play Fog of War chess
against the fogchess engines and against trained neural networks. It runs on
Apple silicon (the networks use the GPU through Metal/MPS) and on Intel Macs.

## Install

```bash
cd fogchess
./installer/macos/install.sh
```

The installer asks before it installs Rust. To accept every default without
being asked, run `./installer/macos/install.sh --yes`. The first build takes a
few minutes. PyTorch is about 1 GB on disk; to leave it out, add `--no-nn`.
You then play against the engines only.

Then start the app from Launchpad, from Finder, or with:

```bash
open ~/Applications/"Fog of War Chess.app"
```

What it needs and does:

| Step | Details |
|---|---|
| Xcode Command Line Tools | If they are missing, the installer stops and asks you to run `xcode-select --install`. Run the installer again afterwards. |
| Rust | Uses `cargo` if you have it (it also reads `~/.cargo/env`). If not, it offers to install Rust with the official rustup installer (`--profile minimal`). |
| Python ≥ 3.9 | Checks these in order: Homebrew (`/opt/homebrew`, `/usr/local`), python.org, `python3` on your PATH, and Apple's `/usr/bin/python3` (3.9). On Apple silicon, a Python built for Intel (Rosetta) is skipped. Use `--python PATH` to choose one yourself. Python 3.10 or newer is better, because recent PyTorch versions need it. |
| venv | `~/Library/Application Support/FogOfWarChess/venv`, with maturin, NumPy, pywebview (the native window) and PyTorch. |
| build | `maturin build --release`, then `pip install` of the wheel into the venv. |
| networks | Copies the shipped networks `models/*/best.pt` and any `runs/train/*/best.pt` (plus `summary.json`/`model.json`) to `~/Library/Application Support/FogOfWarChess/models/<run>/`. |
| app | `~/Applications/Fog of War Chess.app` holds an `Info.plist`, a launcher script and an icon. The icon is drawn by `make_icon.py`, scaled with `sips` and packed with `iconutil`. If any of that fails, the installer goes on without an icon. |

Options: `--yes`, `--no-nn`, `--prefix DIR` (instead of
`~/Library/Application Support/FogOfWarChess`), `--app-dir DIR` (instead of
`~/Applications`), `--python PATH`, `--fresh` (recreate the venv),
`--update`, and `--dry-run` (show the commands without running them). See
`--help` for details. You can run the installer again at any time: every step
that is already done is skipped or refreshed.

## Update

```bash
./installer/macos/update.sh          # = install.sh --update
```

This asks before it runs `git pull --ff-only`. It then rebuilds the engine,
reinstalls the package, copies new networks and rewrites the app bundle.
Your preferences and networks are kept.

**Which branch to follow.** `main` also receives unreviewed work-in-progress
snapshots while development is going on, so an update from `main` can pull in
half-finished code. The `stable` branch only moves after the full test suite
has passed. Switch your checkout to it once:

```bash
git -C ~/code/FogOfWar fetch origin && git -C ~/code/FogOfWar switch --track origin/stable
```

From then on `update.sh` pulls `stable`.

## Networks

Every `*.pt` checkpoint in the models folder (and in sub-folders one level
down) appears under **Neural networks** in the opponent list. To add one,
put it in a folder of its own:

```
~/Library/Application Support/FogOfWarChess/models/my-net/best.pt
~/Library/Application Support/FogOfWarChess/models/my-net/summary.json   (optional: description)
```

The app also lists `runs/train/*/best.pt` from the checkout you installed
from. So networks you train there show up without reinstalling. Networks
only appear when PyTorch is installed. They run on `mps`, and fall back to
the CPU if that fails. To force a device, set `FOGCHESS_DEVICE=cpu`.

## Logs and troubleshooting

* Each run writes its log to `~/Library/Logs/FogOfWarChess/fogchess-play.log`.
  The previous run's log is kept as `fogchess-play.log.1`. You can also open
  these logs in Console.app.
* To see the output directly, run the app from Terminal:
  `"$HOME/Library/Application Support/FogOfWarChess/venv/bin/fogchess-play"`.
  Add `--browser` to use Safari or your default browser instead of the
  window, or `-v` for debug logging.
* If the window does not open (pywebview problem), the app falls back to your
  default browser. In that case, use the in-page **Quit** button to stop it.
* If the build fails with a Rust error, run `rustup update` and then run
  `install.sh` again.
* If the venv is broken, for example after Homebrew upgraded Python, the
  installer notices and recreates it. To force that, run
  `install.sh --fresh`.

## Uninstall

```bash
./installer/macos/uninstall.sh          # asks first
./installer/macos/uninstall.sh --yes    # removes the app, venv and logs; keeps networks + preferences
./installer/macos/uninstall.sh --yes --all   # also deletes the networks and preferences
```

The uninstaller leaves Rust alone (`rustup self uninstall` removes it), as
well as Python and the checkout with its `target/` build folder.

## How the app bundle works (for the curious)

`Fog of War Chess.app/Contents/MacOS/fogchess` is a short bash script that
runs `exec` on the venv's Python with `-m fogchess.play`. That command
starts a small web server on 127.0.0.1 (standard library only) and shows its
page in a native WKWebView window via pywebview. Closing the window ends the
process. Nothing is code-signed. The bundle is created locally, so Gatekeeper
does not quarantine it.

On Linux, `installer/linux/install.sh` does the same steps (it shares
`installer/common.sh`) and adds a `fogchess-play` command plus a desktop menu
entry. The game then opens in the browser.
