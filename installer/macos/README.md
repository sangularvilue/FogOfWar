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
| build | `maturin build --release` into a temp folder. The new wheel is imported and checked there first, and only then installed into the venv with `pip`. If anything fails before that, the installed app is left as it was. The last good wheel is kept in `wheels/`; if installing a new one fails, the installer goes back to it. |
| networks | Copies the shipped networks `models/*/best.pt` and any `runs/train/*/best.pt` (plus `summary.json`/`model.json`) to `~/Library/Application Support/FogOfWarChess/models/<run>/`. |
| app | `~/Applications/Fog of War Chess.app` holds an `Info.plist`, a launcher script and an icon. The icon is drawn by `make_icon.py`, scaled with `sips` and packed with `iconutil`. If any of that fails, the installer goes on without an icon. |
| record | `install.json` in the install folder: the checkout, the options you used and the commit that was built. The app's updater reads it (see [Updates](#updates)). |

Options: `--yes`, `--no-nn`, `--prefix DIR` (instead of
`~/Library/Application Support/FogOfWarChess`), `--app-dir DIR` (instead of
`~/Applications`), `--python PATH`, `--fresh` (recreate the venv),
`--update`, `--no-pull` (with `--update`: rebuild without pulling) and
`--dry-run` (show the commands without running them). See `--help` for
details. You can run the installer again at any time: every step that is
already done is skipped or refreshed.

## Updates

The app updates itself from the checkout you installed from (for example
`~/code/FogOfWar`). It follows the `stable` branch of that checkout's
`origin`. If you installed before the app could update itself, run
`./installer/macos/update.sh` once to get there.

**At open.** A few seconds after the window opens, the app checks for an
update in the background (`git fetch`, 15 seconds at most). The window does
not wait for it. If `origin/stable` has new commits, the app fast-forwards the
checkout and runs `installer/macos/install.sh --update --no-pull --yes` with
the options you installed with (`--prefix`, `--app-dir`, `--python`,
`--no-nn`). A banner says *Updating… you can keep playing*. The build runs at
low priority and takes a minute or two, longer when Rust code changed. When
it is done:

* If no game is in progress, the app restarts into the new version by itself.
* If a game is in progress, the banner says *Update installed* with a
  **Restart** button. Restarting ends the game. If you just keep playing,
  the new version starts the next time you open the app.

If you are offline, the panel says the app couldn't check, and the app works
as before.

**The Updates panel** (in the side panel) shows where things stand: up to
date (with the commit), update available (with the new commits), updating,
installed (restart), failed (see the log), or not updating because of local
changes. Its button is **Check now**, or **Update now** when an update is
available. The switch **Install updates automatically** is on by default.

**From Terminal:**

```bash
"$HOME/Library/Application Support/FogOfWarChess/venv/bin/fogchess-play" --update        # check, and install if there is an update
"$HOME/Library/Application Support/FogOfWarChess/venv/bin/fogchess-play" --check-update  # only check
```

These print the progress. Exit status: 0 = up to date or updated,
100 = an update is available (`--check-update`), 1 = the update failed,
3 = couldn't check (offline), 4 = not updating (local changes, another
branch, or no `install.json`), 5 = another update is running. If you
installed with `--prefix DIR`, put `FOGCHESS_DATA_DIR=DIR` in front. If the
app is open, restart it afterwards. `./installer/macos/update.sh`
(= `install.sh --update`) works as before: it asks, runs `git pull --ff-only`
on whatever branch is checked out, and rebuilds. Only one update runs at a
time. While one runs, the others stop with "busy".

**Why `stable`.** Anything pushed to the `stable` branch of your GitHub
repository gets built and run on your Mac automatically, the next time you
open the app. That is why the app follows `stable`, which only moves after
the full test suite has passed, and not `main`, which also gets unreviewed
work-in-progress snapshots.

If your checkout is on another branch (for example `main`) and has no local
changes, the first update switches it to `stable`, once
(`git switch --track origin/stable`), and says so in the log. If you switch
back to `main` later, automatic updates leave it there and the panel says so;
**Update now** switches to `stable` again. To follow another branch, set
`"update_channel": "main"` in
`~/Library/Application Support/FogOfWarChess/prefs.json`, or start the app
from Terminal with `FOGCHESS_UPDATE_CHANNEL=main`.

**Local changes are never touched.** If the checkout has changes that are
not committed, or commits of its own while `origin/stable` has moved on (the
branches diverged), the app does not update it and the panel says why.
Commit, stash or discard the changes to get updates again. Files in `runs/`
(ignored by git, for example networks you train) and `.DS_Store` files don't
count.

**If an update fails** (a build error, no network for `pip`, ...), the app
you have keeps working: nothing is replaced until the new build has been
built and checked. The panel says *Update failed — see the log*. The app does
not try the same commit again by itself; it tries again when a newer commit
arrives on `stable`. **Update now** or `--update` tries again right away.

**Logs.** `~/Library/Logs/FogOfWarChess/update.log` has the installer output
of the last update. The one before is kept as `update.log.1`.
`fogchess-play.log` in the same folder has the app's own log, including the
checks.

**Turning automatic updates off.** Turn off **Install updates
automatically** in the Updates panel. The app then doesn't check at open at
all, so it makes no network access. The button still checks and installs.
The setting is saved in `prefs.json` as `"auto_update": false`. From
Terminal, `--no-auto-update` turns updates off for one run, and
`FOGCHESS_AUTO_UPDATE=0` (or `1`) overrides the switch.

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
  The previous run's log is kept as `fogchess-play.log.1`. Updates write
  `update.log` in the same folder. You can also open these logs in
  Console.app.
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
./installer/macos/uninstall.sh --yes    # removes the app, venv, logs and update files; keeps networks + preferences
./installer/macos/uninstall.sh --yes --all   # also deletes the networks and preferences
```

The uninstaller leaves Rust alone (`rustup self uninstall` removes it), as
well as Python and the checkout with its `target/` build folder.

## How the app bundle works (for the curious)

`Fog of War Chess.app/Contents/MacOS/fogchess` is a short bash script. It
replaces itself (`exec`) with the venv's Python running `-m fogchess.play`,
so the app's process is the game itself. That command starts a small web
server on 127.0.0.1 (standard library only) and shows its page in a native
WKWebView window via pywebview. Closing the window ends the process. After an
update the app restarts by executing itself again in the same process, so a
new window opens with the new version. An update also rewrites the script;
the new one is written to a temp file and moved into place. Nothing is
code-signed. The bundle is created locally, so Gatekeeper does not quarantine
it.

On Linux, `installer/linux/install.sh` does the same steps (it shares
`installer/common.sh`) and adds a `fogchess-play` command plus a desktop menu
entry. The game then opens in the browser. See
[installer/linux/README.md](../linux/README.md).
