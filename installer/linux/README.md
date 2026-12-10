# Fog of War Chess on Linux

This builds the game from your checkout and installs a `fogchess-play`
command plus a desktop menu entry. The game opens in your web browser (or in
a native window with `--webview`).

## Install

```bash
cd fogchess
./installer/linux/install.sh          # add --yes to accept every default
```

It needs Rust (`cargo`) and Python 3.9 or newer. It creates a venv in
`~/.local/share/fogofwarchess/venv`, builds the engine with
`maturin build --release`, checks the new build, and only then installs it
into the venv. It copies the networks to `~/.local/share/fogofwarchess/models/`
and writes `~/.local/bin/fogchess-play` and `install.json` (the checkout, the
options you used and the commit that was built). Options: `--yes`,
`--no-nn` (no PyTorch), `--webview`, `--prefix DIR`, `--bin-dir DIR`,
`--no-desktop`, `--python PATH`, `--update`, `--no-pull`, `--fresh`,
`--dry-run`. See `--help`.

## Updates

The app updates itself from the checkout you installed from. It follows the
`stable` branch of that checkout's `origin`. This works as on macOS (see
[the macOS README](../macos/README.md#updates) for details):

* **At open**, a few seconds after start, the app checks in the background
  (`git fetch`, 15 seconds at most). If `origin/stable` has new commits, it
  fast-forwards the checkout and runs
  `installer/linux/install.sh --update --no-pull --yes` with the options you
  installed with. A banner says *Updating… you can keep playing*. When it is
  done and no game is in progress, the app restarts and the browser tab
  reloads by itself. If a game is in progress, a **Restart** button appears.
  Offline: the panel says the app couldn't check, and the app works as
  before.
* **The Updates panel** in the side panel shows the state and has a
  **Check now** / **Update now** button and the switch **Install updates
  automatically** (on by default).
* **From a terminal:** `fogchess-play --update` checks and installs;
  `fogchess-play --check-update` only checks. Exit status: 0 up to date or
  updated, 100 update available (`--check-update`), 1 failed, 3 couldn't
  check, 4 not updating (local changes, another branch), 5 another update is
  running. `./installer/linux/install.sh --update` also still works.
* **Why `stable`:** anything pushed to the `stable` branch of your GitHub
  repository gets built and run on your computer automatically. That is why
  the app follows `stable`, which only moves after the full test suite has
  passed, and not `main`. A clean checkout on another branch is switched to
  `stable` once (`git switch --track origin/stable`). To follow another
  branch, set `"update_channel": "main"` in
  `~/.local/share/fogofwarchess/prefs.json` or `FOGCHESS_UPDATE_CHANNEL=main`.
* **Local changes are never touched:** with uncommitted changes, or with
  local commits while `origin/stable` moved on, the app does not update and
  says why. `runs/` (ignored by git) doesn't count.
* **If an update fails**, the installed app keeps working: nothing is
  replaced before the new build has been built and checked. The app does
  not retry the same commit by itself; **Update now** or `--update` does.
* **Logs:** `~/.local/share/fogofwarchess/logs/update.log` (the previous one
  is `update.log.1`). The app's own messages go to the terminal it was
  started from.
* **Turning automatic updates off:** turn off the switch in the Updates
  panel (saved as `"auto_update": false` in `prefs.json`). The app then
  doesn't check at open at all. `fogchess-play --no-auto-update` turns
  updates off for one run, and `FOGCHESS_AUTO_UPDATE=0` (or `1`) overrides
  the switch.

The `fogchess-play` command runs the app in a loop: when the app exits with
code 75 after an update, it starts it again.

## Uninstall

```bash
./installer/linux/uninstall.sh          # asks first; keeps networks + preferences unless --all
```
