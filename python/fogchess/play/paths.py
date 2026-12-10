"""Where the GUI keeps its files (models, preferences, logs).

* data dir: ``$FOGCHESS_DATA_DIR``, else
  ``~/Library/Application Support/FogOfWarChess`` on macOS and
  ``$XDG_DATA_HOME/fogofwarchess`` (``~/.local/share/fogofwarchess``)
  elsewhere. The macOS installer puts the venv and the models there.
* models dir: ``--models DIR``, else ``$FOGCHESS_MODELS``, else
  ``<data dir>/models``.
* source checkout (for ``runs/train/*/best.pt``): ``$FOGCHESS_REPO``, see
  :func:`find_repo_root`.
* logs: ``~/Library/Logs/FogOfWarChess`` on macOS (the app launcher
  redirects stdout/stderr there), ``<data dir>/logs`` elsewhere.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

APP_NAME = "Fog of War Chess"
APP_DIR_MAC = "FogOfWarChess"
APP_DIR_UNIX = "fogofwarchess"


def is_macos() -> bool:
    return sys.platform == "darwin"


def data_dir() -> Path:
    env = os.environ.get("FOGCHESS_DATA_DIR")
    if env:
        return Path(env).expanduser()
    home = Path.home()
    if is_macos():
        return home / "Library" / "Application Support" / APP_DIR_MAC
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else home / ".local" / "share"
    return base / APP_DIR_UNIX


def models_dir(override: Optional[str] = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("FOGCHESS_MODELS")
    if env:
        return Path(env).expanduser()
    return data_dir() / "models"


def logs_dir() -> Path:
    if is_macos():
        return Path.home() / "Library" / "Logs" / APP_DIR_MAC
    return data_dir() / "logs"


def prefs_path() -> Path:
    return data_dir() / "prefs.json"


def _is_checkout(d: Path) -> bool:
    return (d / "Cargo.toml").is_file() and (d / "crates" / "fow-py").is_dir()


def find_repo_root() -> Optional[Path]:
    """The fogchess source checkout whose ``runs/train/*/best.pt`` the GUI
    also lists: ``$FOGCHESS_REPO`` (the installers' launchers set it to the
    checkout they were run from, so newly trained networks show up without
    reinstalling), else the checkout this package runs from (editable
    install) or the one the current directory is in; None otherwise."""
    env = os.environ.get("FOGCHESS_REPO")
    if env and _is_checkout(Path(env).expanduser()):
        return Path(env).expanduser().resolve()
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in starts:
        for d in (start, *start.parents):
            if _is_checkout(d):
                return d
    return None
