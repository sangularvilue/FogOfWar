"""Shared helpers for the fogchess Python tests."""

from __future__ import annotations

import random
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pytest

import fogchess as fc

PIECE_ORDER = "pnbrqk"
FENS = [
    fc.START_FEN,
    # Kiwipete (castling, e.p. and promotion tactics).
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    # Promotions for both sides.
    "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
    # En passant available for White.
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
]


def parse_fen_board(fen: str) -> Dict[str, str]:
    """Independent FEN placement parser: {square: letter}."""
    placement = fen.split()[0]
    out: Dict[str, str] = {}
    for i, row in enumerate(placement.split("/")):
        rank = 8 - i
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                out[f"{'abcdefgh'[f]}{rank}"] = ch
                f += 1
    return out


def oriented(square: str, color: int) -> Tuple[int, int]:
    """(row, col) of an absolute square in `color`'s array orientation."""
    f = "abcdefgh".index(square[0])
    r = int(square[1]) - 1
    return (7 - r if color == fc.BLACK else r), f


def random_games(
    n: int, seed: int, max_plies: int | None = None, fens: List[str] = FENS
) -> Iterator[fc.Game]:
    """Yields the Game after every ply of `n` random games (incl. the start)."""
    rng = random.Random(seed)
    for i in range(n):
        g = fc.Game(fens[i % len(fens)], max_plies)
        yield g
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
            yield g


def piece_color(letter: str) -> int:
    return fc.WHITE if letter.isupper() else fc.BLACK


@pytest.fixture
def rng() -> random.Random:
    return random.Random(12345)


def assert_mask_matches(obs: fc.Observation) -> None:
    mask = obs.legal_action_mask()
    assert mask.shape == (fc.NUM_ACTIONS,) and mask.dtype == np.bool_
    moves = obs.legal_moves()
    assert int(mask.sum()) == len(moves) == len(set(moves))
    decoded = {obs.action_to_move(int(a)) for a in np.flatnonzero(mask)}
    assert decoded == set(moves)
    assert list(np.flatnonzero(mask)) == obs.legal_actions()


def _obs_after(g: fc.Game, action: int, color: int) -> fc.Observation:
    h = g.copy()
    h.push_action(action)
    return h.observation(color)


def _hidden_key(g: fc.Game) -> str:
    # Placement, side to move, castling rights, e.p. (move counters ignored).
    return " ".join(g.fen().split()[:4])


def equivalent_pairs(
    n: int, seed: int, tested: int = fc.WHITE, max_plies: int = 100, branch_window: int = 16
) -> Iterator[Tuple[List[fc.Observation], List[fc.Observation], List[bool]]]:
    """Yields ``(stream_a, stream_b, hidden_differs)`` for ``n`` pairs of
    referee games A and B whose observation streams for ``tested`` are
    identical while their true positions differ (Python mirror of the Rust
    anti-cheat harness): from a random ply on, B answers an opponent move of
    A with a *different* opponent move that gives ``tested`` exactly the
    same observation; afterwards B keeps playing observation-equivalent
    moves. Pairs end at game over, when no equivalent move exists, or when
    ``tested``'s own move reveals the difference. ``hidden_differs[i]`` says
    whether the true positions differed at observation ``i``.
    """
    rng = random.Random(seed)
    for _ in range(n):
        ga, gb = fc.Game(max_plies=max_plies), fc.Game(max_plies=max_plies)
        sa, sb, diff = [ga.observation(tested)], [gb.observation(tested)], [False]
        branch_at = rng.randrange(branch_window)
        diverged = False
        while not ga.is_over() and not gb.is_over():
            a = rng.choice(ga.legal_actions())
            if ga.turn == tested:
                b = a  # identical observations => identical legal actions
            else:
                target = _obs_after(ga, a, tested)
                eq = [x for x in gb.legal_actions() if _obs_after(gb, x, tested) == target]
                if not eq:
                    break
                alts = [x for x in eq if x != a]
                if not diverged and ga.ply >= branch_at and alts:
                    b, diverged = rng.choice(alts), True
                else:
                    b = a if a in eq else rng.choice(eq)
            ga.push_action(a)
            gb.push_action(b)
            oa, ob = ga.observation(tested), gb.observation(tested)
            if oa != ob:
                break
            sa.append(oa)
            sb.append(ob)
            diff.append(_hidden_key(ga) != _hidden_key(gb))
        yield sa, sb, diff


# --------------------------------------------------------------------------
# Self-update tests (fogchess.play.updater): git repositories + fake installer
# --------------------------------------------------------------------------

FAKE_INSTALLER = r'''
"""Stands in for installer/*/install.sh: records how it was called, prints a
few lines, and exits with the code in ./exit_code (default 0). Like the real
installer it records the commit it built in <prefix>/install.json, unless
./no_record exists."""
import fcntl, json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
prefix = os.environ["FAKE_PREFIX"]
lock_held = False
fd = os.open(os.path.join(prefix, "update.lock"), os.O_RDWR | os.O_CREAT)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(fd, fcntl.LOCK_UN)
except OSError:
    lock_held = True
os.close(fd)
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
call = {"argv": sys.argv[1:], "cwd": os.getcwd(), "head": head, "lock_held": lock_held,
        "app": open("app.txt").read(), "stdin_tty": os.isatty(0),
        "locked_env": os.environ.get("FOGCHESS_UPDATE_LOCKED")}
with open(os.path.join(here, "calls.jsonl"), "a") as f:
    f.write(json.dumps(call) + "\n")
print("==> Building the engine (fake)")
print("==> Installing fogchess (fake)", flush=True)
code = int(open(os.path.join(here, "exit_code")).read()) if os.path.exists(os.path.join(here, "exit_code")) else 0
if code == 0 and not os.path.exists(os.path.join(here, "no_record")):
    path = os.path.join(prefix, "install.json")
    rec = json.load(open(path)) if os.path.exists(path) else {}
    rec["commit"] = head
    json.dump(rec, open(path, "w"))
if code:
    print("error: the build failed (fake)", file=sys.stderr)
sys.exit(code)
'''


def git(cwd, *args: str) -> str:
    import subprocess

    p = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout.strip()


class UpdateWorld:
    """``origin.git`` (bare, branches ``main`` and ``stable``), ``dev`` (a
    clone that pushes new commits) and ``checkout`` (the user's clone the app
    was installed from, on ``stable``), plus a prefix with ``install.json``
    and a fake installer (see FAKE_INSTALLER)."""

    def __init__(self, tmp, branch: str = "stable"):
        import json
        import sys

        self.tmp = tmp
        self.origin = tmp / "origin.git"
        self.dev = tmp / "dev"
        self.checkout = tmp / "checkout"
        self.prefix = tmp / "prefix"
        self.logs = tmp / "logs"
        self.fake_dir = tmp / "fake"
        self.prefix.mkdir()
        self.fake_dir.mkdir()
        self.dev.mkdir()
        git(self.dev, "init", "-q", "-b", "main")
        (self.dev / ".gitignore").write_text("/runs/\n__pycache__/\n")
        (self.dev / "app.txt").write_text("v1\n")
        git(self.dev, "add", "-A")
        git(self.dev, "commit", "-q", "-m", "Initial version")
        git(self.dev, "branch", "stable")
        git(tmp, "init", "-q", "--bare", str(self.origin))
        git(self.dev, "remote", "add", "origin", str(self.origin))
        git(self.dev, "push", "-q", "origin", "main", "stable")
        git(tmp, "clone", "-q", "--branch", branch, str(self.origin), str(self.checkout))
        self.fake = self.fake_dir / "install.py"
        self.fake.write_text(FAKE_INSTALLER)
        self.installer = [sys.executable, str(self.fake)]
        self.record_args = ["--prefix", str(self.prefix), "--app-dir", str(tmp / "Apps"), "--no-nn"]
        self.write_record(commit=self.head())

    def write_record(self, **extra):
        import json

        rec = {"schema": 1, "platform": "linux", "repo": str(self.checkout), "args": self.record_args}
        rec.update(extra)
        (self.prefix / "install.json").write_text(json.dumps(rec))

    def head(self, ref: str = "HEAD") -> str:
        return git(self.checkout, "rev-parse", ref)

    def branch(self) -> str:
        return git(self.checkout, "branch", "--show-current")

    def push(self, branch: str = "stable", text: str = "v2\n", message: str = "Version 2") -> str:
        """Commits app.txt = text on ``branch`` in dev and pushes it."""
        git(self.dev, "switch", "-q", branch)
        git(self.dev, "pull", "-q", "--ff-only", "origin", branch)
        (self.dev / "app.txt").write_text(text)
        git(self.dev, "commit", "-q", "-am", message)
        git(self.dev, "push", "-q", "origin", branch)
        return git(self.dev, "rev-parse", "HEAD")

    def calls(self):
        import json

        f = self.fake_dir / "calls.jsonl"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []

    def fail_next(self, code: int = 1) -> None:
        (self.fake_dir / "exit_code").write_text(str(code))

    def succeed_next(self) -> None:
        (self.fake_dir / "exit_code").unlink(missing_ok=True)

    def updater(self, **kw):
        from fogchess.play.updater import Updater

        kw.setdefault("installer", self.installer)
        kw.setdefault("log_dir", self.logs)
        return Updater(self.checkout, self.prefix, **kw)


@pytest.fixture
def git_isolated(tmp_path, monkeypatch):
    """git that ignores the user's configuration (identity, signing, ...)."""
    import shutil

    if shutil.which("git") is None:
        pytest.skip("needs git")
    cfg = tmp_path / "gitconfig"
    cfg.write_text(
        "[user]\n\tname = Fog Test\n\temail = fog@example.invalid\n"
        "[init]\n\tdefaultBranch = main\n[advice]\n\tdetachedHead = false\n[commit]\n\tgpgsign = false\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k in (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_SSH_COMMAND",
        "FOGCHESS_REPO", "FOGCHESS_UPDATE_CHANNEL", "FOGCHESS_AUTO_UPDATE", "FOGCHESS_UPDATE_INSTALLER", "FOGCHESS_LAUNCHER",
    ):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def update_world(tmp_path, git_isolated, monkeypatch):
    world = UpdateWorld(tmp_path)
    monkeypatch.setenv("FAKE_PREFIX", str(world.prefix))
    return world
