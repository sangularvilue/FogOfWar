"""Self-update for the installed app: follow a branch of the checkout it was
installed from, rebuild it with the platform installer, restart.

The installers (``installer/macos/install.sh``, ``installer/linux/install.sh``)
record in ``<prefix>/install.json`` the checkout they ran from, the options
they were given and the commit they built. Their launchers export
``FOGCHESS_REPO`` (that checkout). The Linux launcher also exports
``FOGCHESS_LAUNCHER=1`` and runs the app in a loop that starts it again when
it exits with :data:`RESTART_EXIT_CODE`; the macOS launcher execs Python (one
process, one Dock icon), and the app then executes itself again
(``fogchess.play.app``).

* **Channel**: the remote branch to follow, ``origin/stable`` unless the
  preference ``update_channel`` or ``$FOGCHESS_UPDATE_CHANNEL`` names another.
  (``main`` also receives unreviewed work-in-progress snapshots; ``stable``
  only moves after the tests passed.) A clean checkout on another branch is
  switched to the channel's branch, once: ``git switch --track origin/stable``
  (``git switch stable`` if that branch exists).
* **Check** (:meth:`Updater.check`): ``git fetch`` of the channel (15 s
  timeout, never asks for credentials), then the commit the app was built from
  is compared with ``origin/<channel>``. Offline or on an error the result is
  "couldn't check" and the app keeps working.
* **Install** (:meth:`Updater.install`): under a lock file in the prefix,
  fast-forward the checkout, then run
  ``install.sh --update --no-pull --yes <options used at install time>`` and
  stream its output to the log (``<logs>/update.log`` and the app's log). The
  installer builds and tests the new wheel before it replaces anything, so a
  failed update leaves the old installation working. A commit whose install
  failed is not retried automatically (the manual button and ``--update``
  retry it).
* The checkout is never touched when it has local changes (git-ignored files,
  such as the training outputs in ``runs/``, don't count), when its branch has
  diverged from the channel, or when it is not on a branch: the status says
  why instead.

:class:`UpdateManager` runs all this in a background thread for the GUI
(``/api/update*``); :func:`cli_main` is ``fogchess-play --update`` and
``fogchess-play --check-update``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

from . import paths

try:
    import fcntl
except ImportError:  # pragma: no cover - not POSIX (the app only supports macOS and Linux)
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger("fogchess.play.update")

RESTART_EXIT_CODE = 75  # EX_TEMPFAIL: the launchers start the app again when it exits with this
DEFAULT_CHANNEL = "stable"
REMOTE = "origin"
FETCH_TIMEOUT = 15.0
GIT_TIMEOUT = 60.0
INSTALL_TIMEOUT = 2 * 3600.0  # a first PyTorch download can take a while
MAX_COMMITS = 20
LOCK_WAIT = 1.0  # install() waits this long for the lock (is_locked() takes it briefly)

INSTALL_JSON = "install.json"  # written by the installers
STATE_JSON = "update-state.json"  # the updater's memory: last failure, branch switch
LOCK_NAME = "update.lock"
LOG_NAME = "update.log"
HANDOFF_NAME = "restart.json"

#: Untracked files that never count as local changes (Finder litter).
IGNORED_UNTRACKED = {".DS_Store"}

ENV_REPO = "FOGCHESS_REPO"
ENV_CHANNEL = "FOGCHESS_UPDATE_CHANNEL"
ENV_AUTO = "FOGCHESS_AUTO_UPDATE"
ENV_INSTALLER = "FOGCHESS_UPDATE_INSTALLER"  # replaces the installer command (tests)
ENV_LAUNCHER = "FOGCHESS_LAUNCHER"

# Exit codes of `fogchess-play --update` and `fogchess-play --check-update`.
EXIT_OK = 0  # up to date, or updated
EXIT_FAILED = 1  # the update was tried and failed (see the log)
EXIT_CANNOT_CHECK = 3  # offline, or git failed
EXIT_NOT_UPDATING = 4  # local changes, diverged, not on a branch, or updates not set up
EXIT_BUSY = 5  # another update is running
EXIT_AVAILABLE = 100  # --check-update: an update is available (like `yum check-update`)

# States. The first group comes from Updater.check, the second from installs
# and the UpdateManager.
UNAVAILABLE = "unavailable"
UP_TO_DATE = "up_to_date"
AVAILABLE = "available"
LOCAL_CHANGES = "local_changes"
DIVERGED = "diverged"
OTHER_BRANCH = "other_branch"
ERROR = "error"
IDLE = "idle"
CHECKING = "checking"
UPDATING = "updating"
INSTALLED = "installed"
FAILED = "failed"
BUSY = "busy"
RESTARTING = "restarting"

_CHANNEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
_SHA_RE = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")


class GitError(Exception):
    """A git command failed (the message is git's last line of output)."""


def valid_channel(name: Any) -> bool:
    """True for a plain branch name (no option-like or odd ref syntax)."""
    return (
        isinstance(name, str)
        and _CHANNEL_RE.fullmatch(name) is not None
        and ".." not in name
        and "//" not in name
        and "/." not in name
        and not name.endswith((".", "/", ".lock"))
    )


def short(sha: Optional[str]) -> Optional[str]:
    return sha[:7] if sha else None


def tilde(path: Any) -> str:
    """A path for people: the home folder as ~."""
    s, home = str(path), str(Path.home())
    return "~" + s[len(home):] if home not in ("", "/") and (s == home or s.startswith(home + os.sep)) else s


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# --------------------------------------------------------------------------
# Settings and files
# --------------------------------------------------------------------------


def load_prefs_file(path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        data = json.loads((path or paths.prefs_path()).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def channel_setting(prefs: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """(channel, where it came from: "env", "prefs" or "default")."""
    env = os.environ.get(ENV_CHANNEL, "").strip()
    if env:
        if valid_channel(env):
            return env, "env"
        log.warning("ignoring %s=%r: not a branch name", ENV_CHANNEL, env)
    pref = (prefs or {}).get("update_channel")
    if isinstance(pref, str) and pref.strip():
        if valid_channel(pref.strip()):
            return pref.strip(), "prefs"
        log.warning("ignoring the preference update_channel=%r: not a branch name", pref)
    return DEFAULT_CHANNEL, "default"


def auto_setting(prefs: Optional[Dict[str, Any]] = None) -> Tuple[bool, bool]:
    """(install updates automatically?, forced by ``$FOGCHESS_AUTO_UPDATE``?).
    On by default."""
    env = os.environ.get(ENV_AUTO, "").strip().lower()
    if env in ("0", "no", "off", "false"):
        return False, True
    if env in ("1", "yes", "on", "true"):
        return True, True
    value = (prefs or {}).get("auto_update", True)
    return (value if isinstance(value, bool) else True), False


def read_install_record(prefix: Path) -> Dict[str, Any]:
    """``<prefix>/install.json`` as written by the installers ({} if none)."""
    try:
        data = json.loads((Path(prefix) / INSTALL_JSON).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: Dict[str, Any], mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def is_installed_app(prefix: Optional[Path] = None) -> bool:
    """True when this Python is the venv the installer made in ``prefix``."""
    venv = Path(prefix or paths.data_dir()) / "venv"
    try:
        return Path(sys.prefix).resolve() == venv.resolve()
    except OSError:
        return False


# -- restart hand-off: the restarted app reuses the port and token, so a
# browser tab that is still open reconnects instead of a new one opening.


def save_restart_handoff(path: Path, port: int, token: str, browser_page: bool) -> None:
    try:
        _write_json(path, {"port": port, "token": token, "browser_page": browser_page, "at": time.time()}, 0o600)
    except OSError as e:
        log.warning("could not write %s: %s", path, e)


def take_restart_handoff(path: Optional[Path] = None, max_age: float = 120.0) -> Optional[Dict[str, Any]]:
    """Reads and deletes the hand-off a restarting app left (None if there is
    none, or it is stale or malformed)."""
    path = path or paths.data_dir() / HANDOFF_NAME
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    finally:
        with contextlib.suppress(OSError):
            path.unlink()
    if not isinstance(data, dict):
        return None
    port, token, at = data.get("port"), data.get("token"), data.get("at")
    if not (isinstance(port, int) and 0 < port < 65536 and isinstance(token, str) and token):
        return None
    if not isinstance(at, (int, float)) or not 0 <= time.time() - at <= max_age:
        return None
    return {"port": port, "token": token, "browser_page": bool(data.get("browser_page"))}


# --------------------------------------------------------------------------
# Processes
# --------------------------------------------------------------------------


def _kill_group(p: subprocess.Popen) -> None:
    """Kills a process started with ``start_new_session=True`` and its children."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (OSError, AttributeError):
        with contextlib.suppress(OSError):
            p.kill()


def _run(cmd: List[str], *, env: Dict[str, str], timeout: float, cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,  # so a timeout can kill git's helpers (ssh, git-remote-https) too
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.communicate(timeout=5)
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _follow(p: "subprocess.Popen[str]", reader: Any, show: Callable[[str], None], poll: float = 0.2) -> int:
    """Shows the lines a process appends to a file (``reader`` is open at
    the old end) until it exits; returns its exit code."""
    buf = b""

    def pump() -> None:
        nonlocal buf
        chunk = reader.read()
        if chunk:
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                show(line.decode("utf-8", "replace").rstrip("\r"))

    while True:
        try:
            rc = p.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            pump()
            continue
        pump()
        if buf:
            show(buf.decode("utf-8", "replace").rstrip("\r"))
        return rc


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass
class CheckResult:
    """What :meth:`Updater.check` found. ``state`` is one of
    ``up_to_date``, ``available``, ``local_changes``, ``diverged``,
    ``other_branch``, ``error`` (couldn't check) and ``unavailable``."""

    state: str
    message: str
    detail: str = ""
    channel: str = DEFAULT_CHANNEL
    repo: Optional[str] = None
    branch: Optional[str] = None  # the checkout's branch (None: detached HEAD)
    local: Optional[str] = None  # HEAD
    remote: Optional[str] = None  # origin/<channel>
    installed: Optional[str] = None  # the commit the installed app was built from, if known
    behind: int = 0  # commits on origin/<channel> that the installed app lacks
    commits: List[Dict[str, str]] = field(default_factory=list)  # newest first: {"hash", "subject"}
    switch: Optional[str] = None  # the install switches the checkout to this branch
    dirty: List[str] = field(default_factory=list)  # local changes ("M path", "?? path")
    checked_at: float = 0.0

    @property
    def available(self) -> bool:
        return self.state == AVAILABLE

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("local", "remote", "installed"):
            d[k + "_short"] = short(d[k])
        d["available"] = self.available
        return d

    def describe(self) -> str:
        """Several lines for the terminal."""
        lines = [self.message + (f": {self.detail}" if self.detail else "")]
        if self.state == AVAILABLE:
            lines += [f"  {c['hash']} {c['subject']}" for c in self.commits]
            if self.behind > len(self.commits):
                lines.append(f"  ... and {self.behind - len(self.commits)} more")
        return "\n".join(lines)


@dataclass
class InstallResult:
    ok: bool
    state: str  # installed / failed / busy / the check's state when there was nothing to install
    message: str
    commit: Optional[str] = None
    check: Optional[CheckResult] = None
    log_path: Optional[str] = None
    returncode: Optional[int] = None


# --------------------------------------------------------------------------
# The updater
# --------------------------------------------------------------------------


class Updater:
    """Checks for and installs updates of one installation.

    * ``repo``: the checkout (``$FOGCHESS_REPO``); ``prefix``: where the
      installer put the venv and ``install.json`` (``$FOGCHESS_DATA_DIR``).
    * ``installer``: command that replaces ``<repo>/installer/<os>/install.sh``
      (tests); it gets the same arguments.
    """

    def __init__(
        self,
        repo: Optional[Path],
        prefix: Path,
        *,
        channel: str = DEFAULT_CHANNEL,
        remote: str = REMOTE,
        installer: Optional[List[str]] = None,
        log_dir: Optional[Path] = None,
        fetch_timeout: float = FETCH_TIMEOUT,
        install_timeout: float = INSTALL_TIMEOUT,
    ):
        if not valid_channel(channel):
            raise ValueError(f"not a branch name: {channel!r}")
        if not valid_channel(remote):
            raise ValueError(f"not a remote name: {remote!r}")
        self.repo = Path(repo).expanduser() if repo else None
        self.prefix = Path(prefix).expanduser()
        self.channel = channel
        self.remote = remote
        self.installer = list(installer) if installer else None
        self.log_dir = Path(log_dir) if log_dir else paths.logs_dir()
        self.fetch_timeout = fetch_timeout
        self.install_timeout = install_timeout

    @classmethod
    def from_environment(cls, prefs: Optional[Dict[str, Any]] = None, prefix: Optional[Path] = None) -> Optional["Updater"]:
        """The updater of the installation this app runs from: needs the
        installer's ``install.json`` in the data dir (so a developer's own
        checkout never updates itself). None if updates are not set up."""
        prefix = Path(prefix) if prefix else paths.data_dir()
        record = read_install_record(prefix)
        if not record:
            return None
        repo = os.environ.get(ENV_REPO) or record.get("repo")
        if not repo or not isinstance(repo, str):
            return None
        channel, _ = channel_setting(prefs)
        installer = shlex.split(os.environ[ENV_INSTALLER]) if os.environ.get(ENV_INSTALLER) else None
        return cls(Path(repo), prefix, channel=channel, installer=installer)

    # -- files -----------------------------------------------------------------

    @property
    def log_path(self) -> Path:
        return self.log_dir / LOG_NAME

    def load_state(self) -> Dict[str, Any]:
        try:
            data = json.loads((self.prefix / STATE_JSON).read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_state(self, state: Dict[str, Any]) -> None:
        try:
            _write_json(self.prefix / STATE_JSON, state)
        except OSError as e:
            log.warning("could not save %s: %s", self.prefix / STATE_JSON, e)

    def failed(self) -> Optional[Dict[str, Any]]:
        """The last failed install ({"commit", "at", "message", "log"}), if any."""
        f = self.load_state().get("failed")
        return f if isinstance(f, dict) else None

    def recorded_commit(self) -> Optional[str]:
        """The commit ``install.json`` says the installed app was built from
        (unchecked; no git call)."""
        c = read_install_record(self.prefix).get("commit")
        return c if isinstance(c, str) and _SHA_RE.fullmatch(c) else None

    def installed_commit(self) -> Optional[str]:
        """:meth:`recorded_commit`, if the checkout has that commit."""
        c = self.recorded_commit()
        return c if c and self._rev(c) == c else None

    def installer_command(self) -> List[str]:
        record = read_install_record(self.prefix)
        if self.installer:
            base = list(self.installer)
        else:
            system = record.get("platform") or ("macos" if paths.is_macos() else "linux")
            base = [str(self.repo / "installer" / ("macos" if system == "macos" else "linux") / "install.sh")]
        args = record.get("args")
        if not (isinstance(args, list) and all(isinstance(a, str) for a in args)):
            args = ["--prefix", str(self.prefix)]
        return [*base, "--update", "--no-pull", "--yes", *args]

    @contextlib.contextmanager
    def lock(self, wait: float = 0.0) -> Iterator[Optional[int]]:
        """Holds ``<prefix>/update.lock`` (an flock) while the block runs;
        yields its file descriptor, or None if another process still holds
        it after ``wait`` seconds."""
        self.prefix.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.prefix / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fd_out: Optional[int] = fd
            if fcntl is not None:
                deadline = time.monotonic() + wait
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            fd_out = None
                            break
                        time.sleep(0.05)
                if fd_out is not None:
                    os.ftruncate(fd, 0)
                    os.write(fd, f"{os.getpid()}\n".encode())
            yield fd_out
        finally:
            os.close(fd)

    def is_locked(self) -> bool:
        """True while some process (another window, ``--update``) installs.
        (This takes the lock for a moment, which is why install() waits a
        little for it.)"""
        if not (self.prefix / LOCK_NAME).exists():
            return False
        with self.lock() as fd:
            return fd is None

    # -- git ---------------------------------------------------------------------

    def _env(self) -> Dict[str, str]:
        env = dict(os.environ)
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_ASKPASS", "SSH_ASKPASS"):
            env.pop(k, None)
        env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_MERGE_AUTOEDIT="no", LC_ALL="C")
        env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes -o ConnectTimeout=10")
        return env

    def _git_run(self, *args: str, timeout: float = GIT_TIMEOUT) -> subprocess.CompletedProcess:
        cmd = ["git", "-C", str(self.repo), *args]
        try:
            return _run(cmd, env=self._env(), timeout=timeout)
        except subprocess.TimeoutExpired:
            raise GitError(f"git {args[0]} timed out after {timeout:g} s") from None
        except OSError as e:
            raise GitError(f"cannot run git: {e}") from None

    def _git(self, *args: str, timeout: float = GIT_TIMEOUT) -> str:
        p = self._git_run(*args, timeout=timeout)
        if p.returncode != 0:
            raise GitError(_last_line(p.stderr) or f"git {args[0]} failed (exit {p.returncode})")
        return p.stdout

    def _rev(self, ref: str) -> Optional[str]:
        # Refs and hashes are validated (no leading "-"), so no --end-of-options
        # (which older git versions do not accept here).
        p = self._git_run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        out = p.stdout.strip()
        return out if p.returncode == 0 and _SHA_RE.fullmatch(out) else None

    def _branch(self) -> Optional[str]:
        p = self._git_run("symbolic-ref", "--quiet", "--short", "HEAD")
        if p.returncode != 0:
            return None  # detached HEAD
        return p.stdout.strip() or None

    def _count(self, a: str, b: str) -> int:
        return int(self._git("rev-list", "--count", f"{a}..{b}").strip() or 0)

    def _log(self, a: str, b: str) -> List[Dict[str, str]]:
        out = self._git("log", f"-n{MAX_COMMITS}", "--format=%H%x1f%s", f"{a}..{b}")
        commits = []
        for line in out.splitlines():
            sha, _, subject = line.partition("\x1f")
            commits.append({"hash": sha[:7], "subject": subject})
        return commits

    def _dirty(self) -> List[str]:
        """Local changes as ``git status`` lists them; git-ignored files
        (``runs/``) are not listed, and Finder's ``.DS_Store`` is skipped."""
        out = self._git("status", "--porcelain=v1", "-z", "--untracked-files=all")
        entries = out.split("\0")
        changes, i = [], 0
        while i < len(entries):
            e = entries[i]
            i += 1
            if len(e) < 4:
                continue
            xy, path = e[:2], e[3:]
            if xy[0] in "RC":
                i += 1  # a rename is followed by its source path
            if xy == "??" and path.rsplit("/", 1)[-1] in IGNORED_UNTRACKED:
                continue
            changes.append(f"{xy.strip()} {path}")
        return changes

    def fetch(self) -> None:
        refspec = f"+refs/heads/{self.channel}:refs/remotes/{self.remote}/{self.channel}"
        p = self._git_run("fetch", "--quiet", "--no-tags", self.remote, refspec, timeout=self.fetch_timeout)
        if p.returncode != 0:
            if "couldn't find remote ref" in p.stderr:
                raise GitError(f"{self.remote} has no branch '{self.channel}'")
            raise GitError(_last_line(p.stderr) or f"git fetch failed (exit {p.returncode})")

    def _already_switched(self) -> bool:
        sw = self.load_state().get("switched")
        return isinstance(sw, dict) and sw.get("channel") == self.channel

    # -- check -------------------------------------------------------------------

    def check(self, *, fetch: bool = True, auto: bool = False) -> CheckResult:
        """Fetches the channel and compares. ``auto``: the automatic check
        at open (it does not switch a checkout back to the channel's branch
        once it was switched and the user left it)."""
        r = CheckResult(
            ERROR,
            "Couldn't check for updates",
            channel=self.channel,
            repo=str(self.repo) if self.repo else None,
            checked_at=time.time(),
        )

        def done(state: str, message: str, detail: str = "") -> CheckResult:
            r.state, r.message, r.detail = state, message, detail
            return r

        if self.repo is None:
            return done(UNAVAILABLE, "Updates are not set up", "This copy was not installed with the installer.")
        if not self.repo.is_dir():
            return done(UNAVAILABLE, "Updates are not available", f"The checkout {tilde(self.repo)} is missing.")
        if shutil.which("git") is None:
            return done(UNAVAILABLE, "Updates are not available", "git is not installed.")
        try:
            p = self._git_run("rev-parse", "--is-inside-work-tree")
            if p.returncode != 0 or p.stdout.strip() != "true":
                return done(UNAVAILABLE, "Updates are not available", f"{tilde(self.repo)} is not a git checkout.")
            head = self._rev("HEAD")
            if head is None:
                return done(ERROR, "Couldn't check for updates", "The checkout has no commits.")
            r.local, r.branch = head, self._branch()
            if fetch:
                try:
                    self.fetch()
                except GitError as e:
                    return done(ERROR, "Couldn't check for updates", f"{e}. The app keeps working as it is.")
            upstream = self._rev(f"refs/remotes/{self.remote}/{self.channel}")
            if upstream is None:
                return done(ERROR, "Couldn't check for updates", f"{self.remote} has no branch '{self.channel}'.")
            r.remote = upstream
            r.installed = self.installed_commit()
            base = r.installed or head
            r.behind = self._count(base, upstream)
            r.commits = self._log(base, upstream) if r.behind else []
            r.dirty = self._dirty()
            on_channel = r.branch == self.channel
            target = head if on_channel else self._rev(f"refs/heads/{self.channel}")
            r.switch = None if on_channel else self.channel
            ahead = self._count(upstream, target) if target else 0
            target_behind = self._count(target, upstream) if target else 0
        except GitError as e:
            return done(ERROR, "Couldn't check for updates", f"{e}.")

        where = f"{self.remote}/{self.channel}"
        if r.behind == 0:
            notes = []
            if not on_channel:
                notes.append(f"the checkout is on {r.branch or 'a detached HEAD'}")
            if r.dirty:
                notes.append("it has local changes")
            r.switch = None
            return done(UP_TO_DATE, "Up to date", f"{short(base)}, nothing new on {where}" + (f" ({'; '.join(notes)})" if notes else "") + ".")
        if r.branch is None:
            return done(
                OTHER_BRANCH,
                "Not on a branch — not updating",
                f"{tilde(self.repo)} has a detached HEAD. Run 'git switch {self.channel}' there to get updates.",
            )
        if r.dirty:
            listed = ", ".join(r.dirty[:4]) + (f" and {len(r.dirty) - 4} more" if len(r.dirty) > 4 else "")
            return done(
                LOCAL_CHANGES,
                "Local changes — not updating",
                f"{tilde(self.repo)} has local changes ({listed}). Commit, stash or discard them to get updates; "
                "git-ignored files such as runs/ don't count.",
            )
        if ahead:
            name = r.branch if on_channel else self.channel
            more = f" and lacks {_plural(target_behind, 'commit')} of {where}" if target_behind else ""
            return done(
                DIVERGED,
                "Diverged — not updating",
                f"Branch {name} has {_plural(ahead, 'commit')} that {'is' if ahead == 1 else 'are'} not on {where}{more}. "
                f"Merge or reset it to get updates.",
            )
        if r.switch and auto and self._already_switched():
            return done(
                OTHER_BRANCH,
                f"On branch {r.branch} — not updating",
                f"Updates follow {self.channel}. Press Check now to switch the checkout back to it, "
                f"or run 'git switch {self.channel}' in {tilde(self.repo)}.",
            )
        detail = f"{short(base)} → {short(upstream)} on {where}"
        if r.switch:
            detail += f"; switches the checkout from {r.branch} to {self.channel}"
        return done(AVAILABLE, f"Update available: {_plural(r.behind, 'new commit')}", detail + ".")

    # -- install -----------------------------------------------------------------

    def install(
        self,
        *,
        manual: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
        nice: bool = False,
        fetch: bool = True,
    ) -> InstallResult:
        """Checks again under the lock, fast-forwards the checkout and runs
        the installer. ``manual`` (the button, ``--update``) also retries a
        commit that failed before and may switch the checkout back to the
        channel's branch. ``nice``: run the build at a lower priority."""
        with self.lock(wait=LOCK_WAIT) as fd:
            if fd is None:
                return InstallResult(False, BUSY, "Another Fog of War Chess update is already running.")
            res = self.check(fetch=fetch, auto=not manual)
            if res.state != AVAILABLE:
                return InstallResult(res.state == UP_TO_DATE, res.state, res.message, check=res)
            failed = self.failed()
            if not manual and failed and failed.get("commit") == res.remote:
                return InstallResult(
                    False, FAILED, f"Installing {short(res.remote)} failed before; not retrying it automatically.", check=res
                )
            return self._install_locked(res, fd, on_line, nice)

    def _open_log(self):
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists():
                os.replace(self.log_path, self.log_path.with_name(LOG_NAME + ".1"))
            return open(self.log_path, "a", encoding="utf-8", buffering=1)
        except OSError as e:
            log.warning("cannot write %s: %s", self.log_path, e)
            return None

    def _install_locked(self, res: CheckResult, fd: int, on_line: Optional[Callable[[str], None]], nice: bool) -> InstallResult:
        logf = self._open_log()

        def show(line: str) -> None:
            log.info("update: %s", line)
            if on_line is not None:
                on_line(line)

        def out(line: str) -> None:
            if logf is not None:
                with contextlib.suppress(OSError, ValueError):
                    logf.write(line + "\n")
            show(line)

        rc: Optional[int] = None
        commit: Optional[str] = None
        try:
            out(f"{time.strftime('%Y-%m-%d %H:%M:%S')} updating {self.repo} to {self.remote}/{self.channel} {short(res.remote)}")
            try:
                self._fast_forward(res, out)
                commit = self._rev("HEAD")
            except GitError as e:
                message = f"Updating the checkout failed: {e}"
            else:
                rc, message = self._run_installer(fd, out, nice, logf, show)
            out(message)
        finally:
            if logf is not None:
                logf.close()
        state = self.load_state()
        if rc == 0:
            self._record_installed(commit)
            state.pop("failed", None)
            state["installed"] = {"commit": commit, "at": time.time()}
            self.save_state(state)
            return InstallResult(True, INSTALLED, message, commit=commit, check=res, log_path=str(self.log_path), returncode=rc)
        state["failed"] = {"commit": res.remote, "at": time.time(), "message": message, "log": tilde(self.log_path)}
        self.save_state(state)
        return InstallResult(False, FAILED, message, commit=commit, check=res, log_path=str(self.log_path), returncode=rc)

    def _git_logged(self, out: Callable[[str], None], *args: str) -> None:
        out("$ git " + " ".join(shlex.quote(a) for a in args))
        p = self._git_run(*args)
        for line in (p.stdout + p.stderr).splitlines():
            if line.strip():
                out("  " + line)
        if p.returncode != 0:
            raise GitError(_last_line(p.stderr) or f"git {args[0]} failed (exit {p.returncode})")

    def _fast_forward(self, res: CheckResult, out: Callable[[str], None]) -> None:
        ch = self.channel
        if res.switch:
            if self._rev(f"refs/heads/{ch}") is not None:
                self._git_logged(out, "switch", ch)
            else:
                self._git_logged(out, "switch", "--track", f"{self.remote}/{ch}")
            log.info("switched %s from branch %s to %s (updates follow %s/%s)", self.repo, res.branch, ch, self.remote, ch)
            state = self.load_state()
            state["switched"] = {"channel": ch, "from": res.branch, "at": time.time()}
            self.save_state(state)
        if self._rev("HEAD") != res.remote:
            self._git_logged(out, "merge", "--ff-only", f"refs/remotes/{self.remote}/{ch}")

    def _run_installer(
        self,
        lock_fd: int,
        out: Callable[[str], None],
        nice: bool,
        logf: Any = None,
        show: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Optional[int], str]:
        """Runs the installer in a session of its own, holding the lock. With
        a log file, the installer writes into it directly and its lines are
        read back from there: if the app quits half-way, the installer's
        output has nowhere to break, and it finishes the update."""
        cmd = self.installer_command()
        if nice and shutil.which("nice"):
            cmd = ["nice", "-n", "10", *cmd]
        env = self._env()
        env["NO_COLOR"] = "1"
        env["FOGCHESS_UPDATE_LOCKED"] = "1"  # the installer would otherwise wait for our lock (and give up)
        # The app's own Python settings must not leak into the installer's.
        for k in ("__PYVENV_LAUNCHER__", "PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "PYTHONSTARTUP", "VIRTUAL_ENV"):
            env.pop(k, None)
        out("$ " + shlex.join(cmd))
        reader = None
        if logf is not None and show is not None:
            try:
                logf.flush()
                reader = open(self.log_path, "rb")
                reader.seek(0, os.SEEK_END)
            except (OSError, ValueError):
                reader = None
        try:
            p = subprocess.Popen(
                cmd,
                cwd=str(self.repo),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=logf if reader is not None else subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,  # a quit app (or Ctrl-C) does not stop an update half-way
                pass_fds=(lock_fd,),  # ... and the lock stays held until the installer is done
            )
        except OSError as e:
            if reader is not None:
                reader.close()
            return None, f"Could not run the installer: {e}"
        timed_out = threading.Event()

        def on_timeout() -> None:
            timed_out.set()
            _kill_group(p)

        timer = threading.Timer(self.install_timeout, on_timeout)
        timer.daemon = True
        timer.start()
        try:
            if reader is not None:
                assert show is not None
                rc = _follow(p, reader, show)
            else:
                assert p.stdout is not None
                for line in p.stdout:
                    out(line.rstrip("\n"))
                rc = p.wait()
        finally:
            timer.cancel()
            if reader is not None:
                reader.close()
        if timed_out.is_set():
            return rc, f"The installer took longer than {self.install_timeout / 60:g} minutes and was stopped."
        if rc != 0:
            return rc, f"The installer failed (exit {rc}). See {tilde(self.log_path)}."
        return rc, "The update is installed."

    def _record_installed(self, commit: Optional[str]) -> None:
        """Makes sure ``install.json`` names the commit just built (the
        installer writes it; this covers a custom installer command)."""
        if not commit:
            return
        record = read_install_record(self.prefix)
        if record.get("commit") == commit:
            return
        record["commit"] = commit
        record.setdefault("repo", str(self.repo))
        try:
            _write_json(self.prefix / INSTALL_JSON, record)
        except OSError as e:
            log.warning("could not update %s: %s", self.prefix / INSTALL_JSON, e)


# --------------------------------------------------------------------------
# The app's side
# --------------------------------------------------------------------------


class UpdateManager:
    """Runs checks and installs in a background thread and keeps the status
    the GUI long-polls (``GET /api/update``).

    * ``prefs``: returns the current preferences (``auto_update``,
      ``update_channel``);
    * ``game_active``: True while a game is in progress (then an installed
      update waits for the Restart button instead of restarting the app);
    * ``restart``: restarts the app (exit code :data:`RESTART_EXIT_CODE`).
    """

    def __init__(
        self,
        updater: Updater,
        *,
        prefs: Callable[[], Dict[str, Any]] = dict,
        game_active: Callable[[], bool] = lambda: False,
        restart: Callable[[], None] = lambda: None,
        restart_delay: float = 1.5,
    ):
        self.updater = updater
        self._prefs = prefs
        self._game_active = game_active
        self._restart = restart
        self.restart_delay = restart_delay
        self.running_commit = updater.recorded_commit()  # what this process was built from
        self._cond = threading.Condition()
        self._version = 1
        self._state = IDLE
        self._message = "Not checked yet"
        self._detail = ""
        self._check: Optional[CheckResult] = None
        self._thread: Optional[threading.Thread] = None
        self._tail: Deque[str] = deque(maxlen=12)
        self._last_line_bump = 0.0
        self._stop = threading.Event()

    # -- settings ----------------------------------------------------------------

    def prefs(self) -> Dict[str, Any]:
        try:
            return self._prefs() or {}
        except Exception:  # pragma: no cover - defensive
            return {}

    def auto_enabled(self) -> bool:
        return auto_setting(self.prefs())[0]

    def _apply_settings(self) -> None:
        self.updater.channel = channel_setting(self.prefs())[0]

    # -- status ------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def _set(self, state: str, message: str, detail: str = "") -> None:
        with self._cond:
            self._state, self._message, self._detail = state, message, detail
            self._version += 1
            self._cond.notify_all()

    def bump(self) -> None:
        """Tells long-polling pages that something changed (e.g. a preference)."""
        with self._cond:
            self._version += 1
            self._cond.notify_all()

    def wait_for_change(self, since: int, timeout: float) -> None:
        with self._cond:
            self._cond.wait_for(lambda: self._version > since or self._stop.is_set(), timeout)

    def status(self) -> Dict[str, Any]:
        with self._cond:
            state, message, detail, version = self._state, self._message, self._detail, self._version
            check = self._check.to_json() if self._check else None
            tail = list(self._tail)
        busy = self.busy
        prefs = self.prefs()
        auto, forced = auto_setting(prefs)
        channel, source = channel_setting(prefs)
        if not busy and state not in (INSTALLED, RESTARTING, UPDATING):
            if self.updater.is_locked():
                state, message = BUSY, "Another copy of the app is installing an update"
                detail = "Another window, or fogchess-play --update in a terminal. This window shows it when it is done."
            else:
                current = self.updater.recorded_commit()
                if self.running_commit and current and current != self.running_commit:
                    state, message = INSTALLED, "A new version is installed — restart to use it"
                    detail = f"{short(current)} was installed while this window was open."
        failed = self.updater.failed()
        return {
            "available": True,
            "state": state,
            "message": message,
            "detail": detail,
            "busy": busy,
            "version": version,
            "auto": auto,
            "auto_locked": forced,
            "channel": channel,
            "channel_source": source,
            "repo": str(self.updater.repo) if self.updater.repo else None,
            "repo_display": tilde(self.updater.repo) if self.updater.repo else None,
            "running": short(self.running_commit),
            "check": check,
            "failed": failed,
            "log": str(self.updater.log_path),
            "log_display": tilde(self.updater.log_path),
            "log_tail": tail,
            "game_active": bool(self._game_active()),
        }

    # -- actions -----------------------------------------------------------------

    def _start(self, fn: Callable[..., Any], *args: Any) -> bool:
        with self._cond:
            if self.busy or self._stop.is_set() or self._state == RESTARTING:
                return False
            self._thread = threading.Thread(target=self._guard, args=(fn, *args), name="fogchess-update", daemon=True)
            self._thread.start()
            return True

    def _guard(self, fn: Callable[..., Any], *args: Any) -> None:
        try:
            fn(*args)
        except Exception as e:  # a bug must not take the app down
            log.exception("update step failed")
            if self._state == UPDATING:
                self._set(FAILED, "Update failed — see the log", f"{type(e).__name__}: {e}. The current version keeps working.")
            else:
                self._set(ERROR, "Couldn't check for updates", f"{type(e).__name__}: {e}")

    def start_auto(self, delay: float = 3.0) -> bool:
        """At open: check after ``delay`` seconds; install if an update is
        available (unless that commit failed before)."""
        return self._start(self._auto, delay)

    def check_now(self) -> bool:
        return self._start(self._check_flow, False)

    def install_now(self) -> bool:
        return self._start(self._install_flow, True, True)

    def restart_now(self) -> None:
        self._set(RESTARTING, "Restarting into the new version…")
        timer = threading.Timer(0.3, self._restart)
        timer.daemon = True
        timer.start()

    def close(self) -> None:
        self._stop.set()
        self.bump()

    # -- flows -------------------------------------------------------------------

    def _auto(self, delay: float) -> None:
        if delay > 0 and self._stop.wait(delay):
            return
        res = self._check_flow(True)
        if res.state != AVAILABLE:
            return
        failed = self.updater.failed()
        if failed and failed.get("commit") == res.remote:
            log.info("not installing %s automatically: it failed before", short(res.remote))
            return
        self._install_flow(False, False)

    def _check_flow(self, auto: bool) -> CheckResult:
        self._apply_settings()
        self._set(CHECKING, "Checking for updates…", f"{self.updater.remote}/{self.updater.channel}")
        res = self.updater.check(auto=auto)
        log.info("update check: %s (%s)", res.message, res.detail)
        with self._cond:
            self._check = res
        self._show_check(res)
        return res

    def _show_check(self, res: CheckResult) -> None:
        failed = self.updater.failed()
        if res.state == AVAILABLE and failed and failed.get("commit") == res.remote:
            self._set(
                FAILED,
                "Update failed — see the log",
                f"Installing {short(res.remote)} failed. The current version keeps working. Log: {failed.get('log')}",
            )
        else:
            self._set(res.state, res.message, res.detail)

    def _install_flow(self, manual: bool, fetch: bool) -> None:
        self._apply_settings()
        with self._cond:
            self._tail.clear()
        self._set(UPDATING, "Updating…", "Getting the new version")
        result = self.updater.install(manual=manual, on_line=self._line, nice=True, fetch=fetch)
        if result.check is not None:
            with self._cond:
                self._check = result.check
        if result.ok and result.state == INSTALLED:
            if self._game_active():
                self._set(
                    INSTALLED,
                    "Update installed — restart to use it",
                    f"{short(result.commit)} is installed. Restart when your game is over (or now: the game is then lost).",
                )
            else:
                self._set(RESTARTING, "Restarting into the new version…", f"{short(result.commit)} is installed.")
                if not self._stop.wait(self.restart_delay):
                    self._restart()
        elif result.state == FAILED:
            self._set(
                FAILED,
                "Update failed — see the log",
                f"{result.message} The current version keeps working. Log: {tilde(result.log_path or self.updater.log_path)}",
            )
        elif result.state == BUSY:
            self._set(BUSY, "Another copy of the app is installing an update", result.message)
        elif result.check is not None:
            self._show_check(result.check)
        else:  # pragma: no cover - defensive
            self._set(result.state, result.message)

    def _line(self, line: str) -> None:
        with self._cond:
            self._tail.append(line)
            now = time.monotonic()
            if line.strip() and now - self._last_line_bump > 0.5:
                self._last_line_bump = now
                self._detail = line.strip()[:200]
                self._version += 1
                self._cond.notify_all()


# --------------------------------------------------------------------------
# fogchess-play --update / --check-update
# --------------------------------------------------------------------------


def cli_main(check_only: bool, out: Callable[[str], None] = print) -> int:
    """Checks (and with ``check_only=False`` installs) from the terminal;
    returns the exit code (``EXIT_*``)."""
    prefix = paths.data_dir()
    upd = Updater.from_environment(load_prefs_file())
    if upd is None:
        out(
            f"Updates are not set up: there is no {prefix / INSTALL_JSON}. Install with "
            "installer/macos/install.sh (or installer/linux/install.sh) first, or set FOGCHESS_DATA_DIR."
        )
        return EXIT_NOT_UPDATING
    out(f"Checking for updates: {upd.remote}/{upd.channel} of {upd.repo}")
    res = upd.check(auto=False)
    out(res.describe())
    failed = upd.failed()
    if res.state == AVAILABLE and failed and failed.get("commit") == res.remote:
        out(f"(Installing {short(res.remote)} failed before; see {failed.get('log')}.)")
    if res.state == ERROR:
        return EXIT_CANNOT_CHECK
    if res.state == UP_TO_DATE:
        return EXIT_OK
    if res.state != AVAILABLE:
        return EXIT_NOT_UPDATING
    if check_only:
        out("Run 'fogchess-play --update' to install it.")
        return EXIT_AVAILABLE
    out(f"Installing (log: {upd.log_path}) ...")
    result = upd.install(manual=True, on_line=lambda line: out("  " + line), fetch=False)
    out(result.message)
    if result.ok:
        if result.state == INSTALLED:
            out("Restart Fog of War Chess (if it is open) to use the new version.")
        return EXIT_OK
    if result.state == BUSY:
        return EXIT_BUSY
    if result.state == FAILED:
        out("The installed version was not changed and keeps working.")
        return EXIT_FAILED
    return EXIT_CANNOT_CHECK if result.state == ERROR else EXIT_NOT_UPDATING

