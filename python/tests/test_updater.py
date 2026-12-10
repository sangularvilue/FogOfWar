"""The app's self-update (fogchess.play.updater), against a temporary bare
repository acting as ``origin`` and a fake installer (see conftest.py:
UpdateWorld), so nothing is rebuilt."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import UpdateWorld, git

from fogchess.play import updater as up
from fogchess.play.updater import CheckResult, Updater, UpdateManager

# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------


def test_up_to_date(update_world):
    w = update_world
    r = w.updater().check()
    assert r.state == up.UP_TO_DATE and r.message == "Up to date"
    assert r.behind == 0 and r.commits == [] and r.switch is None
    assert r.local == r.remote == r.installed == w.head()
    j = r.to_json()
    assert j["local_short"] == j["remote_short"] == w.head()[:7] and j["available"] is False
    assert w.calls() == []


def test_behind_fast_forward_and_install(update_world):
    w = update_world
    old = w.head()
    w.push(text="v2\n", message="Version 2")
    new = w.push(text="v3\n", message="Version 3")
    u = w.updater()
    r = u.check()
    assert r.state == up.AVAILABLE and r.available
    assert r.behind == 2
    assert [c["subject"] for c in r.commits] == ["Version 3", "Version 2"]  # newest first
    assert r.commits[0]["hash"] == new[:7]
    assert r.local == old and r.remote == new and r.branch == "stable"
    assert "2 new commits" in r.message and old[:7] in r.detail and new[:7] in r.detail
    assert w.head() == old  # a check never moves the checkout

    lines = []
    res = u.install(manual=False, on_line=lines.append)
    assert res.ok and res.state == up.INSTALLED and res.commit == new, res
    assert w.head() == new and w.branch() == "stable"
    (call,) = w.calls()
    assert call["argv"] == ["--update", "--no-pull", "--yes", *w.record_args]  # the options used at install time
    assert Path(call["cwd"]) == w.checkout
    assert call["head"] == new and call["app"] == "v3\n"  # built after the fast-forward
    assert call["lock_held"] is True and call["locked_env"] == "1"  # the installer runs under the lock, and knows it
    assert call["stdin_tty"] is False  # non-interactive
    assert json.loads((w.prefix / "install.json").read_text())["commit"] == new
    # streamed: the installer's output reached on_line and update.log
    assert "==> Building the engine (fake)" in lines and any("merge --ff-only" in x for x in lines)
    log_text = (w.logs / "update.log").read_text()
    assert "==> Installing fogchess (fake)" in log_text and "The update is installed." in log_text
    assert u.check().state == up.UP_TO_DATE
    assert not u.is_locked()


def test_local_changes_are_never_touched(update_world):
    w = update_world
    old = w.head()
    w.push()
    (w.checkout / "app.txt").write_text("my edit\n")
    u = w.updater()
    r = u.check()
    assert r.state == up.LOCAL_CHANGES, r
    assert "M app.txt" in r.dirty and "app.txt" in r.detail
    res = u.install()
    assert not res.ok and res.state == up.LOCAL_CHANGES
    assert w.calls() == [] and w.head() == old
    assert (w.checkout / "app.txt").read_text() == "my edit\n"
    # untracked files count too ...
    git(w.checkout, "checkout", "--", "app.txt")
    (w.checkout / "notes.py").write_text("x = 1\n")
    assert u.check().state == up.LOCAL_CHANGES
    (w.checkout / "notes.py").unlink()
    # ... but not git-ignored ones (training runs) nor Finder's .DS_Store
    (w.checkout / "runs" / "train" / "net").mkdir(parents=True)
    (w.checkout / "runs" / "train" / "net" / "best.pt").write_bytes(b"x")
    (w.checkout / ".DS_Store").write_bytes(b"x")
    (w.checkout / "sub").mkdir()
    (w.checkout / "sub" / ".DS_Store").write_bytes(b"x")
    r = u.check()
    assert r.state == up.AVAILABLE and r.dirty == []
    assert u.install().ok and w.head() != old


def test_local_changes_do_not_matter_when_up_to_date(update_world):
    w = update_world
    (w.checkout / "app.txt").write_text("my edit\n")
    r = w.updater().check()
    assert r.state == up.UP_TO_DATE and r.dirty == ["M app.txt"] and "local changes" in r.detail


def test_diverged(update_world):
    w = update_world
    (w.checkout / "app.txt").write_text("local commit\n")
    git(w.checkout, "commit", "-q", "-am", "My own commit")
    mine = w.head()
    w.push()
    u = w.updater()
    r = u.check()
    assert r.state == up.DIVERGED, r
    assert "1 commit" in r.detail and "origin/stable" in r.detail
    res = u.install()
    assert res.state == up.DIVERGED and w.calls() == [] and w.head() == mine


def test_local_commits_and_nothing_new_is_up_to_date(update_world):
    w = update_world
    (w.checkout / "app.txt").write_text("local commit\n")
    git(w.checkout, "commit", "-q", "-am", "My own commit")
    assert w.updater().check().state == up.UP_TO_DATE


def test_offline(update_world, tmp_path):
    w = update_world
    git(w.checkout, "remote", "set-url", "origin", str(tmp_path / "no-such-repo.git"))
    u = w.updater()
    r = u.check()
    assert r.state == up.ERROR and r.message == "Couldn't check for updates"
    assert "keeps working" in r.detail
    res = u.install()
    assert not res.ok and res.state == up.ERROR and w.calls() == []


def test_fetch_timeout_kills_git(update_world, tmp_path, monkeypatch):
    """A remote that never answers: the check gives up after the timeout
    (and kills git's ssh helper) instead of hanging."""
    w = update_world
    slow = tmp_path / "slow-ssh"
    marker = tmp_path / "ssh-started"
    slow.write_text(f'#!/bin/sh\necho $$ > "{marker}"\nexec sleep 60\n')
    slow.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(slow))
    git(w.checkout, "remote", "set-url", "origin", "ssh://git.example.invalid/fog.git")
    u = w.updater(fetch_timeout=1.0)
    t0 = time.monotonic()
    r = u.check()
    assert time.monotonic() - t0 < 10
    assert r.state == up.ERROR and "timed out" in r.detail
    pid = int(marker.read_text())
    for _ in range(50):  # the helper is gone (killed with its process group)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the ssh helper is still running")


def test_missing_channel(update_world):
    r = update_world.updater(channel="nope").check()
    assert r.state == up.ERROR and "origin has no branch 'nope'" in r.detail


def test_detached_head(update_world):
    w = update_world
    git(w.checkout, "switch", "-q", "--detach")
    w.push()
    r = w.updater().check()
    assert r.state == up.OTHER_BRANCH and r.branch is None and "detached" in r.detail
    assert w.updater().install().state == up.OTHER_BRANCH and w.calls() == []


# --------------------------------------------------------------------------
# the channel: switching to stable
# --------------------------------------------------------------------------


@pytest.fixture
def main_world(tmp_path, git_isolated, monkeypatch):
    """The user's checkout is on main (as installed before the updater)."""
    w = UpdateWorld(tmp_path, branch="main")
    monkeypatch.setenv("FAKE_PREFIX", str(w.prefix))
    return w


def test_switches_a_clean_checkout_to_stable_once(main_world, caplog):
    w = main_world
    assert w.branch() == "main"
    new = w.push("stable", "v2\n", "Stable 2")
    u = w.updater()
    r = u.check(auto=True)
    assert r.state == up.AVAILABLE and r.switch == "stable" and r.behind == 1
    assert "switches the checkout from main to stable" in r.detail
    lines = []
    with caplog.at_level("INFO", logger="fogchess.play.update"):
        assert u.install(manual=False, on_line=lines.append).ok
    assert w.branch() == "stable" and w.head() == new
    assert git(w.checkout, "rev-parse", "--abbrev-ref", "stable@{upstream}") == "origin/stable"
    assert "$ git switch --track origin/stable" in lines
    assert any("switched" in m and "to stable" in m for m in caplog.messages)
    assert u.load_state()["switched"]["from"] == "main"
    # The user goes back to main on purpose: no automatic switch again ...
    git(w.checkout, "switch", "-q", "main")
    newer = w.push("stable", "v3\n", "Stable 3")
    r = u.check(auto=True)
    assert r.state == up.OTHER_BRANCH and "Check now" in r.detail
    assert u.install(manual=False).state == up.OTHER_BRANCH and w.branch() == "main"
    # ... but the button (manual) does it, with plain `git switch stable`.
    r = u.check(auto=False)
    assert r.state == up.AVAILABLE and r.switch == "stable"
    lines.clear()
    assert u.install(manual=True, on_line=lines.append).ok
    assert "$ git switch stable" in lines and w.branch() == "stable" and w.head() == newer


def test_switch_uses_an_existing_local_stable(main_world):
    w = main_world
    git(w.checkout, "branch", "stable", "origin/stable")
    new = w.push("stable")
    lines = []
    assert w.updater().install(manual=False, on_line=lines.append).ok
    assert "$ git switch stable" in lines and w.branch() == "stable" and w.head() == new


def test_no_switch_with_local_changes(main_world):
    w = main_world
    w.push("stable")
    (w.checkout / "app.txt").write_text("edit on main\n")
    r = w.updater().check(auto=True)
    assert r.state == up.LOCAL_CHANGES and w.branch() == "main"
    assert w.updater().install(manual=True).state == up.LOCAL_CHANGES and w.branch() == "main"


def test_no_switch_when_main_is_ahead_of_stable(main_world):
    """Installed from main, which already has everything stable has: nothing
    to install, and the checkout is not moved back to the older stable."""
    w = main_world
    w.push("main", "wip\n", "Work in progress")
    git(w.checkout, "pull", "-q", "--ff-only")
    w.write_record(commit=w.head())
    r = w.updater().check(auto=True)
    assert r.state == up.UP_TO_DATE and r.switch is None and "on main" in r.detail
    assert w.updater().install(manual=False).state == up.UP_TO_DATE
    assert w.branch() == "main" and w.calls() == []


def test_diverged_local_stable_blocks_the_switch(main_world):
    w = main_world
    git(w.checkout, "branch", "stable", "origin/stable")
    git(w.checkout, "switch", "-q", "stable")
    (w.checkout / "app.txt").write_text("mine\n")
    git(w.checkout, "commit", "-q", "-am", "Mine")
    git(w.checkout, "switch", "-q", "main")
    w.push("stable")
    r = w.updater().check()
    assert r.state == up.DIVERGED and "Branch stable" in r.detail


def test_channel_main(main_world):
    w = main_world
    new = w.push("main", "wip\n", "WIP")
    u = w.updater(channel="main")
    r = u.check()
    assert r.state == up.AVAILABLE and r.switch is None
    assert u.install().ok and w.branch() == "main" and w.head() == new


# --------------------------------------------------------------------------
# lock, failures
# --------------------------------------------------------------------------


def test_lock_file(update_world):
    w = update_world
    w.push()
    u = w.updater()
    fd = os.open(w.prefix / "update.lock", os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another app instance updates
        assert u.is_locked()
        res = u.install()
        assert not res.ok and res.state == up.BUSY and "already running" in res.message
        assert w.calls() == []
    finally:
        os.close(fd)
    assert not u.is_locked()
    assert u.install().ok and len(w.calls()) == 1


def test_two_installs_at_once(update_world):
    """Two app instances update at the same time: exactly one installs."""
    w = update_world
    w.push()
    gate = w.fake_dir / "gate"
    # A fake that waits (at most 30 s) until the second updater has tried.
    w.fake.write_text(
        "import os, time\nfor _ in range(600):\n    if os.path.exists(%r): break\n    time.sleep(0.05)\n" % str(gate)
        + w.fake.read_text()
    )
    results = []
    t = threading.Thread(target=lambda: results.append(w.updater().install()))
    t.start()
    try:
        for _ in range(200):
            if w.updater().is_locked():
                break
            time.sleep(0.05)
        second = w.updater().install()
    finally:
        gate.write_text("go")
        t.join(30)
    assert second.state == up.BUSY
    assert results[0].ok and len(w.calls()) == 1


def test_a_status_probe_does_not_make_an_install_busy(update_world, monkeypatch):
    """is_locked() takes the lock for a moment; an install that starts in
    that moment waits for it instead of reporting another update."""
    w = update_world
    w.push()
    u = w.updater()
    held = threading.Event()
    release = threading.Event()

    def probe():
        with w.updater().lock() as fd:
            assert fd is not None
            held.set()
            release.wait(5)

    t = threading.Thread(target=probe)
    t.start()
    held.wait(5)
    threading.Timer(0.3, release.set).start()
    res = u.install()
    t.join(5)
    assert res.ok and len(w.calls()) == 1


def test_no_automatic_retry_after_a_failure(update_world):
    w = update_world
    old = w.head()
    new = w.push()
    u = w.updater()
    w.fail_next(2)
    res = u.install(manual=False)
    assert not res.ok and res.state == up.FAILED and res.returncode == 2
    assert "exit 2" in res.message and str(w.logs / "update.log") in res.message
    assert "the build failed (fake)" in (w.logs / "update.log").read_text()
    assert u.failed()["commit"] == new
    # The checkout was fast-forwarded, the installed app was not: still available.
    assert w.head() == new
    assert json.loads((w.prefix / "install.json").read_text())["commit"] == old
    r = u.check()
    assert r.state == up.AVAILABLE and r.installed == old and r.behind == 1
    # Automatically: not again for the same commit ...
    w.succeed_next()
    res = u.install(manual=False)
    assert res.state == up.FAILED and "not retrying" in res.message and len(w.calls()) == 1
    # ... the button retries it.
    res = u.install(manual=True)
    assert res.ok and len(w.calls()) == 2 and u.failed() is None
    assert u.check().state == up.UP_TO_DATE


def test_a_new_commit_after_a_failure_is_installed_automatically(update_world):
    w = update_world
    w.push(text="v2\n")
    u = w.updater()
    w.fail_next()
    assert u.install(manual=False).state == up.FAILED
    w.succeed_next()
    newer = w.push(text="v3\n", message="Fix the build")
    res = u.install(manual=False)
    assert res.ok and res.commit == newer and len(w.calls()) == 2


def test_record_written_when_the_installer_does_not(update_world):
    w = update_world
    (w.fake_dir / "no_record").write_text("")
    new = w.push()
    assert w.updater().install().ok
    assert json.loads((w.prefix / "install.json").read_text())["commit"] == new


def test_installer_that_cannot_start(update_world):
    w = update_world
    w.push()
    res = w.updater(installer=[str(w.tmp / "no-such-installer")]).install()
    assert res.state == up.FAILED and "Could not run the installer" in res.message


def test_install_timeout(update_world):
    w = update_world
    w.push()
    w.fake.write_text("import time\nprint('working', flush=True)\ntime.sleep(60)\n")
    t0 = time.monotonic()
    res = w.updater(install_timeout=1.0).install()
    assert time.monotonic() - t0 < 20
    assert res.state == up.FAILED and "was stopped" in res.message


APP_THAT_UPDATES = """
import sys
from pathlib import Path
from fogchess.play.updater import Updater
repo, prefix, logs, fake = sys.argv[1:5]
Updater(Path(repo), Path(prefix), installer=[sys.executable, fake], log_dir=Path(logs)).install()
print("install returned", flush=True)
"""


def test_an_update_finishes_when_the_app_quits(update_world):
    """The app is killed while the installer runs: the installer (its own
    session, writing the log itself) still finishes, holding the lock."""
    w = update_world
    new = w.push()
    gate = w.fake_dir / "gate"
    w.fake.write_text(
        "import os, time\nprint('waiting', flush=True)\nfor _ in range(600):\n"
        "    if os.path.exists(%r): break\n    time.sleep(0.05)\n" % str(gate)
        + w.fake.read_text()
    )
    app = subprocess.Popen(
        [sys.executable, "-c", APP_THAT_UPDATES, str(w.checkout), str(w.prefix), str(w.logs), str(w.fake)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        for _ in range(400):
            if (w.logs / "update.log").exists() and "waiting" in (w.logs / "update.log").read_text():
                break
            time.sleep(0.05)
        else:
            pytest.fail("the installer did not start")
        app.kill()
        app.wait(10)
        assert w.updater().is_locked()  # the installer still holds the lock
    finally:
        gate.write_text("go")
    for _ in range(400):
        if not w.updater().is_locked():
            break
        time.sleep(0.05)
    assert not w.updater().is_locked()
    assert "==> Installing fogchess (fake)" in (w.logs / "update.log").read_text()
    assert json.loads((w.prefix / "install.json").read_text())["commit"] == new
    assert w.updater().check().state == up.UP_TO_DATE


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def test_installer_command(update_world, monkeypatch):
    w = update_world
    u = Updater(w.checkout, w.prefix)
    assert u.installer_command() == [
        str(w.checkout / "installer" / "linux" / "install.sh"), "--update", "--no-pull", "--yes", *w.record_args,
    ]
    w.write_record(platform="macos")
    assert u.installer_command()[0] == str(w.checkout / "installer" / "macos" / "install.sh")
    (w.prefix / "install.json").write_text("{}")  # options unknown: at least the prefix
    assert u.installer_command()[-2:] == ["--prefix", str(w.prefix)]


def test_channel_and_auto_settings(monkeypatch):
    monkeypatch.delenv(up.ENV_CHANNEL, raising=False)
    monkeypatch.delenv(up.ENV_AUTO, raising=False)
    assert up.channel_setting({}) == ("stable", "default")
    assert up.channel_setting({"update_channel": "main"}) == ("main", "prefs")
    assert up.channel_setting({"update_channel": "--upload-pack=evil"}) == ("stable", "default")
    monkeypatch.setenv(up.ENV_CHANNEL, "release/1.0")
    assert up.channel_setting({"update_channel": "main"}) == ("release/1.0", "env")
    assert up.auto_setting({}) == (True, False)
    assert up.auto_setting({"auto_update": False}) == (False, False)
    monkeypatch.setenv(up.ENV_AUTO, "0")
    assert up.auto_setting({"auto_update": True}) == (False, True)
    for good in ("stable", "main", "release/1.0", "a_b-c.d"):
        assert up.valid_channel(good), good
    for bad in ("", "-x", "a..b", "a b", "a/", "a.lock", "a//b", "x/.y", "a;b", None, 3):
        assert not up.valid_channel(bad), bad
    with pytest.raises(ValueError):
        Updater(None, Path("/tmp/x"), channel="--evil")


def test_from_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(up.ENV_REPO, raising=False)
    monkeypatch.delenv(up.ENV_INSTALLER, raising=False)
    prefix = tmp_path / "prefix"
    assert Updater.from_environment(prefix=prefix) is None  # no install.json: a developer's checkout
    prefix.mkdir()
    (prefix / "install.json").write_text(json.dumps({"repo": str(tmp_path / "co")}))
    u = Updater.from_environment({"update_channel": "main"}, prefix=prefix)
    assert u.repo == tmp_path / "co" and u.channel == "main"
    monkeypatch.setenv(up.ENV_REPO, str(tmp_path / "other"))
    monkeypatch.setenv(up.ENV_INSTALLER, "/bin/echo 'two words'")
    u = Updater.from_environment(prefix=prefix)
    assert u.repo == tmp_path / "other" and u.installer == ["/bin/echo", "two words"]


def test_unavailable(tmp_path, git_isolated):
    assert Updater(None, tmp_path).check().state == up.UNAVAILABLE
    assert Updater(tmp_path / "missing", tmp_path).check().state == up.UNAVAILABLE
    (tmp_path / "plain").mkdir()
    r = Updater(tmp_path / "plain", tmp_path).check()
    assert r.state == up.UNAVAILABLE and "not a git checkout" in r.detail


def test_restart_handoff(tmp_path):
    path = tmp_path / "restart.json"
    up.save_restart_handoff(path, 4242, "tok", True)
    assert oct(path.stat().st_mode & 0o777) == "0o600"  # it holds the page token
    assert up.take_restart_handoff(path) == {"port": 4242, "token": "tok", "browser_page": True}
    assert not path.exists() and up.take_restart_handoff(path) is None
    up.save_restart_handoff(path, 4242, "tok", False)
    data = json.loads(path.read_text())
    data["at"] -= 3600
    path.write_text(json.dumps(data))
    assert up.take_restart_handoff(path) is None  # stale
    path.write_text('{"port": "x"}')
    assert up.take_restart_handoff(path) is None


def test_describe():
    r = CheckResult(up.AVAILABLE, "Update available: 2 new commits", "a → b", behind=3, commits=[{"hash": "abc1234", "subject": "Fix"}])
    assert r.describe().splitlines() == ["Update available: 2 new commits: a → b", "  abc1234 Fix", "  ... and 2 more"]


# --------------------------------------------------------------------------
# UpdateManager (the app's side)
# --------------------------------------------------------------------------


class Recorder:
    def __init__(self, active=False):
        self.active = active
        self.restarts = 0
        self.prefs = {}

    def restart(self):
        self.restarts += 1


def manager(w, rec, **kw):
    return UpdateManager(
        w.updater(), prefs=lambda: rec.prefs, game_active=lambda: rec.active, restart=rec.restart, restart_delay=0, **kw
    )


def wait_idle(m, timeout=30):
    deadline = time.monotonic() + timeout
    while m.busy:
        assert time.monotonic() < deadline, "the update thread did not finish"
        time.sleep(0.02)
    return m.status()


def test_manager_at_open_installs_and_restarts(update_world):
    w = update_world
    new = w.push()
    rec = Recorder()
    m = manager(w, rec)
    assert m.status()["state"] == up.IDLE
    assert m.auto_enabled()
    assert m.start_auto(delay=0)
    st = wait_idle(m)
    assert st["state"] == up.RESTARTING and rec.restarts == 1
    assert w.head() == new and len(w.calls()) == 1
    assert st["check"]["remote_short"] == new[:7]


def test_manager_waits_for_the_game(update_world):
    w = update_world
    w.push()
    rec = Recorder(active=True)
    m = manager(w, rec)
    m.start_auto(delay=0)
    st = wait_idle(m)
    assert st["state"] == up.INSTALLED and "restart" in st["message"].lower() and rec.restarts == 0
    m.restart_now()
    time.sleep(0.6)
    assert rec.restarts == 1 and m.status()["state"] == up.RESTARTING


def test_manager_auto_off_and_failures(update_world):
    w = update_world
    new = w.push()
    rec = Recorder()
    rec.prefs = {"auto_update": False}
    m = manager(w, rec)
    assert not m.auto_enabled()
    # A failed install is reported, and not retried automatically at the next open.
    w.fail_next()
    assert m.install_now()
    st = wait_idle(m)
    assert st["state"] == up.FAILED and st["failed"]["commit"] == new and str(w.logs) in st["detail"]
    assert any("the build failed (fake)" in line for line in st["log_tail"])
    w.succeed_next()
    m2 = manager(w, rec)
    m2.start_auto(delay=0)
    st = wait_idle(m2)
    assert st["state"] == up.FAILED and len(w.calls()) == 1 and rec.restarts == 0
    # The button retries.
    assert m2.install_now()
    st = wait_idle(m2)
    assert st["state"] == up.RESTARTING and len(w.calls()) == 2


def test_manager_check_now_and_long_poll(update_world):
    w = update_world
    rec = Recorder()
    m = manager(w, rec)
    v = m.status()["version"]
    assert m.check_now()
    m.wait_for_change(v, 10)
    st = wait_idle(m)
    assert st["state"] == up.UP_TO_DATE and st["version"] > v
    t0 = time.monotonic()
    m.wait_for_change(st["version"], 0.3)  # nothing changes: returns after the timeout
    assert time.monotonic() - t0 >= 0.25


def test_manager_sees_an_update_installed_elsewhere(update_world):
    """fogchess-play --update in a terminal while the window is open."""
    w = update_world
    rec = Recorder()
    m = manager(w, rec)
    assert m.status()["state"] == up.IDLE
    new = w.push()
    assert w.updater().install().ok  # "another process"
    st = m.status()
    assert st["state"] == up.INSTALLED and new[:7] in st["detail"]


def test_manager_shows_another_process_updating(update_world):
    w = update_world
    m = manager(w, Recorder())
    with w.updater().lock() as fd:
        assert fd is not None
        assert m.status()["state"] == up.BUSY
    assert m.status()["state"] == up.IDLE


# --------------------------------------------------------------------------
# fogchess-play --update / --check-update
# --------------------------------------------------------------------------


def run_cli(w, *args, env_extra=None):
    env = dict(os.environ)
    env.update(
        FOGCHESS_DATA_DIR=str(w.prefix),
        FOGCHESS_REPO=str(w.checkout),
        FOGCHESS_UPDATE_INSTALLER=" ".join(map(str, w.installer)),
        XDG_DATA_HOME=str(w.tmp / "xdg"),
        HOME=str(w.tmp / "home"),
    )
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "fogchess.play", *args], capture_output=True, text=True, env=env, timeout=120, stdin=subprocess.DEVNULL
    )


def test_cli(update_world, tmp_path):
    w = update_world
    p = run_cli(w, "--check-update")
    assert p.returncode == up.EXIT_OK, p.stdout + p.stderr
    assert "Up to date" in p.stdout
    new = w.push(message="Better opponents")
    p = run_cli(w, "--check-update")
    assert p.returncode == up.EXIT_AVAILABLE, p.stdout + p.stderr
    assert "Update available: 1 new commit" in p.stdout and "Better opponents" in p.stdout
    assert w.calls() == [] and w.head() != new
    p = run_cli(w, "--update")
    assert p.returncode == up.EXIT_OK, p.stdout + p.stderr
    assert "==> Building the engine (fake)" in p.stdout and "The update is installed." in p.stdout
    assert w.head() == new and len(w.calls()) == 1
    assert run_cli(w, "--update").returncode == up.EXIT_OK and len(w.calls()) == 1  # nothing to do
    # failures, local changes, offline, not set up
    w.push(text="v3\n")
    w.fail_next()
    p = run_cli(w, "--update")
    assert p.returncode == up.EXIT_FAILED and "keeps working" in p.stdout, p.stdout + p.stderr
    w.succeed_next()
    (w.checkout / "app.txt").write_text("edit\n")
    git(w.checkout, "reset", "-q", "--hard", "HEAD~1")  # back before the failed fast-forward
    (w.checkout / "app.txt").write_text("edit\n")
    assert run_cli(w, "--update").returncode == up.EXIT_NOT_UPDATING
    git(w.checkout, "checkout", "--", "app.txt")
    git(w.checkout, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    assert run_cli(w, "--check-update").returncode == up.EXIT_CANNOT_CHECK
    p = run_cli(w, "--check-update", env_extra={"FOGCHESS_DATA_DIR": str(tmp_path / "empty")})
    assert p.returncode == up.EXIT_NOT_UPDATING and "not set up" in p.stdout


# -- restarting without the launcher's loop (the macOS launcher execs Python)


def test_restart_without_launcher_executes_itself(monkeypatch):
    from fogchess.play import app

    calls = []
    monkeypatch.setattr(app.os, "execv", lambda path, argv: calls.append((path, argv)))
    monkeypatch.delenv("FOGCHESS_LAUNCHER", raising=False)
    app._restart_without_launcher(["--models", "/m", "--app-icon", "/i.icns"])
    assert calls == [(sys.executable, [sys.executable, "-m", "fogchess.play", "--models", "/m", "--app-icon", "/i.icns"])]

    calls.clear()
    monkeypatch.setenv("FOGCHESS_LAUNCHER", "1")  # the Linux launcher's loop restarts it instead
    app._restart_without_launcher(["--browser"])
    assert calls == []


def test_restart_without_launcher_survives_exec_failure(monkeypatch):
    from fogchess.play import app

    def boom(path, argv):
        raise OSError("no such file")

    monkeypatch.setattr(app.os, "execv", boom)
    monkeypatch.delenv("FOGCHESS_LAUNCHER", raising=False)
    app._restart_without_launcher([])  # logs and returns; the app then exits
