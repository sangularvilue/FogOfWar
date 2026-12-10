"""Tests for installer/: the parts that can run on Linux.

The macOS installer cannot run here, so it is checked piecewise: bash
syntax, shellcheck (when installed), a --dry-run, the .app bundle it writes
(Info.plist parsed with plistlib, the launcher run against a stub Python)
and the icon renderer. The Linux installer shares installer/common.sh; a
real install into a temp dir is opt-in (FOGCHESS_TEST_INSTALL=1) because it
downloads packages and builds the wheel.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INSTALLER = REPO / "installer"
MAC = INSTALLER / "macos"
LINUX = INSTALLER / "linux"
SCRIPTS = [
    INSTALLER / "common.sh",
    MAC / "install.sh",
    MAC / "uninstall.sh",
    MAC / "update.sh",
    LINUX / "install.sh",
    LINUX / "uninstall.sh",
]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def bash(script: str, *args: str, env=None, cwd=None, check=True) -> subprocess.CompletedProcess:
    full_env = {**os.environ, "NO_COLOR": "1", **(env or {})}
    p = subprocess.run(
        ["bash", "-c", script, "_", *args],
        capture_output=True,
        text=True,
        env=full_env,
        cwd=cwd or REPO,
        stdin=subprocess.DEVNULL,
        timeout=600,
    )
    if check and p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
    return p


def test_scripts_parse_and_are_executable():
    for s in SCRIPTS:
        subprocess.run(["bash", "-n", str(s)], check=True)
        if s.name != "common.sh":
            assert os.access(s, os.X_OK), f"{s} is not executable"
            assert s.read_text().startswith("#!/usr/bin/env bash\n")
            assert "set -euo pipefail" in s.read_text()


def test_shellcheck():
    sc = os.environ.get("SHELLCHECK") or shutil.which("shellcheck")
    if not sc:
        pytest.skip("shellcheck not installed (pip install shellcheck-py)")
    subprocess.run([sc, "-x", "-S", "style", *map(str, SCRIPTS)], check=True, cwd=REPO)


def test_no_bash4_only_syntax():
    """macOS runs these with /bin/bash 3.2: no associative arrays, case
    modification, mapfile/readarray, &>> or |&."""
    import re

    bad = re.compile(r"declare -A|local -A|\$\{[A-Za-z_]+(,,|\^\^)|\bmapfile\b|\breadarray\b|&>>|\|&")
    for s in SCRIPTS:
        for n, line in enumerate(s.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            assert not bad.search(line), f"{s.name}:{n}: {line}"


def test_macos_dry_run_changes_nothing(tmp_path):
    prefix, apps = tmp_path / "Application Support", tmp_path / "Apps"
    p = bash('"$1" --dry-run --yes --prefix "$2" --app-dir "$3"', str(MAC / "install.sh"), str(prefix), str(apps))
    out = p.stdout
    assert "This is not macOS" in p.stderr or sys.platform == "darwin"
    for expected in ("-m venv", "maturin build --release", "--force-reinstall --no-deps", "pywebview", "torch", "Info.plist", "MacOS/fogchess", "Done."):
        assert expected in out, expected
    assert not prefix.exists() and not apps.exists()
    p = bash('"$1" --dry-run --yes --no-nn --prefix "$2" --app-dir "$3"', str(MAC / "install.sh"), str(prefix), str(apps))
    assert "torch" not in p.stdout.replace("PyTorch skipped", "")


def test_macos_install_rejects_bad_options(tmp_path):
    p = bash('"$1" --frobnicate', str(MAC / "install.sh"), check=False)
    assert p.returncode != 0 and "unknown option" in p.stderr
    for prefix in ("/", "//", "/tmp", os.path.expanduser("~"), "/tmp/../etc"):
        p = bash('"$1" --dry-run --yes --prefix "$2"', str(MAC / "install.sh"), prefix, check=False)
        assert p.returncode != 0 and "not a good place" in p.stderr, prefix
    assert "Usage:" in bash('"$1" --help', str(MAC / "install.sh")).stdout


def make_bundle(tmp_path: Path) -> Path:
    bash(
        'FOGCHESS_INSTALLER_LIB=1 . "$1"; parse_args --prefix "$2" --app-dir "$3"; make_app_bundle "$APP" 1.2.3',
        str(MAC / "install.sh"),
        str(tmp_path / "pre fix"),
        str(tmp_path / "Apps"),
    )
    return tmp_path / "Apps" / "Fog of War Chess.app"


def test_macos_app_bundle(tmp_path):
    app = make_bundle(tmp_path)
    with open(app / "Contents" / "Info.plist", "rb") as f:
        info = plistlib.load(f)
    assert info["CFBundleExecutable"] == "fogchess"
    assert info["CFBundleName"] == info["CFBundleDisplayName"] == "Fog of War Chess"
    assert info["CFBundlePackageType"] == "APPL"
    assert info["CFBundleShortVersionString"] == info["CFBundleVersion"] == "1.2.3"
    assert info["CFBundleIdentifier"].count(".") >= 2
    assert info["LSMinimumSystemVersion"] == "11.0"
    assert info["NSHighResolutionCapable"] is True
    launcher = app / "Contents" / "MacOS" / "fogchess"
    assert os.access(launcher, os.X_OK)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    # Idempotent: a second run rewrites the same files.
    before = launcher.read_text()
    make_bundle(tmp_path)
    assert launcher.read_text() == before


def test_macos_launcher_runs_the_venv_python(tmp_path):
    """Runs the generated launcher against a stub 'venv/bin/python' that
    records how it was called."""
    app = make_bundle(tmp_path)
    prefix = tmp_path / "pre fix"
    stub = prefix / "venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    record = tmp_path / "record.txt"
    stub.write_text(
        "#!/bin/bash\n"
        f'{{ pwd; echo "$FOGCHESS_DATA_DIR"; echo "$FOGCHESS_REPO"; printf "%s\\n" "$@"; }} > "{record}"\n'
        'echo "stub output"; echo "stub error" >&2\n'
    )
    stub.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    launcher = app / "Contents" / "MacOS" / "fogchess"
    env = {**os.environ, "HOME": str(home)}
    for _ in range(2):  # the second run rotates the log
        subprocess.run([str(launcher), "-psn_0_4242", "--browser"], check=True, env=env, cwd=tmp_path)
    lines = record.read_text().splitlines()
    assert lines[0] == str(home)
    assert lines[1] == str(prefix)
    assert lines[2] == str(REPO)
    assert lines[3:] == [
        "-m",
        "fogchess.play",
        "--models",
        str(prefix / "models"),
        "--app-icon",
        str(app / "Contents" / "MacOS" / ".." / "Resources" / "AppIcon.icns"),
        "--browser",
    ]
    logs = home / "Library" / "Logs" / "FogOfWarChess"
    assert (logs / "fogchess-play.log").read_text() == "stub output\nstub error\n"
    assert (logs / "fogchess-play.log.1").exists()


def png_size(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_icon_renderer(tmp_path):
    pytest.importorskip("numpy")
    subprocess.run(
        [sys.executable, str(MAC / "make_icon.py"), "--png", str(tmp_path / "i.png"), "--size", "64", "--iconset", str(tmp_path / "AppIcon.iconset")],
        check=True,
    )
    assert png_size(tmp_path / "i.png") == (64, 64)
    names = sorted(p.name for p in (tmp_path / "AppIcon.iconset").iterdir())
    assert len(names) == 10 and "icon_512x512@2x.png" in names
    assert png_size(tmp_path / "AppIcon.iconset" / "icon_512x512@2x.png") == (1024, 1024)
    assert png_size(tmp_path / "AppIcon.iconset" / "icon_16x16.png") == (16, 16)
    # Transparent corners, opaque middle.
    sys.path.insert(0, str(MAC))
    try:
        import make_icon
    finally:
        sys.path.remove(str(MAC))
    img = make_icon.render(128)
    assert img[0, 0, 3] == 0 and img[64, 64, 3] == 255


def test_remove_refuses_dangerous_paths(tmp_path):
    for bad in ("/", "//etc", "/etc", "relative/dir", os.path.expanduser("~"), str(tmp_path / ".." / "x")):
        p = bash('. "$1"; remove "$2"', str(INSTALLER / "common.sh"), bad, check=False)
        assert p.returncode != 0 and "refusing" in p.stderr, bad
    victim = tmp_path / "a" / "b"
    victim.mkdir(parents=True)
    bash('. "$1"; FOG_DRY_RUN=1 remove "$2"', str(INSTALLER / "common.sh"), str(victim) + "/")
    assert victim.exists()
    bash('. "$1"; remove "$2"', str(INSTALLER / "common.sh"), str(victim) + "/")
    assert not victim.exists()


def test_ask_takes_the_default_without_a_terminal():
    common = str(INSTALLER / "common.sh")
    assert bash('. "$1"; ask "Go?" y', common, check=False).returncode == 0
    assert bash('. "$1"; ask "Go?" n', common, check=False).returncode == 1
    assert bash('. "$1"; FOG_YES=1; ask "Go?" n', common, check=False).returncode == 1


def test_find_python_skips_unusable_candidates(tmp_path):
    old = tmp_path / "python2"
    old.write_text("#!/bin/sh\necho '2.7.18 x86_64'\nexit 3\n")
    old.chmod(0o755)
    p = bash(
        '. "$1"; find_python "" "$2" /nonexistent/python3 "$3"; echo "chose=$PYTHON $PYTHON_VERSION"',
        str(INSTALLER / "common.sh"),
        str(old),
        sys.executable,
    )
    assert f"skipping {old}: Python 2.7.18 is too old" in p.stdout
    assert f"chose={sys.executable} {sys.version_info.major}.{sys.version_info.minor}" in p.stdout
    p = bash('. "$1"; find_python wrongarch "$2"', str(INSTALLER / "common.sh"), sys.executable, check=False)
    assert p.returncode == 1 and "not wrongarch" in p.stdout


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux installer")
def test_linux_dry_run(tmp_path):
    p = bash(
        '"$1" --dry-run --yes --no-nn --prefix "$2" --bin-dir "$3"',
        str(LINUX / "install.sh"),
        str(tmp_path / "prefix"),
        str(tmp_path / "bin"),
        env={"XDG_DATA_HOME": str(tmp_path / "share")},
    )
    assert "maturin build --release" in p.stdout and "fogchess-play.desktop" in p.stdout
    assert not any(tmp_path.iterdir())


@pytest.mark.skipif(os.environ.get("FOGCHESS_TEST_INSTALL") != "1", reason="set FOGCHESS_TEST_INSTALL=1 (downloads + builds)")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux installer")
def test_linux_install_for_real(tmp_path):
    prefix, bin_dir, share = tmp_path / "pre fix", tmp_path / "bin", tmp_path / "share"
    env = {"XDG_DATA_HOME": str(share)}
    args = (str(LINUX / "install.sh"), str(prefix), str(bin_dir))
    bash('"$1" --yes --no-nn --prefix "$2" --bin-dir "$3"', *args, env=env)
    out = bash('"$1" --yes --no-nn --prefix "$2" --bin-dir "$3"', *args, env=env).stdout  # idempotent
    assert "ok virtual environment" in out
    cmd = bin_dir / "fogchess-play"
    assert "usage" in subprocess.run([str(cmd), "--help"], capture_output=True, text=True, check=True).stdout.lower()
    assert (share / "applications" / "fogchess-play.desktop").exists()
    bash('"$1" --yes --prefix "$2" --bin-dir "$3"', str(LINUX / "uninstall.sh"), str(prefix), str(bin_dir), env=env)
    assert not cmd.exists() and not (prefix / "venv").exists()


def _snapshot_repo(dest: Path) -> None:
    """A git repo whose one commit is this working tree as it is now
    (tracked and untracked files, minus the ignored ones)."""
    files = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "-z", "-c", "-o", "--exclude-standard"], capture_output=True, check=True
    ).stdout.decode().split("\0")
    dest.mkdir(parents=True)
    for name in filter(None, files):
        src = REPO / name
        if src.is_file() and not src.is_symlink():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name)
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "snapshot"]):
        subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True)


@pytest.mark.skipif(os.environ.get("FOGCHESS_TEST_INSTALL") != "1", reason="set FOGCHESS_TEST_INSTALL=1 (downloads + builds)")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux installer")
def test_linux_update_for_real(tmp_path, git_isolated):
    """The whole update path with the real Linux installer: install from a
    clone of a fake origin (on main), push a commit to origin/stable, run
    `fogchess-play --update`: the clone switches to stable, the new code is
    built and installed. Then a broken commit: the update fails and the
    installed app keeps working. Set CARGO_TARGET_DIR to reuse a build."""
    from conftest import git

    src = tmp_path / "src"
    _snapshot_repo(src)
    origin = tmp_path / "origin.git"
    git(tmp_path, "clone", "-q", "--bare", str(src), str(origin))
    git(src, "remote", "add", "origin", str(origin))
    git(src, "push", "-q", "origin", "main:stable")
    checkout = tmp_path / "checkout"
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    prefix, bin_dir = tmp_path / "prefix", tmp_path / "bin"
    env = {
        **os.environ,
        "NO_COLOR": "1",
        "XDG_DATA_HOME": str(tmp_path / "share"),
        "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "1"),
        "CARGO_TARGET_DIR": os.environ.get("CARGO_TARGET_DIR", str(tmp_path / "target")),
    }
    for k in ("FOGCHESS_DATA_DIR", "FOGCHESS_REPO", "VIRTUAL_ENV"):
        env.pop(k, None)

    def run(*cmd, ok=(0,)):
        p = subprocess.run([str(c) for c in cmd], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
        assert p.returncode in ok, f"{cmd} -> {p.returncode}\n{p.stdout[-6000:]}\n{p.stderr[-4000:]}"
        return p

    run(checkout / "installer" / "linux" / "install.sh", "--yes", "--no-nn", "--no-desktop", "--prefix", prefix, "--bin-dir", bin_dir)
    play = bin_dir / "fogchess-play"
    py = prefix / "venv" / "bin" / "python"
    rec = __import__("json").loads((prefix / "install.json").read_text())
    assert rec["commit"] == git(checkout, "rev-parse", "HEAD") and rec["repo"] == str(checkout)
    assert run(play, "--check-update").returncode == 0  # up to date

    # A new commit on stable.
    paths_py = src / "python" / "fogchess" / "play" / "paths.py"
    paths_py.write_text(paths_py.read_text() + '\nE2E_MARK = "update-1"\n')
    git(src, "commit", "-q", "-am", "Mark the update")
    git(src, "push", "-q", "origin", "main:stable")
    new = git(src, "rev-parse", "HEAD")
    p = run(play, "--check-update", ok=(100,))
    assert "1 new commit" in p.stdout and "Mark the update" in p.stdout, p.stdout
    p = run(play, "--update")
    assert "switch" in p.stdout and "Installing fogchess" in p.stdout, p.stdout
    assert git(checkout, "rev-parse", "--abbrev-ref", "HEAD") == "stable"
    assert run(py, "-c", "from fogchess.play import paths; print(paths.E2E_MARK)").stdout.strip() == "update-1"
    assert __import__("json").loads((prefix / "install.json").read_text())["commit"] == new
    assert run(play, "--check-update").returncode == 0

    # A broken commit: the update fails, the installed app keeps working.
    upd = src / "python" / "fogchess" / "play" / "updater.py"
    upd.write_text(upd.read_text() + "\ndef broken(:\n")
    git(src, "commit", "-q", "-am", "Break the app")
    git(src, "push", "-q", "origin", "main:stable")
    p = run(play, "--update", ok=(1,))
    assert "was not changed" in p.stdout + p.stderr, p.stdout
    assert run(py, "-c", "from fogchess.play import paths, updater; print(paths.E2E_MARK)").stdout.strip() == "update-1"
    p = run(play, "--check-update", ok=(100,))
    assert "failed before" in p.stdout, p.stdout
    assert __import__("json").loads((prefix / "install.json").read_text())["commit"] == new


# --------------------------------------------------------------------------
# Updates: the launchers' restart loop, install.json, the safe build order
# --------------------------------------------------------------------------

RESTART = 75


def stub_python(path: Path, body: str) -> Path:
    """A fake venv/bin/python (the launchers run `$PY -m fogchess.play ...`).
    ``$STUB_DIR`` is the folder it lives in, for counters and markers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/bash\nSTUB_DIR="{path.parent}"\n' + body)
    path.chmod(0o755)
    return path


# Exits 75 the first time (an update was installed), then 0.
RESTART_ONCE = """
n=$(cat "$STUB_DIR/count" 2>/dev/null || echo 0)
n=$((n + 1)); echo $n > "$STUB_DIR/count"
echo "run $n launcher=$FOGCHESS_LAUNCHER args=$*"
[ $n -eq 1 ] && exit 75
exit 0
"""


def count(stub: Path) -> int:
    f = stub.parent / "count"
    return int(f.read_text()) if f.exists() else 0


def mac_launcher(tmp_path: Path):
    app = make_bundle(tmp_path)
    return app / "Contents" / "MacOS" / "fogchess", tmp_path / "pre fix" / "venv" / "bin" / "python"


def run_launcher(launcher: Path, tmp_path: Path, *args: str, timeout=60) -> subprocess.CompletedProcess:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {**os.environ, "HOME": str(home)}
    env.pop("FOGCHESS_LAUNCHER", None)
    return subprocess.run([str(launcher), *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=timeout)


def mac_log(tmp_path: Path) -> str:
    return (tmp_path / "home" / "Library" / "Logs" / "FogOfWarChess" / "fogchess-play.log").read_text()


def test_macos_launcher_becomes_the_app(tmp_path):
    """The macOS launcher replaces itself (exec) with the venv's Python, so the
    app's process is the bundle's (one Dock icon). It does not set
    FOGCHESS_LAUNCHER: after an update the app executes itself again."""
    launcher, py = mac_launcher(tmp_path)
    stub_python(py, 'echo "pid=$$ ppid=$PPID launcher=${FOGCHESS_LAUNCHER:-unset} args=$*"\nexit 7\n')
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home)}
    env.pop("FOGCHESS_LAUNCHER", None)
    proc = subprocess.Popen([str(launcher), "--browser", "-psn_0_123"], env=env, cwd=tmp_path)
    assert proc.wait(timeout=60) == 7  # the app's exit code is the bundle's
    log = mac_log(tmp_path)
    assert f"pid={proc.pid} " in log, log  # exec: same process
    assert "launcher=unset" in log and "--browser" in log and "-psn_" not in log


def linux_launcher(tmp_path: Path) -> Path:
    bash(
        'FOGCHESS_INSTALLER_LIB=1 . "$1"; parse_args --prefix "$2" --bin-dir "$3" --no-desktop; write_launchers',
        str(LINUX / "install.sh"),
        str(tmp_path / "pre fix"),
        str(tmp_path / "bin"),
    )
    return tmp_path / "bin" / "fogchess-play"


def test_linux_launcher_exit_codes_and_restart_loop_guard(tmp_path):
    launcher = linux_launcher(tmp_path)
    py = tmp_path / "pre fix" / "venv" / "bin" / "python"
    stub_python(py, 'n=$(cat "$STUB_DIR/count" 2>/dev/null || echo 0); echo $((n + 1)) > "$STUB_DIR/count"\nexit 3\n')
    assert run_launcher(launcher, tmp_path).returncode == 3 and count(py) == 1  # passed on, no restart
    (py.parent / "count").unlink()
    stub_python(py, 'n=$(cat "$STUB_DIR/count" 2>/dev/null || echo 0); echo $((n + 1)) > "$STUB_DIR/count"\nexit 75\n')
    p = run_launcher(launcher, tmp_path)
    assert p.returncode == 1 and count(py) == 3  # always asking to restart: gives up
    assert "keeps asking to be restarted" in p.stderr


@pytest.mark.parametrize("how", ["mv", "in-place"])
def test_linux_launcher_survives_being_rewritten(tmp_path, how):
    """The update rewrites the launcher while it runs. Replaced by mv (what
    write_file does) or even overwritten in place, the running loop goes on."""
    launcher = linux_launcher(tmp_path)
    py = tmp_path / "pre fix" / "venv" / "bin" / "python"
    if how == "mv":
        rewrite = f'printf "#!/bin/bash\\nexit 42\\n" > "{launcher}.new"; chmod 755 "{launcher}.new"; mv -f "{launcher}.new" "{launcher}"'
    else:
        rewrite = f'printf "#!/bin/bash\\necho garbage; exit 42\\n" > "{launcher}"'
    stub_python(py, f'n=$(cat "$STUB_DIR/count" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$STUB_DIR/count"\n'
                    f'if [ $n -eq 1 ]; then {rewrite}; exit 75; fi\nexit 0\n')
    p = run_launcher(launcher, tmp_path)
    assert p.returncode == 0 and count(py) == 2, (p.returncode, p.stdout, p.stderr)
    assert "garbage" not in p.stdout
    assert run_launcher(launcher, tmp_path).returncode == 42  # the new file is used from the next start


@pytest.mark.parametrize("kind", ["macos", "linux"])
def test_launchers_are_one_block(tmp_path, kind):
    """All code is inside one { ...; exit; } block, so bash never reads the
    file again after it started running it."""
    launcher = mac_launcher(tmp_path)[0] if kind == "macos" else linux_launcher(tmp_path)
    code = [ln for ln in launcher.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    assert code[0] == "{" and code[-2:] == ["exit", "}"], code[:2] + code[-2:]
    subprocess.run(["bash", "-n", str(launcher)], check=True)


def test_linux_launcher_passes_sigterm_on(tmp_path):
    import signal
    import time

    launcher = linux_launcher(tmp_path)
    py = stub_python(tmp_path / "pre fix" / "venv" / "bin" / "python", 'echo $$ > "$STUB_DIR/pid"\nexec sleep 60\n')
    (tmp_path / "home").mkdir()
    env = {**os.environ, "HOME": str(tmp_path / "home")}
    proc = subprocess.Popen([str(launcher)], env=env, cwd=tmp_path)
    pid_file = py.parent / "pid"
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.05)
    child = int(pid_file.read_text())
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == 143
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the app process outlived its launcher")


def test_linux_launcher_restarts_after_an_update(tmp_path):
    launcher = linux_launcher(tmp_path)
    py = stub_python(tmp_path / "pre fix" / "venv" / "bin" / "python", RESTART_ONCE + "")
    p = run_launcher(launcher, tmp_path, "--port", "8123")
    assert p.returncode == 0, p.stderr
    assert count(py) == 2
    assert "run 1 launcher=1 args=-m fogchess.play --models" in p.stdout and "--port 8123" in p.stdout
    assert "restarting (an update was installed)" in p.stderr
    (py.parent / "count").unlink()
    assert run_launcher(launcher, tmp_path).returncode == 0 and count(py) == 2  # no arguments (bash 3.2 + set -u safe)


def test_generated_launchers_pass_shellcheck(tmp_path):
    sc = os.environ.get("SHELLCHECK") or shutil.which("shellcheck")
    if not sc:
        pytest.skip("shellcheck not installed (pip install shellcheck-py)")
    mac, _ = mac_launcher(tmp_path / "m")
    lin = linux_launcher(tmp_path / "l")
    subprocess.run([sc, "-S", "style", str(mac), str(lin)], check=True)


def test_bundle_is_a_regular_app(tmp_path):
    """The launcher becomes the app's Python (exec), so the bundle is a
    normal Dock app (no LSUIElement)."""
    with open(make_bundle(tmp_path) / "Contents" / "Info.plist", "rb") as f:
        assert "LSUIElement" not in plistlib.load(f)


def test_install_record(tmp_path):
    venv = tmp_path / "pre fix" / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    bash(
        'FOGCHESS_INSTALLER_LIB=1 . "$1"; parse_args --prefix "$2" --bin-dir "$3" --no-nn --webview --python "$4"; '
        'find_python "" "$PYTHON_ARG"; PYTHON_VERSION=x; pick_python >/dev/null; '
        'write_install_record "$PREFIX" "$VENV" "$REPO" linux "${RECORD_ARGS[@]}"',
        str(LINUX / "install.sh"),
        str(tmp_path / "pre fix"),
        str(tmp_path / "bin"),
        sys.executable,
    )
    import json

    rec = json.loads((tmp_path / "pre fix" / "install.json").read_text())
    assert rec["platform"] == "linux" and rec["repo"] == str(REPO) and rec["schema"] == 1
    assert rec["args"] == ["--prefix", str(tmp_path / "pre fix"), "--bin-dir", str(tmp_path / "bin"), "--no-nn", "--webview", "--python", sys.executable]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert rec["commit"] == (head or None) and isinstance(rec["dirty"], bool)
    # macOS records its own options
    bash(
        'FOGCHESS_INSTALLER_LIB=1 . "$1"; parse_args --prefix "$2" --app-dir "$3"; '
        'write_install_record "$PREFIX" "$4" "$REPO" macos "${RECORD_ARGS[@]}"',
        str(MAC / "install.sh"),
        str(tmp_path / "pre fix"),
        str(tmp_path / "Apps"),
        str(venv),
    )
    rec = json.loads((tmp_path / "pre fix" / "install.json").read_text())
    assert rec["platform"] == "macos" and rec["args"] == ["--prefix", str(tmp_path / "pre fix"), "--app-dir", str(tmp_path / "Apps")]


def test_update_mode_builds_before_replacing_anything(tmp_path):
    """--update --no-pull (what the app's updater runs): no git pull; the new
    wheel is built and tested before pip touches the venv."""
    prefix, apps = tmp_path / "p", tmp_path / "a"
    out = bash('"$1" --dry-run --yes --update --no-pull --prefix "$2" --app-dir "$3"', str(MAC / "install.sh"), str(prefix), str(apps)).stdout
    assert "pull --ff-only" not in out
    order = ["maturin build --release", "Testing the new build", "--upgrade pip", "--force-reinstall --no-deps", "install.json"]
    pos = [out.index(x) for x in order]
    assert pos == sorted(pos), dict(zip(order, pos))
    assert "--no-pull" in bash('"$1" --help', str(MAC / "install.sh")).stdout
    assert "--no-pull" in bash('"$1" --help', str(LINUX / "install.sh"), check=False).stdout


# A fake venv/bin/python for the wheel steps: `-m pip install ... WHEEL`
# records the wheel as installed; `-` (the smoke check) fails when the
# installed (or the PYTHONPATH-tested) wheel's name contains "bad".
FAKE_VENV_PY = r"""
log="$STUB_DIR/calls"
if [ "$1" = -m ] && [ "$2" = pip ]; then
    for last in "$@"; do :; done
    echo "pip $(basename "$last")" >> "$log"
    basename "$last" > "$STUB_DIR/installed"
    exit 0
fi
if [ "$1" = -c ]; then  # unpack the wheel: just remember its name
    basename "$3" > "$4/wheel-name"; echo "unpack $(basename "$3")" >> "$log"; exit 0
fi
if [ "$1" = - ]; then
    cat >/dev/null
    if [ -n "$2" ]; then name=$(cat "$2/wheel-name"); else name=$(cat "$STUB_DIR/installed"); fi
    echo "smoke $name" >> "$log"
    case $name in *bad*) echo "ImportError: broken build" >&2; exit 1 ;; esac
    exit 0
fi
echo "unexpected: $*" >> "$log"; exit 9
"""


def wheel_steps(tmp_path: Path, script: str, *args: str):
    venv = tmp_path / "venv"
    stub_python(venv / "bin" / "python", FAKE_VENV_PY)
    p = bash('. "$1"; VENV=$2; KEEP=$3; shift 3; ' + script, str(INSTALLER / "common.sh"), str(venv), str(tmp_path / "keep"), *args, check=False)
    calls = (venv / "bin" / "calls").read_text().splitlines() if (venv / "bin" / "calls").exists() else []
    if (venv / "bin" / "calls").exists():
        (venv / "bin" / "calls").unlink()
    return p, calls


def test_a_broken_build_is_never_installed(tmp_path):
    bad = tmp_path / "fogchess-0.1.0-bad.whl"
    bad.write_bytes(b"zip")
    p, calls = wheel_steps(tmp_path, 'test_wheel "$VENV" "$1"', str(bad))
    assert p.returncode != 0 and "the installed version was not changed" in p.stderr
    assert calls == ["unpack fogchess-0.1.0-bad.whl", "smoke fogchess-0.1.0-bad.whl"]  # pip never ran


def test_install_wheel_keeps_the_last_good_wheel_and_goes_back_to_it(tmp_path):
    keep = tmp_path / "keep"
    good1, good2, bad = (tmp_path / n for n in ("fogchess-1-good.whl", "fogchess-2-good.whl", "fogchess-3-bad.whl"))
    for f in (good1, good2, bad):
        f.write_bytes(b"zip")
    p, calls = wheel_steps(tmp_path, 'install_wheel "$VENV" "$1" "$KEEP"', str(good1))
    assert p.returncode == 0, p.stderr
    assert calls == ["pip fogchess-1-good.whl", "smoke fogchess-1-good.whl"]
    assert sorted(x.name for x in keep.iterdir()) == ["fogchess-1-good.whl"]
    # Installed but broken (passed test_wheel somehow): back to the kept wheel.
    p, calls = wheel_steps(tmp_path, 'install_wheel "$VENV" "$1" "$KEEP"', str(bad))
    assert p.returncode != 0 and "Going back to the previous version" in p.stderr
    assert calls == ["pip fogchess-3-bad.whl", "smoke fogchess-3-bad.whl", "pip fogchess-1-good.whl"]
    assert sorted(x.name for x in keep.iterdir()) == ["fogchess-1-good.whl"]
    p, calls = wheel_steps(tmp_path, 'install_wheel "$VENV" "$1" "$KEEP"', str(good2))
    assert p.returncode == 0 and sorted(x.name for x in keep.iterdir()) == ["fogchess-2-good.whl"]


HOLD_LOCK = r"""
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)
fcntl.flock(fd, fcntl.LOCK_EX)
print("held", flush=True)
sys.stdin.read()
"""


def lock_is_free(path: Path) -> bool:
    import fcntl

    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def test_installer_takes_the_update_lock(tmp_path):
    """An installer run by hand (update.sh) never runs at the same time as
    the app's updater: it takes <prefix>/update.lock, or stops."""
    prefix = tmp_path / "prefix"
    lock = prefix / "update.lock"
    take = '. "$1"; take_update_lock "$2" "$3"; echo locked; '
    # Held for as long as the installer runs (the python that took it has exited).
    p = bash(take + '"$3" -c "$4" "$2/update.lock"',
             str(INSTALLER / "common.sh"), str(prefix), sys.executable,
             "import fcntl, os, sys\nfd = os.open(sys.argv[1], os.O_RDWR)\n"
             "try:\n    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\nexcept OSError:\n    print('busy')\n")
    assert p.stdout.split() == ["locked", "busy"], p
    assert lock_is_free(lock)  # ... and released when it exits
    # Someone else (the app's updater) holds it: stop, change nothing.
    holder = subprocess.Popen([sys.executable, "-c", HOLD_LOCK, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        p = bash(take, str(INSTALLER / "common.sh"), str(prefix), sys.executable, check=False)
        assert p.returncode == 1 and "installing an update right now" in p.stderr and "locked" not in p.stdout
        # ... unless it is that updater's own installer.
        p = bash(take, str(INSTALLER / "common.sh"), str(prefix), sys.executable, env={"FOGCHESS_UPDATE_LOCKED": "1"})
        assert p.stdout.split() == ["locked"]
    finally:
        holder.stdin.close()
        holder.wait(10)
    # dry runs change nothing
    other = tmp_path / "other"
    bash('FOG_DRY_RUN=1; ' + take, str(INSTALLER / "common.sh"), str(other), sys.executable)
    assert not other.exists()
