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
