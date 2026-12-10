"""Drives the real GUI page in headless Chromium (Playwright for Node.js):
click-click and drag-and-drop moves, legal-move highlights, fog rendering,
a game played to the end, the fog lifting, the replay with the keyboard,
the promotion picker and castling. Skipped when Node.js or its
``playwright`` module is missing.

To regenerate the documentation screenshots (docs/screenshots/)::

    python -m fogchess.play --no-open --min-think 0 &      # prints the URL
    NODE_PATH=$(npm root -g) node python/tests/e2e/gui_e2e.js URL --screenshots docs/screenshots
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

E2E = Path(__file__).resolve().parent / "e2e" / "gui_e2e.js"


def _node_env():
    node = shutil.which("node")
    if node is None:
        return None
    env = dict(os.environ)
    try:
        root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        root = ""
    if root:
        env["NODE_PATH"] = os.pathsep.join(p for p in (env.get("NODE_PATH", ""), root) if p)
    probe = subprocess.run([node, "-e", "require('playwright')"], env=env, capture_output=True, timeout=60)
    return (node, env) if probe.returncode == 0 else None


NODE = _node_env()


@pytest.mark.skipif(NODE is None, reason="needs Node.js with the playwright module")
def test_gui_end_to_end(tmp_path):
    node, env = NODE
    server_env = dict(os.environ, FOGCHESS_DATA_DIR=str(tmp_path / "data"))
    proc = subprocess.Popen(
        [sys.executable, "-m", "fogchess.play", "--no-open", "--min-think", "0", "--models", str(tmp_path / "models")],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=server_env,
    )
    try:
        url = None
        for _ in range(50):
            line = proc.stdout.readline()
            m = re.search(r"(http://127\.0\.0\.1:\d+/\?token=\S+)", line or "")
            if m:
                url = m.group(1)
                break
        assert url, "the server did not print its URL"
        out = subprocess.run([node, str(E2E), url], env=env, capture_output=True, text=True, timeout=600)
        print(out.stdout[-4000:], out.stderr[-4000:])
        assert out.returncode == 0, out.stderr or out.stdout
        assert "[e2e] OK" in out.stdout
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
