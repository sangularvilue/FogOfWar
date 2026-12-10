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


UPDATE_E2E = Path(__file__).resolve().parent / "e2e" / "update_e2e.js"


@pytest.mark.skipif(NODE is None, reason="needs Node.js with the playwright module")
def test_update_ui_end_to_end(tmp_path, update_world, monkeypatch):
    """The Updates card and banner in a real browser, against a temporary
    git origin and a fake installer; then the restart: the test starts the
    "new version" on the same port and token, and the open page reloads."""
    import json
    import time

    from fogchess.play.opponents import Catalog
    from fogchess.play.server import PlayServer
    from fogchess.play.updater import UpdateManager, take_restart_handoff

    node, env = NODE
    w = update_world
    w.push(message="Sharper engine")
    w.fake.write_text("import time\ntime.sleep(1.5)\n" + w.fake.read_text())  # slow enough to see "Updating…"
    data = tmp_path / "data"
    monkeypatch.setenv("FOGCHESS_DATA_DIR", str(data))

    def serve(port=0, token=None):
        srv = PlayServer(Catalog(models_dir=tmp_path / "models", repo_root=None), port=port, token=token,
                         min_think=0, prefs_file=data / "prefs.json")
        srv.ui_mode = "browser"
        srv.updates = UpdateManager(w.updater(), prefs=srv.load_prefs, game_active=srv.game_active,
                                    restart=srv.restart, restart_delay=0.3)
        return srv.start()

    srv = serve()
    shots = os.environ.get("FOGCHESS_E2E_SHOTS")
    cmd = [node, str(UPDATE_E2E), srv.url] + (["--screenshots", shots] if shots else [])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    srv2 = None
    try:
        deadline = time.monotonic() + 120
        while not srv.quit_event.wait(0.2):
            assert proc.poll() is None, proc.stdout.read()
            assert time.monotonic() < deadline, "the page never asked to restart"
        assert srv.exit_code == 75
        handoff = take_restart_handoff(data / "restart.json")
        assert handoff and handoff["port"] == srv.port and handoff["token"] == srv.token and handoff["browser_page"]
        srv.close()
        srv2 = serve(handoff["port"], handoff["token"])  # what the launcher's loop does
        out, _ = proc.communicate(timeout=120)
        print(out[-4000:])
        assert proc.returncode == 0 and "[update-e2e] OK" in out, out
        assert len(w.calls()) == 1 and json.loads((data / "prefs.json").read_text())["auto_update"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
        srv.close()
        if srv2 is not None:
            srv2.close()
