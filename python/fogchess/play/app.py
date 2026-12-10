"""``python -m fogchess.play`` / ``fogchess-play``: start the GUI.

Starts the local server (:mod:`fogchess.play.server`) on 127.0.0.1 and
shows the page:

* in a native window if ``pywebview`` is installed (WKWebView on macOS) —
  closing the window stops the app;
* otherwise (or with ``--browser``) in the default web browser — the app
  then runs until Ctrl-C or the page's "Quit" button;
* ``--no-open`` only serves (prints the URL).

Updates (see :mod:`fogchess.play.updater`): an installed copy checks for an
update in the background after it opens and, if "Install updates
automatically" is on, installs it and restarts: exit code 75, which the
Linux launcher's loop restarts; otherwise (the macOS launcher execs Python)
the app executes itself again in the same process.
``--update`` / ``--check-update`` do the same from a terminal.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

from . import paths

log = logging.getLogger("fogchess.play")


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="fogchess-play",
        description="Play Fog of War chess against the fogchess engines and trained networks.",
    )
    p.add_argument("--browser", action="store_true", help="use the default web browser even if pywebview is installed")
    p.add_argument("--no-open", action="store_true", help="only serve: print the URL, open no window or browser")
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free one)")
    p.add_argument(
        "--models",
        metavar="DIR",
        help=f"folder with network checkpoints (default: $FOGCHESS_MODELS or {paths.models_dir()})",
    )
    p.add_argument("--min-think", type=float, default=0.35, help="minimum seconds per opponent move (default 0.35)")
    p.add_argument(
        "--belief-states",
        type=int,
        default=50_000,
        help="cap on the positions the 'show my belief' assist tracks (default 50000)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging (every request)")
    up = p.add_argument_group(
        "updates",
        "An installed copy follows the 'stable' branch of the checkout it was installed from "
        "($FOGCHESS_UPDATE_CHANNEL or the preference update_channel choose another). "
        "Exit codes of --update / --check-update: 0 up to date or updated, 100 update available "
        "(--check-update), 1 the update failed, 3 couldn't check (offline?), 4 not updating "
        "(local changes, diverged, not set up), 5 another update is running.",
    )
    mode = up.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true", help="check for an update and install it, then exit")
    mode.add_argument("--check-update", action="store_true", help="only check for an update, then exit")
    up.add_argument("--no-auto-update", action="store_true", help="do not check for updates when the app opens (this time)")
    # Used by the macOS app launcher: the Dock icon for the window.
    p.add_argument("--app-icon", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _has_webview() -> bool:
    try:
        import webview  # noqa: F401
    except Exception:
        return False
    return True


def _macos_cosmetics(icon: Optional[str]) -> None:
    """Best effort, macOS only: show "Fog of War Chess" (not "Python") in the
    menu bar and our icon in the Dock. Uses PyObjC, which pywebview pulls in
    on macOS. Any failure is ignored — it is purely cosmetic."""
    if sys.platform != "darwin":
        return
    try:
        from Foundation import NSBundle  # type: ignore[import-not-found]

        bundle = NSBundle.mainBundle()
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
        if info is not None:
            info["CFBundleName"] = paths.APP_NAME
    except Exception:
        log.debug("could not set the app name", exc_info=True)
    if icon and os.path.exists(icon):
        try:
            from AppKit import NSApplication, NSImage  # type: ignore[import-not-found]

            image = NSImage.alloc().initWithContentsOfFile_(icon)
            if image is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(image)
        except Exception:
            log.debug("could not set the Dock icon", exc_info=True)


def _run_window(server, args: argparse.Namespace) -> bool:
    """Shows the page in a pywebview window; returns when it is closed.
    False if no window could be opened (the caller falls back to the browser)."""
    try:
        import webview  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        window = webview.create_window(
            paths.APP_NAME,
            server.url,
            width=1240,
            height=860,
            min_size=(720, 560),
            background_color="#1d2026",
        )

        def close_window() -> None:  # the page's Quit button
            try:
                window.destroy()
            except Exception:
                pass

        server.on_quit = close_window
        _macos_cosmetics(args.app_icon)
        webview.start()  # blocks (must run on the main thread on macOS)
    except Exception as e:
        server.on_quit = None
        log.warning("no native window (%s: %s); using the web browser instead", type(e).__name__, e)
        return False
    return True


def _wait(server) -> None:
    try:
        while not server.quit_event.wait(0.5):
            pass
    except KeyboardInterrupt:
        print("\nstopping", file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from . import updater

    if args.update or args.check_update:
        return updater.cli_main(check_only=args.check_update)

    from .opponents import Catalog
    from .server import PlayServer

    catalog = Catalog(models_dir=Path(args.models).expanduser() if args.models else None)
    # After a restart (update installed): same port and token, so an open
    # browser tab reconnects by itself.
    handoff = updater.take_restart_handoff() if not args.port else None
    server = None
    if handoff is not None:
        try:
            server = PlayServer(
                catalog, port=handoff["port"], token=handoff["token"], min_think=args.min_think, belief_max_states=args.belief_states
            )
        except OSError as e:
            log.info("cannot reuse port %s after the restart (%s); using another one", handoff["port"], e)
            handoff = None
    if server is None:
        server = PlayServer(catalog, port=args.port, min_think=args.min_think, belief_max_states=args.belief_states)
    server.updates = _update_manager(server)
    server.start()
    log.info("models folder: %s", catalog.models_dir)
    print(f"Fog of War Chess is running at {server.url}", flush=True)

    _warm_torch_in_background(catalog)
    if server.updates is not None:
        if args.no_auto_update or not updater.is_installed_app():
            log.info("updates: no automatic check (%s)", "--no-auto-update" if args.no_auto_update else "not the installed app")
        elif server.updates.auto_enabled():
            server.updates.start_auto()
    try:
        if args.no_open:
            _wait(server)
        elif not args.browser and _has_webview():
            server.ui_mode = "window"
            if not _run_window(server, args):
                server.ui_mode = "browser"
                _open_browser(server, handoff)
        else:
            server.ui_mode = "browser"
            _open_browser(server, handoff)
    finally:
        server.on_quit = None
        server.stop()
    if server.exit_code == updater.RESTART_EXIT_CODE:
        _restart_without_launcher(argv)
    return server.exit_code


def _open_browser(server, handoff: Optional[dict]) -> None:
    if handoff is not None and handoff.get("browser_page"):
        print("The open page reconnects to the new version by itself.", flush=True)
    elif not webbrowser.open(server.url):
        print("Open the URL above in your browser.", flush=True)
    print("Press Ctrl-C (or the Quit button in the page) to stop.", flush=True)
    _wait(server)


def _update_manager(server):
    """The update manager of an installed copy (None if updates are not set up)."""
    from . import updater

    upd = updater.Updater.from_environment(server.load_prefs())
    if upd is None:
        return None
    log.info("updates: %s/%s of %s", upd.remote, upd.channel, upd.repo)
    return updater.UpdateManager(upd, prefs=server.load_prefs, game_active=server.game_active, restart=server.restart)


def _restart_without_launcher(argv: Optional[List[str]]) -> None:
    """The Linux launcher restarts the app when it exits with code 75 (it sets
    $FOGCHESS_LAUNCHER). Otherwise (the macOS launcher, which execs Python,
    or venv/bin/fogchess-play) the app executes itself again.
    Returns only if it cannot."""
    from . import updater

    if os.environ.get(updater.ENV_LAUNCHER):
        return
    args = list(sys.argv[1:] if argv is None else argv)
    log.info("restarting: %s -m fogchess.play %s", sys.executable, " ".join(args))
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execv(sys.executable, [sys.executable, "-m", "fogchess.play", *args])
    except OSError as e:
        log.error("could not restart (%s); start Fog of War Chess again", e)


def _warm_torch_in_background(catalog) -> None:
    """Imports PyTorch in the background when networks are on offer, so the
    first game against a network starts quickly."""
    from .opponents import torch_available

    if not torch_available():
        return

    def warm() -> None:
        try:
            if catalog.models():
                import fogchess.nn.agent  # noqa: F401  (imports torch)
        except Exception:
            log.debug("torch warm-up failed", exc_info=True)

    threading.Thread(target=warm, name="torch-warmup", daemon=True).start()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
