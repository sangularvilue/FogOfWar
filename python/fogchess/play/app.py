"""``python -m fogchess.play`` / ``fogchess-play``: start the GUI.

Starts the local server (:mod:`fogchess.play.server`) on 127.0.0.1 and
shows the page:

* in a native window if ``pywebview`` is installed (WKWebView on macOS) —
  closing the window stops the app;
* otherwise (or with ``--browser``) in the default web browser — the app
  then runs until Ctrl-C or the page's "Quit" button;
* ``--no-open`` only serves (prints the URL).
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
    from .opponents import Catalog
    from .server import PlayServer

    catalog = Catalog(models_dir=Path(args.models).expanduser() if args.models else None)
    server = PlayServer(catalog, port=args.port, min_think=args.min_think, belief_max_states=args.belief_states)
    server.start()
    log.info("models folder: %s", catalog.models_dir)
    print(f"Fog of War Chess is running at {server.url}", flush=True)

    _warm_torch_in_background(catalog)
    try:
        if args.no_open:
            _wait(server)
        elif not args.browser and _has_webview() and _run_window(server, args):
            pass  # the window was closed
        else:
            if not webbrowser.open(server.url):
                print("Open the URL above in your browser.", flush=True)
            print("Press Ctrl-C (or the Quit button in the page) to stop.", flush=True)
            _wait(server)
    finally:
        server.on_quit = None
        server.stop()
    return 0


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
