"""The GUI's local HTTP server (standard library only).

Bound to 127.0.0.1. Serves the single-page UI (``static/index.html``) and
a small JSON API. Every ``/api/`` request must carry the random token the
page was opened with (header ``X-Fogchess-Token``) and a ``Host`` of
127.0.0.1/localhost, so other web pages cannot drive the game.

API (all JSON):

=======  ====================  ==================================================
GET      /api/catalog          engines, networks, preferences
POST     /api/new              ``{"opponent": {...}, "color": "white|black|random"}`` → state
GET      /api/state            ``?session=&since=`` long poll (returns when the version exceeds ``since``)
POST     /api/move             ``{"session", "uci"}`` → state; 400 if illegal / not your turn
POST     /api/resign           ``{"session"}`` → state
GET      /api/replay           ``?session=`` true board + your view per ply; 409 until the game is over
GET      /api/belief           ``?session=`` optional assist: P(enemy piece) per fogged square
GET/POST /api/prefs            UI preferences (theme, last opponent, ``auto_update``, ...)
GET      /api/update           ``?since=`` long poll: update status (see :mod:`fogchess.play.updater`)
POST     /api/update/check     checks for an update in the background → status
POST     /api/update/install   installs the available update in the background → status
POST     /api/update/restart   restarts the app (exit code 75: the app or its launcher starts it again)
POST     /api/quit             stops the app
=======  ====================  ==================================================

During a game the state contains only the human's own view (see
:mod:`fogchess.play.session`).
"""

from __future__ import annotations

import json
import logging
import random
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import fogchess as fc

from . import paths
from .opponents import Catalog, OpponentError
from .session import GameSession, MoveError, SessionError
from .updater import HANDOFF_NAME, RESTART_EXIT_CODE, UpdateManager, save_restart_handoff, valid_channel

log = logging.getLogger("fogchess.play")

STATIC_DIR = Path(__file__).resolve().parent / "static"
LONG_POLL_SECONDS = 20.0
MAX_BODY = 64 * 1024
PREF_KEYS = {
    "theme", "opponent", "color", "engine_params", "nodes", "depth", "time_ms", "temperature", "belief",
    "auto_update", "update_channel",
}
#: A page that made an API request this recently counts as open (restart hand-off).
PAGE_SEEN_SECONDS = 30.0

_CSP = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    app: "PlayServer"


class PlayServer:
    """Owns the current :class:`GameSession` and serves the UI.

    * ``port=0`` picks a free port.
    * ``min_think``: minimum seconds an opponent move takes (so its reply
      does not appear instantly); 0 in tests.
    * ``on_quit``: called (once) by ``POST /api/quit`` and :meth:`stop`.
    * ``updates``: the :class:`~fogchess.play.updater.UpdateManager` (None:
      updates are not set up, e.g. when not run from an installed copy).
    * ``exit_code``: what the app should exit with once stopped (0, or
      :data:`~fogchess.play.updater.RESTART_EXIT_CODE` after :meth:`restart`).
    """

    def __init__(
        self,
        catalog: Optional[Catalog] = None,
        port: int = 0,
        *,
        min_think: float = 0.35,
        belief_max_states: int = 50_000,
        token: Optional[str] = None,
        on_quit: Optional[Callable[[], None]] = None,
        prefs_file: Optional[Path] = None,
        updates: Optional[UpdateManager] = None,
    ):
        self.catalog = catalog or Catalog()
        self.min_think = min_think
        self.belief_max_states = belief_max_states
        self.token = token or secrets.token_urlsafe(18)
        self.on_quit = on_quit
        self.prefs_file = Path(prefs_file) if prefs_file else paths.prefs_path()
        self.session: Optional[GameSession] = None
        self.updates = updates
        self.exit_code = 0
        self.ui_mode = "none"  # "window" / "browser" (set by app.main): for the restart hand-off
        self.boot = secrets.token_hex(6)  # changes when the app restarts; the page then reloads
        self._page_seen = 0.0
        # Read once: an update replaces the file on disk while this (old) server runs.
        self._index = (STATIC_DIR / "index.html").read_bytes()
        self._lock = threading.Lock()
        self.quit_event = threading.Event()
        self._httpd = _HTTPServer(("127.0.0.1", port), _Handler)
        self._httpd.app = self
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        """The page URL including the access token."""
        return f"{self.base_url}/?token={self.token}"

    def start(self) -> "PlayServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="fogchess-http", daemon=True)
        self._thread.start()
        log.info("serving on %s", self.base_url)
        return self

    def stop(self) -> None:
        """Stops serving and abandons the current game. Idempotent."""
        if self.quit_event.is_set():
            return
        self.quit_event.set()
        if self.updates is not None:
            self.updates.close()
        with self._lock:
            if self.session is not None:
                self.session.close()
        threading.Thread(target=self._httpd.shutdown, daemon=True).start()
        if self.on_quit is not None:
            try:
                self.on_quit()
            except Exception:  # pragma: no cover - window already gone
                log.exception("on_quit failed")

    def restart(self) -> None:
        """Stops the app so that it starts again (the new version, after an
        update): :attr:`exit_code` becomes 75, which the Linux launcher's loop
        restarts (otherwise the app executes itself again). The restarted app reuses this port and token, so an open
        browser tab reconnects (the page reloads when ``boot`` changes)."""
        if self.quit_event.is_set():
            return
        self.exit_code = RESTART_EXIT_CODE
        browser_page = self.ui_mode == "browser" and time.monotonic() - self._page_seen < PAGE_SEEN_SECONDS
        save_restart_handoff(self.prefs_file.with_name(HANDOFF_NAME), self.port, self.token, browser_page)
        log.info("restarting (exit code %d)", RESTART_EXIT_CODE)
        self.stop()

    def game_active(self) -> bool:
        """True while a game is in progress (started and not over)."""
        s = self.session
        return s is not None and not s.closed and not s.is_over

    def close(self) -> None:
        """Stops and releases the socket (tests)."""
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._httpd.server_close()

    # -- API implementation ----------------------------------------------------

    def _current(self, sid: Optional[str]) -> GameSession:
        s = self.session
        if s is None:
            raise ApiError(HTTPStatus.CONFLICT, "no game in progress")
        if sid and sid != s.id:
            raise ApiError(HTTPStatus.CONFLICT, "that game was replaced by a new one")
        return s

    def new_game(self, body: Dict[str, Any]) -> Dict[str, Any]:
        color = body.get("color", "white")
        if color == "random":
            color = random.choice(["white", "black"])
        if color not in ("white", "black"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "color must be white, black or random")
        choice = body.get("opponent")
        if not isinstance(choice, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "missing opponent")
        seed = secrets.randbits(63)
        try:
            opponent, info = self.catalog.build(choice, seed)
        except OpponentError as e:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(e)) from None
        fen = body.get("fen")  # not offered by the UI; used by the tests
        if fen is not None:
            try:
                fc.Game(str(fen))
            except ValueError as e:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"bad FEN: {e}") from None
        human = fc.WHITE if color == "white" else fc.BLACK
        session = GameSession(
            opponent,
            info,
            human,
            seed=seed,
            min_think=self.min_think,
            belief_max_states=self.belief_max_states,
            start_fen=str(fen) if fen is not None else None,
        )
        with self._lock:
            old, self.session = self.session, session
        if old is not None:
            old.close()
        log.info("new game %s: human %s vs %s", session.id, color, info.get("label"))
        return session.human_state()

    def state(self, sid: Optional[str], since: Optional[int]) -> Dict[str, Any]:
        s = self.session
        if s is None:
            return {"session": None, "status": "idle"}
        if sid and sid != s.id:
            return s.human_state()  # the client switches to the current game
        if since is not None and since >= s.version:
            s.wait_for_change(since, LONG_POLL_SECONDS)
        cur = self.session
        if cur is None:
            return {"session": None, "status": "idle"}
        return cur.human_state()

    def move(self, body: Dict[str, Any]) -> Dict[str, Any]:
        s = self._current(body.get("session"))
        uci = body.get("uci")
        if not isinstance(uci, str):
            raise ApiError(HTTPStatus.BAD_REQUEST, "missing move")
        try:
            return s.human_move(uci)
        except MoveError as e:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(e)) from None
        except SessionError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e)) from None

    def resign(self, body: Dict[str, Any]) -> Dict[str, Any]:
        s = self._current(body.get("session"))
        try:
            return s.resign()
        except SessionError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e)) from None

    def replay(self, sid: Optional[str]) -> Dict[str, Any]:
        s = self._current(sid)
        try:
            return s.replay()
        except SessionError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e)) from None

    def belief(self, sid: Optional[str]) -> Dict[str, Any]:
        s = self._current(sid)
        try:
            return s.belief()
        except SessionError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e)) from None

    def catalog_json(self) -> Dict[str, Any]:
        data = self.catalog.to_json()
        data["prefs"] = self.load_prefs()
        data["belief_available"] = hasattr(fc, "Belief")
        data["version"] = fc.__version__
        return data

    def load_prefs(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.prefs_file.read_text())
            return {k: v for k, v in data.items() if k in PREF_KEYS} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_prefs(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if "auto_update" in body and not isinstance(body["auto_update"], bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "auto_update must be true or false")
        if "update_channel" in body and not (body["update_channel"] is None or valid_channel(body["update_channel"])):
            raise ApiError(HTTPStatus.BAD_REQUEST, "update_channel must be a branch name")
        prefs = self.load_prefs()
        prefs.update({k: v for k, v in body.items() if k in PREF_KEYS})
        try:
            self.prefs_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.prefs_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(prefs, indent=1))
            tmp.replace(self.prefs_file)
        except OSError as e:
            log.warning("could not save preferences: %s", e)
        if self.updates is not None and ("auto_update" in body or "update_channel" in body):
            self.updates.bump()
        return prefs

    # -- updates -----------------------------------------------------------------

    def update_status(self, since: Optional[int] = None) -> Dict[str, Any]:
        u = self.updates
        if u is None:
            return {"available": False, "state": "unavailable", "message": "Updates are not set up", "boot": self.boot, "version": 1}
        if since is not None:
            u.wait_for_change(since, LONG_POLL_SECONDS)
        st = u.status()
        st["boot"] = self.boot
        return st

    def _updates(self) -> UpdateManager:
        if self.updates is None:
            raise ApiError(HTTPStatus.CONFLICT, "updates are not set up (this copy was not installed with the installer)")
        return self.updates

    def update_check(self) -> Dict[str, Any]:
        u = self._updates()
        if not u.check_now() and u.busy:
            raise ApiError(HTTPStatus.CONFLICT, "an update check or install is already running")
        return self.update_status()

    def update_install(self) -> Dict[str, Any]:
        u = self._updates()
        if not u.install_now() and u.busy:
            raise ApiError(HTTPStatus.CONFLICT, "an update check or install is already running")
        return self.update_status()

    def update_restart(self) -> Dict[str, Any]:
        if self.updates is not None and self.updates.busy:
            raise ApiError(HTTPStatus.CONFLICT, "an update is being checked or installed; restart when it is done")
        if self.updates is not None:
            self.updates.restart_now()  # status "restarting", then self.restart()
        else:
            threading.Timer(0.3, self.restart).start()
        return {"ok": True}


def _opt_int(v: Optional[str], what: str) -> Optional[int]:
    if v in (None, ""):
        return None
    try:
        return int(v)  # type: ignore[arg-type]
    except ValueError:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"bad {what}") from None


class _Handler(BaseHTTPRequestHandler):
    server: _HTTPServer
    protocol_version = "HTTP/1.1"
    server_version = "fogchess-play"

    def log_message(self, fmt: str, *args: Any) -> None:  # route to logging, quietly
        log.debug("%s - " + fmt, self.address_string(), *args)

    # -- plumbing ------------------------------------------------------------

    @property
    def app(self) -> PlayServer:
        return self.server.app

    def _send(self, status: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data, separators=(",", ":")).encode(), "application/json")

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        port = self.app.port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _split(self) -> Tuple[str, Dict[str, str]]:
        u = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        return u.path, q

    def _body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            raise ApiError(HTTPStatus.BAD_REQUEST, "invalid JSON") from None
        if not isinstance(data, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "expected a JSON object")
        return data

    # -- dispatch ------------------------------------------------------------

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        if not self._host_ok():
            self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
            return
        if self.app.quit_event.is_set():
            # Stopped (quit, or restarting into an update): kept-alive
            # connections must not keep talking to this instance.
            self.close_connection = True
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, b"stopped", "text/plain", {"Connection": "close"})
            return
        path, q = self._split()
        try:
            if not path.startswith("/api/"):
                self._static(path)
                return
            if self.headers.get("X-Fogchess-Token") != self.app.token:
                raise ApiError(HTTPStatus.FORBIDDEN, "missing or wrong token")
            self.app._page_seen = time.monotonic()
            self._json(HTTPStatus.OK, self._api(method, path, q))
        except ApiError as e:
            self._json(e.status, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # pragma: no cover - bug guard
            log.exception("internal error on %s %s", method, path)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal error: {type(e).__name__}"})

    def _api(self, method: str, path: str, q: Dict[str, str]) -> Any:
        app = self.app
        if method == "GET":
            if path == "/api/catalog":
                return app.catalog_json()
            if path == "/api/state":
                return app.state(q.get("session"), _opt_int(q.get("since"), "since"))
            if path == "/api/replay":
                return app.replay(q.get("session"))
            if path == "/api/belief":
                return app.belief(q.get("session"))
            if path == "/api/prefs":
                return app.load_prefs()
            if path == "/api/update":
                return app.update_status(_opt_int(q.get("since"), "since"))
        elif method == "POST":
            body = self._body()
            if path == "/api/new":
                return app.new_game(body)
            if path == "/api/move":
                return app.move(body)
            if path == "/api/resign":
                return app.resign(body)
            if path == "/api/prefs":
                return app.save_prefs(body)
            if path == "/api/update/check":
                return app.update_check()
            if path == "/api/update/install":
                return app.update_install()
            if path == "/api/update/restart":
                return app.update_restart()
            if path == "/api/quit":
                threading.Timer(0.2, app.stop).start()
                return {"ok": True}
        raise ApiError(HTTPStatus.NOT_FOUND, f"no such endpoint: {method} {path}")

    def _static(self, path: str) -> None:
        if path in ("/", "/index.html"):
            body = self.app._index
            self._send(HTTPStatus.OK, body, "text/html; charset=utf-8", {"Content-Security-Policy": _CSP})
        elif path == "/favicon.ico":
            self._send(HTTPStatus.NO_CONTENT, b"", "text/plain")
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
