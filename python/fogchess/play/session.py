"""One game of the GUI: the referee, the opponent, and the human's view.

No cheating, for either side
----------------------------
* The **opponent** (a Rust ``Engine`` or an ``NNAgent``) is driven exactly
  like :func:`fogchess.play_game` drives a player: ``reset(color, seed)``,
  then ``observe(obs)`` with *every* observation of its own colour — the
  start observation and the one after every ply, its own plies included —
  and ``act(obs)`` with its latest observation when it is to move. It never
  sees anything else. It runs in a background thread, so the HTTP server
  stays responsive while it thinks.
* The **browser** gets only what :meth:`GameSession.human_state` builds while
  the game runs, and that reads nothing but the human's own
  ``Observation`` objects (``self._human_obs``), the human's own moves and
  public facts (whose turn it is, how many plies were played, the outcome).
  The opponent's moves appear as ``"?"``; the true board and the full move
  list are read from the referee only once the game is over
  (:meth:`reveal`, :meth:`replay`). The optional belief assist
  (:meth:`belief`) is a ``fogchess.Belief`` fed with the human's
  observations only.
"""

from __future__ import annotations

import logging
import queue
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import fogchess as fc

log = logging.getLogger("fogchess.play")

FILES = "abcdefgh"
SQUARES = [f + r for r in "12345678" for f in FILES]  # index = a1 0 ... h8 63
COLOR_NAMES = ("white", "black")
PIECE_LETTERS = "pnbrqk"


class SessionError(Exception):
    """A request that does not fit the session's state (HTTP 409)."""


class MoveError(ValueError):
    """An illegal or untimely move (HTTP 400)."""


# --------------------------------------------------------------------------
# Notation
# --------------------------------------------------------------------------


def san(
    uci: str,
    piece: str,
    capture: bool,
    legal_moves: List[str],
    piece_at: Callable[[str], Optional[str]],
) -> str:
    """Short algebraic notation without check marks (there is no check in
    Fog of War). ``piece`` is the mover's FEN letter, ``legal_moves`` the
    mover's legal moves (for disambiguation), ``piece_at`` the mover's view
    of a square (only the mover's own pieces are looked at)."""
    frm, to, promo = uci[:2], uci[2:4], uci[4:]
    kind = piece.upper()
    if kind == "K" and abs(FILES.index(frm[0]) - FILES.index(to[0])) == 2:
        return "O-O" if to[0] > frm[0] else "O-O-O"
    x = "x" if capture else ""
    if kind == "P":
        return (frm[0] + x if capture else "") + to + ("=" + promo.upper() if promo else "")
    rivals = {m[:2] for m in legal_moves if m[2:4] == to and m[:2] != frm and piece_at(m[:2]) == piece}
    dis = ""
    if rivals:
        if all(r[0] != frm[0] for r in rivals):
            dis = frm[0]
        elif all(r[1] != frm[1] for r in rivals):
            dis = frm[1]
        else:
            dis = frm
    return kind + dis + x + to


def _captured_by(uci: str, piece: str, enemy_at: Callable[[str], Optional[str]]) -> Optional[Dict[str, str]]:
    """The piece a move captures (square and FEN letter), given the mover's
    view of enemy pieces. Capture targets are always visible to the mover."""
    frm, to = uci[:2], uci[2:4]
    hit = enemy_at(to)
    if hit:
        return {"square": to, "piece": hit}
    if piece.upper() == "P" and frm[0] != to[0]:  # en passant
        sq = to[0] + frm[1]
        return {"square": sq, "piece": enemy_at(sq) or ("p" if piece == "P" else "P")}
    return None


def view_of(obs: fc.Observation) -> Dict[str, Any]:
    """The board part of one player's observation."""
    return {
        "visible": obs.visible_squares(),
        "own": obs.own_pieces(),
        "enemy": obs.visible_enemy_pieces(),
    }


_REASON_TEXT = {
    ("king_captured", "win"): "You captured the enemy king",
    ("king_captured", "loss"): "Your king was captured",
    ("resignation", "loss"): "You resigned",
    ("fifty_move", "draw"): "Fifty-move rule",
    ("repetition", "draw"): "Threefold repetition",
    ("no_legal_moves", "draw"): "No legal moves",
    ("max_plies", "draw"): "Move limit reached",
}


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------


class GameSession:
    """A game between the human (``human_color``) and ``opponent``."""

    def __init__(
        self,
        opponent: Any,
        opponent_info: Dict[str, Any],
        human_color: int,
        *,
        seed: Optional[int] = None,
        min_think: float = 0.35,
        belief_max_states: int = 50_000,
        start_fen: Optional[str] = None,
    ):
        if human_color not in (fc.WHITE, fc.BLACK):
            raise ValueError("human_color must be 0 or 1")
        self.id = secrets.token_hex(8)
        self.human = int(human_color)
        self.opp = 1 - self.human
        self.opponent = opponent
        self.opponent_info = dict(opponent_info)
        self.min_think = float(min_think)
        self.belief_max_states = int(belief_max_states)
        self.created = time.time()

        # REFEREE: the true board. Never sent to the browser during play.
        # (A start FEN is public, like the standard initial position; the GUI
        # uses it only in tests.)
        self.start_fen = start_fen if start_fen and start_fen != fc.START_FEN else None
        self._game = fc.Game(self.start_fen)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._version = 1
        self._human_obs: List[fc.Observation] = [self._game.observation(self.human)]
        self._log: List[Dict[str, Any]] = []  # one entry per ply, the human's knowledge only
        self._captured: List[str] = []  # enemy pieces the human captured (FEN letters)
        self._lost: List[str] = []  # own pieces the human lost
        self._resigned = False
        self._error: Optional[str] = None
        self._closed = False
        self._thinking = False

        self._belief_lock = threading.Lock()
        self._belief: Any = None
        self._belief_fed = 0

        self._queue: "queue.Queue[Optional[Tuple[str, fc.Observation]]]" = queue.Queue()
        self._stop = threading.Event()
        self.opponent.reset(self.opp, secrets.randbits(63) if seed is None else int(seed))
        with self._lock:
            self._send_to_opponent()
        self._worker = threading.Thread(target=self._opponent_loop, name=f"opponent-{self.id}", daemon=True)
        self._worker.start()

    # -- the opponent ------------------------------------------------------

    def _send_to_opponent(self) -> None:
        """Queues the opponent's newest observation (and a request to move
        if it is its turn). Lock held."""
        obs = self._game.observation(self.opp)
        self._queue.put(("observe", obs))
        if not self.is_over and obs.is_my_turn:
            self._thinking = True
            self._queue.put(("act", obs))
        else:
            self._thinking = False

    def _opponent_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None or self._closed:
                return
            kind, obs = item
            try:
                if kind == "observe":
                    self.opponent.observe(obs)
                    continue
                t0 = time.monotonic()
                action = int(self.opponent.act(obs))
                rest = self.min_think - (time.monotonic() - t0)
                if rest > 0 and self._stop.wait(rest):
                    return
                self._apply_opponent_action(obs, action)
            except Exception as e:
                log.exception("opponent %s failed", self.opponent_info.get("label"))
                with self._lock:
                    if not self.is_over and not self._closed:
                        self._error = f"{type(e).__name__}: {e}"
                        self._finish()
                        self._bump()
                return

    def _apply_opponent_action(self, obs: fc.Observation, action: int) -> None:
        with self._lock:
            if self.is_over or self._closed or self._game.ply != obs.ply:
                return  # resigned / replaced while it was thinking
            try:
                self._game.push_action(action)
            except fc.IllegalMoveError:
                raise RuntimeError("the opponent played an illegal move") from None
            self._after_ply(self.opp)

    # -- the human ---------------------------------------------------------

    def human_move(self, uci: str) -> Dict[str, Any]:
        with self._lock:
            if self._closed:
                raise SessionError("this game was replaced by a new one")
            if self.is_over:
                raise MoveError("the game is over")
            obs = self._human_obs[-1]
            if not obs.is_my_turn:
                raise MoveError("it is not your turn")
            legal = obs.legal_moves()
            if uci not in legal:
                raise MoveError(f"illegal move: {uci}")
            own, enemy = obs.own_pieces(), obs.visible_enemy_pieces()
            piece = own[uci[:2]]
            captured = _captured_by(uci, piece, enemy.get)
            notation = san(uci, piece, captured is not None, legal, own.get)
            self._game.push(uci)
            self._after_ply(self.human, uci, notation, captured)
            return self.human_state()

    def resign(self) -> Dict[str, Any]:
        with self._lock:
            if self._closed:
                raise SessionError("this game was replaced by a new one")
            if not self.is_over:
                self._resigned = True
                self._finish()
                self._bump()
            return self.human_state()

    def close(self) -> None:
        """Abandons the game (a new one replaces it)."""
        with self._lock:
            self._closed = True
            self._stop.set()
            self._queue.put(None)
            self._bump()

    # -- bookkeeping -------------------------------------------------------

    def _after_ply(
        self,
        mover: int,
        uci: Optional[str] = None,
        notation: Optional[str] = None,
        captured: Optional[Dict[str, str]] = None,
    ) -> None:
        """Records the ply in the human's terms and informs the opponent. Lock held."""
        prev = self._human_obs[-1]
        cur = self._game.observation(self.human)
        self._human_obs.append(cur)
        entry: Dict[str, Any] = {"ply": prev.ply, "by": "you" if mover == self.human else "opponent"}
        if mover == self.human:
            entry["uci"] = uci
            entry["san"] = notation
            if captured:
                entry["captured"] = captured
                self._captured.append(captured["piece"])
        else:
            # What the human sees of the opponent's move: own pieces that vanished.
            before, after = prev.own_pieces(), cur.own_pieces()
            lost = [{"square": sq, "piece": p} for sq, p in before.items() if after.get(sq) != p]
            if lost:
                entry["lost"] = lost
                self._lost.extend(x["piece"] for x in lost)
        self._log.append(entry)
        self._send_to_opponent()
        if self._game.is_over():
            self._finish()
        self._bump()

    def _finish(self) -> None:
        """The game just ended: stop the opponent thread once it has
        received its last observation. Lock held."""
        self._thinking = False
        self._queue.put(None)

    def _bump(self) -> None:
        self._version += 1
        self._changed.notify_all()

    @property
    def is_over(self) -> bool:
        return self._resigned or self._error is not None or self._game.is_over()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def version(self) -> int:
        return self._version

    def wait_for_change(self, since: int, timeout: float) -> None:
        """Blocks until the version exceeds ``since`` (or ``timeout`` seconds)."""
        with self._changed:
            self._changed.wait_for(lambda: self._version > since or self._closed, timeout)

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        """Test helper: waits until it is the human's turn or the game is over."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while self._thinking and not self.is_over:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._changed.wait(left)
        return True

    # -- what the browser may see -------------------------------------------

    def result(self) -> Optional[Dict[str, Any]]:
        """Public outcome in the human's terms (None while running)."""
        with self._lock:
            if not self.is_over:
                return None
            if self._error is not None:
                return {
                    "outcome": "aborted",
                    "reason": "error",
                    "result": "*",
                    "text": "Game aborted",
                    "detail": f"The opponent failed: {self._error}",
                }
            if self._resigned:
                winner: Optional[int] = self.opp
                reason = "resignation"
                result = "1-0" if winner == fc.WHITE else "0-1"
            else:
                o = self._game.outcome
                winner, reason, result = o.winner, o.reason, o.result
            you = "draw" if winner is None else ("win" if winner == self.human else "loss")
            head = {"win": "You won", "loss": "You lost", "draw": "Draw"}[you]
            return {
                "outcome": you,
                "reason": reason,
                "result": result,
                "text": head,
                "detail": _REASON_TEXT.get((reason, you), reason.replace("_", " ")),
            }

    def human_state(self) -> Dict[str, Any]:
        """Everything the browser gets during the game. Built from the
        human's own observations, the human's own moves and public facts
        only; the referee is read only after the game is over (``reveal``)."""
        with self._lock:
            obs = self._human_obs[-1]
            over = self.is_over
            your_turn = not over and obs.is_my_turn
            last_own = next((e["uci"] for e in reversed(self._log) if e["by"] == "you"), None)
            just_lost: List[str] = []
            if self._log and self._log[-1]["by"] == "opponent":
                just_lost = [x["square"] for x in self._log[-1].get("lost", [])]
            view = view_of(obs)
            view["legal_moves"] = obs.legal_moves() if your_turn else []
            state: Dict[str, Any] = {
                "session": self.id,
                "version": self._version,
                "you": COLOR_NAMES[self.human],
                "opponent": dict(self.opponent_info),
                "status": "over" if over else ("your_turn" if your_turn else "thinking"),
                "ply": obs.ply,
                "turn": COLOR_NAMES[obs.side_to_move],
                "view": view,
                "moves": [dict(e) for e in self._log],
                "last_own_move": last_own,
                "just_lost": just_lost,
                "captured": list(self._captured),
                "lost": list(self._lost),
                "result": self.result() if over else None,
                "reveal": self.reveal() if over else None,
            }
            return state

    def reveal(self) -> Dict[str, Any]:
        """After the game: the true final board and the full move list."""
        with self._lock:
            if not self.is_over:
                raise SessionError("the fog lifts only when the game is over")
            board = self._game.board()
            seen = set(self._human_obs[-1].visible_squares())
            enemy_case = str.islower if self.human == fc.WHITE else str.isupper
            hidden = sorted(sq for sq, p in board.items() if sq not in seen and enemy_case(p))
            return {"board": board, "hidden": hidden, "moves": self._true_moves()}

    def _true_moves(self) -> List[Dict[str, Any]]:
        """Every move with its notation, replayed on a copy of the referee. Lock held."""
        g = fc.Game(self._game.start_fen())
        out = []
        for i, uci in enumerate(self._game.moves()):
            board = g.board()
            piece = board[uci[:2]]
            if uci[2:4] in board:
                captured: Optional[str] = board[uci[2:4]]
            elif piece in "Pp" and uci[0] != uci[2]:  # en passant
                captured = "p" if piece == "P" else "P"
            else:
                captured = None
            out.append(
                {
                    "ply": i,
                    "by": "you" if g.turn == self.human else "opponent",
                    "uci": uci,
                    "san": san(uci, piece, captured is not None, g.legal_moves(), board.get),
                    "captured": captured,
                }
            )
            g.push(uci)
        return out

    def replay(self) -> Dict[str, Any]:
        """After the game: for every ply, the true board and the human's view."""
        with self._lock:
            if not self.is_over:
                raise SessionError("the replay is available when the game is over")
            moves = self._true_moves()
            g = fc.Game(self._game.start_fen())
            plies = [{"ply": 0, "move": None, "board": g.board(), "view": view_of(self._human_obs[0])}]
            for i, m in enumerate(moves):
                g.push(m["uci"])
                plies.append({"ply": i + 1, "move": m, "board": g.board(), "view": view_of(self._human_obs[i + 1])})
            return {"session": self.id, "you": COLOR_NAMES[self.human], "result": self.result(), "plies": plies}

    # -- optional assist -----------------------------------------------------

    def belief(self) -> Dict[str, Any]:
        """Per fogged square, P(an enemy piece is there), from a
        ``fogchess.Belief`` fed with the human's own observations only."""
        if self.start_fen is not None:
            raise SessionError("the belief assist needs the standard start position")
        with self._belief_lock:
            with self._lock:
                if self.is_over:
                    raise SessionError("the game is over")
                new_obs = self._human_obs[self._belief_fed :]
                last = self._human_obs[-1]
            if self._belief is None:
                self._belief = fc.Belief(self.human, max_states=self.belief_max_states, seed=0)
            for o in new_obs:
                self._belief.update(o)
            self._belief_fed += len(new_obs)
            marg = self._belief.marginals()  # (7, 8, 8), observer orientation
            seen = set(last.visible_squares())
            squares: Dict[str, Dict[str, Any]] = {}
            for idx, sq in enumerate(SQUARES):
                if sq in seen:
                    continue
                rank, file = divmod(idx, 8)
                row = rank if self.human == fc.WHITE else 7 - rank
                probs = [float(marg[k, row, file]) for k in range(6)]
                k = max(range(6), key=lambda j: probs[j])
                letter = PIECE_LETTERS[k] if self.human == fc.WHITE else PIECE_LETTERS[k].upper()
                squares[sq] = {"p": round(min(1.0, sum(probs)), 4), "piece": letter, "piece_p": round(probs[k], 4)}
            return {
                "session": self.id,
                "ply": last.ply,
                "positions": len(self._belief),
                "status": self._belief.status,
                "squares": squares,
            }
