"""Environments, the agent protocol and rendering helpers.

Information isolation
---------------------
* Agents (anything implementing :class:`Opponent`, or a plain callable) only
  ever receive :class:`~fogchess.Observation` objects — their *own*.
* :class:`FogChessEnv` is a referee loop for a *driver* (your self-play /
  training code). Its ``info["observations"]`` holds **both** players'
  observations, so never hand a whole ``info`` dict to one player: give
  player ``c`` only ``info["observations"][c]``.
* :class:`SingleAgentEnv` (and :class:`SingleAgentGymEnv`) return only the
  learning agent's own observations; the opponent is driven internally and
  only sees its own observations.
* The true board is reachable only via the ``referee`` property (a
  :class:`~fogchess.Game`), intended for labels / evaluation, never as an
  agent input.

Observation protocol (mirrors the Rust ``Agent`` trait, DESIGN.md §5): a
player is told ``reset(color, seed)`` once, then ``observe(obs)`` for *every*
observation it receives — at the start and after every ply (its own plies
included; the observation right after one's own move carries information) —
and ``act(obs)`` with its latest observation whenever it is to move.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

import numpy as np

from ._fogchess import (
    BLACK,
    NUM_ACTIONS,
    NUM_PLANES,
    WHITE,
    Game,
    IllegalMoveError,
    Observation,
)

__all__ = [
    "HAS_GYMNASIUM",
    "CallableOpponent",
    "FogChessEnv",
    "Opponent",
    "RandomOpponent",
    "SingleAgentEnv",
    "SingleAgentGymEnv",
    "as_opponent",
    "play_game",
    "render_observation",
]


# --------------------------------------------------------------------------
# Agent protocol
# --------------------------------------------------------------------------


@runtime_checkable
class Opponent(Protocol):
    """A playing agent. It only ever receives its own Observations."""

    def reset(self, color: int, seed: Optional[int]) -> None:
        """A new game starts; the agent plays ``color`` (0 white, 1 black)."""

    def observe(self, obs: Observation) -> None:
        """Called with every observation the agent receives (start + every ply)."""

    def act(self, obs: Observation) -> int:
        """Return a legal action index for ``obs`` (the latest observation)."""


class RandomOpponent:
    """Uniformly random legal action (engine E0).

    ``seed`` seeds the agent once; a ``seed`` passed to :meth:`reset`
    re-seeds it (``None`` keeps the current random stream).
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)
        self.color: Optional[int] = None

    def reset(self, color: int, seed: Optional[int] = None) -> None:
        self.color = color
        if seed is not None:
            self._rng.seed(seed)

    def observe(self, obs: Observation) -> None:
        pass

    def act(self, obs: Observation) -> int:
        return self._rng.choice(obs.legal_actions())


class CallableOpponent:
    """Adapts a stateless ``fn(obs) -> action`` to the :class:`Opponent` protocol."""

    def __init__(self, fn: Callable[[Observation], int]):
        self.fn = fn

    def reset(self, color: int, seed: Optional[int] = None) -> None:
        pass

    def observe(self, obs: Observation) -> None:
        pass

    def act(self, obs: Observation) -> int:
        return self.fn(obs)

    def __repr__(self) -> str:
        return f"CallableOpponent({self.fn!r})"


OpponentLike = Union[Opponent, Callable[[Observation], int]]


def as_opponent(x: OpponentLike) -> Opponent:
    """Returns ``x`` if it implements :class:`Opponent`, wraps a plain callable."""
    if all(callable(getattr(x, m, None)) for m in ("reset", "observe", "act")):
        return x  # type: ignore[return-value]
    if callable(x):
        return CallableOpponent(x)
    raise TypeError(f"{x!r} is neither an Opponent (reset/observe/act) nor a callable")


def _action(a: Any) -> int:
    try:
        return int(a)
    except (TypeError, ValueError):
        raise TypeError(f"action must be an int, got {a!r}") from None


def _empty_mask() -> np.ndarray:
    return np.zeros(NUM_ACTIONS, dtype=bool)


def _check_color(c: Optional[int], allow_none: bool) -> Optional[int]:
    if c is None and allow_none:
        return None
    if c not in (WHITE, BLACK):
        raise ValueError(f"colour must be 0 (white) or 1 (black), got {c!r}")
    return int(c)  # type: ignore[arg-type]


def _end_flags(game: Game) -> Tuple[bool, bool]:
    """(terminated, truncated); a draw by ``max_plies`` is a truncation."""
    o = game.outcome
    if o is None:
        return False, False
    return (not o.is_truncation), o.is_truncation


# --------------------------------------------------------------------------
# Two-player environment
# --------------------------------------------------------------------------


class FogChessEnv:
    """Two-player, turn-based environment (a referee loop for a driver).

    ``reset()`` / ``step(action)`` return the observation of the player to move
    next. ``info`` contains:

    * ``"legal_action_mask"`` — bool ``(4672,)`` for the player to move (all
      False once the game is over),
    * ``"to_play"`` — 0/1, the player to move,
    * ``"observations"`` — ``(white_obs, black_obs)``: each player's own
      observation after this ply. **Give player c only
      ``info["observations"][c]``**, and give it to them after every ply,
    * ``"ply"`` and ``"outcome"`` (public).

    ``step`` returns ``(obs, reward_for_mover, terminated, truncated, info)``:
    the reward is +1 if the mover just won (captured the king), else 0; a draw
    by ``max_plies`` sets ``truncated=True`` instead of ``terminated``.
    """

    def __init__(self, max_plies: Optional[int] = None, fen: Optional[str] = None):
        self.max_plies = max_plies
        self.fen = fen
        self._game: Optional[Game] = None
        self.seed: Optional[int] = None

    # -- core API ----------------------------------------------------------

    def reset(
        self, seed: Optional[int] = None, fen: Optional[str] = None
    ) -> Tuple[Observation, Dict[str, Any]]:
        """Starts a new game (``fen`` overrides the constructor's start position).

        The environment itself is deterministic; ``seed`` is only recorded
        (``self.seed``) for drivers that seed their agents from it.
        """
        self.seed = seed
        self._game = Game(fen if fen is not None else self.fen, self.max_plies)
        return self._obs_info()

    def step(self, action: int) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
        g = self._require_game()
        if g.is_over():
            raise RuntimeError("the game is over; call reset()")
        mover = g.turn
        g.push_action(_action(action))  # IllegalMoveError leaves the state unchanged
        obs, info = self._obs_info()
        o = g.outcome
        reward = 0.0 if o is None else float(o.reward_for(mover))
        terminated, truncated = _end_flags(g)
        return obs, reward, terminated, truncated, info

    # -- accessors ---------------------------------------------------------

    @property
    def to_play(self) -> int:
        return self._require_game().turn

    @property
    def ply(self) -> int:
        return self._require_game().ply

    @property
    def outcome(self):
        return self._require_game().outcome

    def is_over(self) -> bool:
        return self._require_game().is_over()

    def observation(self, color: int) -> Observation:
        """``color``'s current observation (give it to that player only)."""
        return self._require_game().observation(color)

    @property
    def referee(self) -> Game:
        """The referee :class:`Game` — TRUE BOARD. For labels / evaluation
        only; never pass it (or anything derived from it) to an agent."""
        return self._require_game()

    # -- internals ---------------------------------------------------------

    def _require_game(self) -> Game:
        if self._game is None:
            raise RuntimeError("call reset() first")
        return self._game

    def _obs_info(self) -> Tuple[Observation, Dict[str, Any]]:
        g = self._require_game()
        observations = g.observations()
        to_play = g.turn
        obs = observations[to_play]
        mask = _empty_mask() if g.is_over() else obs.legal_action_mask()
        info = {
            "legal_action_mask": mask,
            "to_play": to_play,
            "observations": observations,
            "ply": g.ply,
            "outcome": g.outcome,
        }
        return obs, info


def play_game(
    white: OpponentLike,
    black: OpponentLike,
    *,
    fen: Optional[str] = None,
    max_plies: Optional[int] = None,
    seed: Optional[int] = None,
) -> Game:
    """Plays one game between two agents and returns the finished referee
    :class:`Game` (outcome, moves, …). Each agent sees only its own
    observations, after every ply. ``seed`` derives the agents' reset seeds."""
    agents = (as_opponent(white), as_opponent(black))
    rng = random.Random(seed)
    game = Game(fen, max_plies)
    for c in (WHITE, BLACK):
        agents[c].reset(c, rng.getrandbits(63) if seed is not None else None)
    last = list(game.observations())
    for c in (WHITE, BLACK):
        agents[c].observe(last[c])
    while not game.is_over():
        c = game.turn
        a = agents[c].act(last[c])
        try:
            game.push_action(_action(a))
        except IllegalMoveError as e:
            raise IllegalMoveError(f"agent {c} ({agents[c]!r}) played an illegal action: {e}") from e
        last = list(game.observations())
        for c2 in (WHITE, BLACK):
            agents[c2].observe(last[c2])
    return game


# --------------------------------------------------------------------------
# Single-agent environment
# --------------------------------------------------------------------------


class SingleAgentEnv:
    """Gym-style single-agent environment against a fixed ``opponent``.

    ``opponent`` is an :class:`Opponent` or any callable ``fn(obs) -> action``
    (default: :class:`RandomOpponent`). It receives only its own observations
    (``observe`` after every ply, ``act`` on its turns).

    ``agent_color``: 0 / 1, or ``None`` to draw the learner's colour at random
    on every ``reset`` (seeded by the reset seed).

    ``reset(seed=None, options=None) -> (obs, info)`` and
    ``step(action) -> (obs, reward, terminated, truncated, info)`` return the
    learner's own :class:`Observation`. The reward is +1 / 0 / −1 at the end
    of the game (0 otherwise); a draw by ``max_plies`` is ``truncated``.
    ``info`` holds only public or learner-own data:

    * ``"legal_action_mask"`` — bool ``(4672,)`` (all False once over),
    * ``"to_play"``, ``"ply"``, ``"agent_color"``, ``"outcome"``,
    * ``"new_observations"`` — every observation the learner received since
      the previous call, oldest first, ending with ``obs`` (it includes the
      observation right after the learner's own move; recurrent / belief-
      tracking agents should consume all of them).

    * ``"illegal_action"`` — True iff this step's action was illegal (see below).

    ``illegal_action`` decides what an illegal learner action does:
    ``"raise"`` (default; ``IllegalMoveError``, state unchanged), ``"lose"``
    (the episode ends: reward −1, ``terminated=True``; the referee game itself
    stays unfinished) or ``"random"`` (a uniformly random legal move is played
    instead).

    ``options`` for ``reset``: ``{"fen": ...}``. If a start position is
    already decided (or the opponent wins before the learner moves) the
    returned observation is terminal (``obs.is_terminal``).
    """

    def __init__(
        self,
        opponent: Optional[OpponentLike] = None,
        agent_color: Optional[int] = WHITE,
        max_plies: Optional[int] = None,
        fen: Optional[str] = None,
        illegal_action: str = "raise",
    ):
        if illegal_action not in ("raise", "lose", "random"):
            raise ValueError(f"illegal_action must be 'raise', 'lose' or 'random', got {illegal_action!r}")
        self.illegal_action = illegal_action
        self.opponent: Opponent = as_opponent(opponent if opponent is not None else RandomOpponent())
        self._color_cfg = _check_color(agent_color, allow_none=True)
        self.max_plies = max_plies
        self.fen = fen
        self._rng = random.Random()
        self._game: Optional[Game] = None
        self._color: int = WHITE if self._color_cfg is None else self._color_cfg
        self._agent_obs: Optional[Observation] = None
        self._opp_obs: Optional[Observation] = None
        self._pending: List[Observation] = []
        self._forfeited = False

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Observation, Dict[str, Any]]:
        options = dict(options or {})
        fen = options.pop("fen", self.fen)
        if options:
            raise ValueError(f"unknown reset options: {sorted(options)}")
        if seed is not None:
            self._rng.seed(seed)
        self._color = self._rng.randrange(2) if self._color_cfg is None else self._color_cfg
        opp_seed = self._rng.getrandbits(63)
        self._game = Game(fen, self.max_plies)
        self._pending = []
        self._forfeited = False
        self.opponent.reset(1 - self._color, opp_seed)
        self._broadcast()
        self._run_opponent()
        return self._agent_obs, self._info(False)  # type: ignore[return-value]

    def step(self, action: int) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
        g = self._require_game()
        if self.is_over():
            raise RuntimeError("the episode is over; call reset()")
        if g.turn != self._color:  # cannot happen through the public API
            raise RuntimeError("not the agent's turn")
        illegal = False
        try:
            g.push_action(_action(action))  # IllegalMoveError leaves the state unchanged
        except IllegalMoveError:
            if self.illegal_action == "raise":
                raise
            illegal = True
            if self.illegal_action == "lose":
                self._forfeited = True
                self._pending = []
                return self._agent_obs, -1.0, True, False, self._info(True)  # type: ignore[return-value]
            g.push_action(self._rng.choice(g.legal_actions()))
        self._pending = []
        self._broadcast()
        self._run_opponent()
        o = g.outcome
        reward = 0.0 if o is None else float(o.reward_for(self._color))
        terminated, truncated = _end_flags(g)
        return self._agent_obs, reward, terminated, truncated, self._info(illegal)  # type: ignore[return-value]

    def is_over(self) -> bool:
        """The episode has ended (game over, or forfeited by an illegal action)."""
        return self._forfeited or self._require_game().is_over()

    # -- accessors ---------------------------------------------------------

    @property
    def agent_color(self) -> int:
        """The learner's colour in the current episode."""
        return self._color

    @property
    def last_observation(self) -> Optional[Observation]:
        """The learner's latest observation."""
        return self._agent_obs

    def legal_action_mask(self) -> np.ndarray:
        if self.is_over() or self._agent_obs is None:
            return _empty_mask()
        return self._agent_obs.legal_action_mask()

    @property
    def referee(self) -> Game:
        """The referee :class:`Game` — TRUE BOARD. For labels / evaluation
        only; never pass it (or anything derived from it) to an agent."""
        return self._require_game()

    def render(self, **kwargs: Any) -> str:
        """Text rendering of the learner's latest observation."""
        if self._agent_obs is None:
            raise RuntimeError("call reset() first")
        return render_observation(self._agent_obs, **kwargs)

    # -- internals ---------------------------------------------------------

    def _require_game(self) -> Game:
        if self._game is None:
            raise RuntimeError("call reset() first")
        return self._game

    def _broadcast(self) -> None:
        """After every ply: each side gets its own observation."""
        g = self._require_game()
        observations = g.observations()
        self._agent_obs = observations[self._color]
        self._opp_obs = observations[1 - self._color]
        self._pending.append(self._agent_obs)
        self.opponent.observe(self._opp_obs)

    def _run_opponent(self) -> None:
        g = self._require_game()
        while not g.is_over() and g.turn != self._color:
            a = self.opponent.act(self._opp_obs)  # type: ignore[arg-type]
            try:
                g.push_action(_action(a))
            except IllegalMoveError as e:
                raise IllegalMoveError(f"opponent {self.opponent!r} played an illegal action: {e}") from e
            self._broadcast()

    def _info(self, illegal: bool) -> Dict[str, Any]:
        g = self._require_game()
        return {
            "legal_action_mask": self.legal_action_mask(),
            "to_play": g.turn,
            "ply": g.ply,
            "agent_color": self._color,
            "outcome": g.outcome,
            "new_observations": tuple(self._pending),
            "illegal_action": illegal,
        }


# --------------------------------------------------------------------------
# Optional gymnasium wrapper
# --------------------------------------------------------------------------

try:  # gymnasium is optional
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
except ImportError:  # pragma: no cover - exercised only without gymnasium
    _gym = None
    _spaces = None

HAS_GYMNASIUM = _gym is not None


class GymnasiumMissing(ImportError):
    """Raised when the gymnasium wrapper is requested without gymnasium
    installed (check :data:`HAS_GYMNASIUM` to test for it)."""


if _gym is not None:

    class SingleAgentGymEnv(_gym.Env):
        """``gymnasium.Env`` version of :class:`SingleAgentEnv`.

        Observations are dicts of arrays computed from the learner's own
        :class:`Observation`: ``{"planes": float32 (16, 8, 8), "action_mask":
        int8 (4672,)}``; ``action_space = Discrete(4672)``. Use the mask (or
        ``illegal_action="lose"``/``"random"``): by default an illegal action
        raises ``IllegalMoveError``. ``info`` is the
        :class:`SingleAgentEnv` info plus ``"observation"`` (the learner's
        :class:`Observation`). :meth:`action_masks` serves sb3-contrib's
        ``MaskablePPO``.
        """

        metadata = {"render_modes": ["ansi"], "render_fps": 4}

        def __init__(
            self,
            opponent: Optional[OpponentLike] = None,
            agent_color: Optional[int] = WHITE,
            max_plies: Optional[int] = None,
            fen: Optional[str] = None,
            illegal_action: str = "raise",
            render_mode: Optional[str] = None,
        ):
            if render_mode not in (None, "ansi"):
                raise ValueError(f"unsupported render_mode {render_mode!r}")
            self.render_mode = render_mode
            self.env = SingleAgentEnv(opponent, agent_color, max_plies, fen, illegal_action)
            self.observation_space = _spaces.Dict(
                {
                    "planes": _spaces.Box(0.0, 1.0, (NUM_PLANES, 8, 8), np.float32),
                    "action_mask": _spaces.MultiBinary(NUM_ACTIONS),
                }
            )
            self.action_space = _spaces.Discrete(NUM_ACTIONS)

        @staticmethod
        def _encode(obs: Observation, info: Dict[str, Any]) -> Dict[str, np.ndarray]:
            return {
                "planes": obs.planes(),
                "action_mask": info["legal_action_mask"].astype(np.int8),
            }

        def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
            super().reset(seed=seed)
            obs, info = self.env.reset(seed=seed, options=options)
            info["observation"] = obs
            return self._encode(obs, info), info

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info["observation"] = obs
            return self._encode(obs, info), reward, terminated, truncated, info

        def action_masks(self) -> np.ndarray:
            return self.env.legal_action_mask()

        def render(self):
            if self.render_mode == "ansi":
                return self.env.render()
            return None

    if "fogchess/FogChess-v0" not in _gym.registry:
        _gym.register(id="fogchess/FogChess-v0", entry_point="fogchess.env:SingleAgentGymEnv")


def __getattr__(name: str):
    if name == "SingleAgentGymEnv":
        raise GymnasiumMissing(
            "fogchess.SingleAgentGymEnv needs gymnasium: pip install gymnasium "
            "(the plain SingleAgentEnv works without it)"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_UNICODE = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}
_FILES = "abcdefgh"
_NAMES = ("white", "black")


def render_observation(
    obs: Observation,
    *,
    perspective: str = "observer",
    unicode: bool = False,
    fog: str = "?",
    empty: str = "·",
) -> str:
    """Pretty text board of what ``obs``'s observer knows (no hidden info).

    ``perspective``: ``"observer"`` (default; own pieces at the bottom, files
    a..h left to right — the orientation of ``obs.planes()``), ``"rotated"``
    (board turned 180° for Black, as a Black player sees it) or ``"white"``.
    Fogged squares show ``fog``, visible empty squares ``empty``.
    """
    if not isinstance(obs, Observation):
        raise TypeError(f"expected an Observation, got {type(obs).__name__}")
    if perspective not in ("observer", "rotated", "white"):
        raise ValueError(f"bad perspective {perspective!r}")
    black_view = obs.observer == BLACK and perspective != "white"
    ranks = range(8) if black_view else range(7, -1, -1)
    files = range(7, -1, -1) if (black_view and perspective == "rotated") else range(8)
    known = dict(obs.own_pieces())
    known.update(obs.visible_enemy_pieces())
    visible = set(obs.visible_squares())

    turn = "your move" if obs.is_my_turn else f"{_NAMES[obs.side_to_move]} to move"
    lines = [
        f"{_NAMES[obs.observer]}'s view | ply {obs.ply} | {turn}"
        + (f" | last own move {obs.last_own_move}" if obs.last_own_move else "")
    ]
    for r in ranks:
        cells = []
        for f in files:
            sq = f"{_FILES[f]}{r + 1}"
            if sq in known:
                p = known[sq]
                cells.append(_UNICODE[p] if unicode else p)
            elif sq in visible:
                cells.append(empty)
            else:
                cells.append(fog)
        lines.append(f"{r + 1} " + " ".join(cells))
    lines.append("  " + " ".join(_FILES[f] for f in files))
    kq = lambda t: "".join(ch if b else "-" for ch, b in zip("KQ", t))  # noqa: E731
    lines.append(
        f"castling rights {kq(obs.own_castling)} | castling legal now {kq(obs.castle_legal)}"
        f" | e.p. {obs.ep_square or '-'}"
    )
    if obs.outcome is not None:
        o = obs.outcome
        lines.append(f"game over: {o.result} ({o.reason})")
    return "\n".join(lines)
