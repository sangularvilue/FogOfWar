"""Type stubs for the Rust extension ``fogchess._fogchess``.

Orientation of every board-shaped array: ``[..., rank, file]`` from the
observer's side — rank 0 is the observer's back rank (rows are flipped
vertically for Black), file 0 is the a-file (never mirrored). Square names
and UCI strings are always absolute.
"""

from typing import Any, Iterable, Optional, Tuple

import numpy as np
import numpy.typing as npt

NUM_PLANES: int  # 16
NUM_ACTIONS: int  # 4672 (AlphaZero 8x8x73)
WHITE: int  # 0
BLACK: int  # 1
START_FEN: str
OBS_BYTES_LEN: int  # 115
NUM_FEATURE_PLANES: int  # 41 (FeatureEncoder v2, the latest version)
FEATURES_VERSION: int  # 2
FEATURE_VERSIONS: list[int]  # [1, 2]
FEATURE_PLANE_NAMES: list[str]  # of the latest version
DEFAULT_BELIEF_STATES: int  # 20000 (v2 feature-belief cap)
TOKEN_FORMAT_VERSION: int  # 1 (Tokenizer)
TOKEN_FIELDS: int  # 8 int32 columns per token row
TOKEN_FIELD_NAMES: list[str]  # type, ply, square, content, promo, flags, ep, outcome
TOKEN_CONTENT_NAMES: list[str]  # the 14 square-content classes
NUM_TOKEN_CONTENTS: int  # 14
__version__: str

class IllegalMoveError(ValueError):
    """An illegal move/action was pushed, or the game is already over."""

class Outcome:
    """How a finished game ended (public: both players learn it)."""

    def __init__(self, winner: Optional[int], reason: str) -> None: ...
    @property
    def winner(self) -> Optional[int]:
        """0 (white), 1 (black) or None (draw)."""
    @property
    def reason(self) -> str:
        """'king_captured', 'fifty_move', 'repetition', 'no_legal_moves' or 'max_plies'."""
    @property
    def result(self) -> str:
        """'1-0', '0-1' or '1/2-1/2'."""
    @property
    def is_draw(self) -> bool: ...
    @property
    def is_truncation(self) -> bool:
        """Draw by the configured ply cap (treat as truncation when training)."""
    def score_for(self, color: int) -> float:
        """1.0 / 0.5 / 0.0 from ``color``'s point of view."""
    def reward_for(self, color: int) -> float:
        """+1 / 0 / -1 from ``color``'s point of view."""
    def to_dict(self) -> dict: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class Observation:
    """One player's view of the game (immutable, hashable, picklable).

    The only game information a playing agent may receive. Created by
    ``Game.observation`` / ``Observation.from_bytes`` (no public constructor).
    """

    @property
    def observer(self) -> int: ...
    @property
    def side_to_move(self) -> int: ...
    @property
    def ply(self) -> int: ...
    @property
    def is_my_turn(self) -> bool: ...
    @property
    def is_terminal(self) -> bool: ...
    @property
    def visible(self) -> npt.NDArray[np.bool_]:
        """Bool (8, 8), observer orientation."""
    def visible_squares(self) -> list[str]: ...
    def is_visible(self, square: str) -> bool: ...
    def own_pieces(self) -> dict[str, str]:
        """{square: FEN letter} of the observer's pieces."""
    def visible_enemy_pieces(self) -> dict[str, str]:
        """{square: FEN letter} of enemy pieces on visible squares."""
    def known_piece_at(self, square: str) -> Optional[str]: ...
    @property
    def own_castling(self) -> Tuple[bool, bool]:
        """(kingside, queenside) castling rights still held."""
    @property
    def castle_legal(self) -> Tuple[bool, bool]:
        """(kingside, queenside) castling legal now if the observer were to move."""
    @property
    def ep_square(self) -> Optional[str]: ...
    @property
    def last_own_move(self) -> Optional[str]: ...
    @property
    def outcome(self) -> Optional[Outcome]: ...
    def bitboards(self) -> Tuple[int, list[int], list[int]]:
        """(visible, own[P..K], enemy_visible[P..K]) as absolute u64 bitboards."""
    def planes(self) -> npt.NDArray[np.float32]:
        """Float32 (16, 8, 8): own P..K, visible enemy P..K, visible, K-right, Q-right, ones."""
    def legal_moves(self) -> list[str]: ...
    def legal_actions(self) -> list[int]: ...
    def legal_action_mask(self) -> npt.NDArray[np.bool_]:
        """Bool (4672,)."""
    def action_to_move(self, action: int, legal_only: bool = False) -> Optional[str]: ...
    def move_to_action(self, uci: str) -> int: ...
    def same_info(self, other: Observation) -> bool:
        """Equal in every field except ply, last_own_move and outcome."""
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> Observation: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class Game:
    """The referee. REFEREE ONLY: holds the true board; give agents only
    ``game.observation(color)``."""

    def __init__(self, fen: Optional[str] = None, max_plies: Optional[int] = None) -> None: ...
    @staticmethod
    def from_moves(
        moves: list[str], fen: Optional[str] = None, max_plies: Optional[int] = None
    ) -> Game: ...
    def fen(self) -> str: ...
    def start_fen(self) -> str: ...
    @property
    def turn(self) -> int: ...
    @property
    def ply(self) -> int: ...
    @property
    def max_plies(self) -> Optional[int]: ...
    @property
    def halfmove_clock(self) -> int: ...
    def repetition_count(self) -> int: ...
    def legal_moves(self) -> list[str]: ...
    def legal_actions(self) -> list[int]: ...
    def push(self, uci: str) -> None: ...
    def push_action(self, action: int) -> str:
        """Plays the legal move with this action index; returns its UCI."""
    def observation(self, color: int) -> Observation: ...
    def observations(self) -> Tuple[Observation, Observation]:
        """(white_observation, black_observation)."""
    @property
    def outcome(self) -> Optional[Outcome]: ...
    def is_over(self) -> bool: ...
    def result(self) -> Optional[str]: ...
    def moves(self) -> list[str]: ...
    def copy(self) -> Game: ...
    def piece_at(self, square: str) -> Optional[str]: ...
    def board(self) -> dict[str, str]: ...
    def true_board_planes(self, color: int) -> npt.NDArray[np.float32]:
        """REFEREE / TRAINING-LABEL ONLY. Float32 (12, 8, 8): own P..K, enemy P..K."""
    def hidden_enemy_planes(self, color: int) -> npt.NDArray[np.float32]:
        """REFEREE / TRAINING-LABEL ONLY. Float32 (6, 8, 8): enemy P..K on fogged squares."""

def stack_planes(
    observations: Iterable[Observation], out: Optional[npt.NDArray[np.float32]] = None
) -> npt.NDArray[np.float32]:
    """(N, 16, 8, 8). ``out``: reusable float32 C-contiguous buffer of exactly that shape."""

def stack_masks(
    observations: Iterable[Observation], out: Optional[npt.NDArray[np.bool_]] = None
) -> npt.NDArray[np.bool_]:
    """(N, 4672). ``out``: reusable bool C-contiguous buffer of exactly that shape."""

def encode_batch(
    observations: Iterable[Observation],
    planes_out: Optional[npt.NDArray[np.float32]] = None,
    masks_out: Optional[npt.NDArray[np.bool_]] = None,
) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """(planes (N, 16, 8, 8), masks (N, 4672))."""


class Engine:
    """A Rust engine behind the Opponent protocol. Accepts only Observations
    (anything else, in particular a Game, raises TypeError)."""

    def __init__(
        self,
        spec: str,
        seed: int = 0,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
        time_ms: Optional[int] = None,
    ) -> None:
        """``time_ms``: wall-clock limit per move for searching engines that
        support it (not reproducible; for interactive play)."""
    def reset(self, color: int, seed: Optional[int] = None) -> None: ...
    def observe(self, obs: Observation) -> None: ...
    def act(self, obs: Observation) -> int:
        """Action index sampled from the engine's policy with its seeded RNG."""
    def policy(self, obs: Observation) -> npt.NDArray[np.float32]:
        """Dense (4672,) distribution over the legal actions."""
    def policy_moves(self, obs: Observation) -> list[Tuple[str, float]]: ...
    def last_info(self) -> Optional[dict[str, Any]]:
        """{"value": float | None, "belief_size": int | None, "notes": str}."""
    @property
    def name(self) -> str: ...
    @property
    def spec(self) -> str: ...
    @property
    def seed(self) -> int: ...
    @property
    def limits(self) -> dict[str, Optional[int]]:
        """{"nodes", "depth", "time_ms"} as passed to the constructor."""
    @property
    def color(self) -> Optional[int]: ...

class Belief:
    """Positions consistent with ONE player's own observation stream
    (fow-belief): exact while |P| <= max_states, an unbiased weighted sample
    beyond. Accepts only that player's Observations (a Game raises
    TypeError, the other player's observation ValueError)."""

    def __init__(self, color: int, max_states: int = 100000, seed: int = 0) -> None: ...
    def update(self, obs: Observation) -> None:
        """Feed every observation of the stream, in order (GIL released)."""
    def marginals(self) -> npt.NDArray[np.float32]:
        """(7, 8, 8), observer orientation: P(enemy P,N,B,R,Q,K on the
        square), then P(empty)."""
    def __len__(self) -> int: ...
    @property
    def color(self) -> int: ...
    @property
    def ply(self) -> int: ...
    @property
    def status(self) -> str:
        """"exact", "sampled" or "approximate"."""
    def entropy(self) -> float: ...

class FeatureEncoder:
    """NN input features (docs/FEATURES.md) from one player's own
    observation stream: reset(color), then observe(obs) for every observation.
    version 1: 32 planes; version 2 (default): v1 + 9 belief planes from a
    belief tracker (cap belief_states) on the same stream."""

    def __init__(
        self, color: Optional[int] = None, version: Optional[int] = None, belief_states: Optional[int] = None
    ) -> None: ...
    def reset(self, color: int) -> None: ...
    def observe(self, obs: Observation) -> None: ...
    def planes(self) -> npt.NDArray[np.float32]:
        """Float32 (num_planes, 8, 8), observer orientation."""
    def planes_u8(self) -> npt.NDArray[np.uint8]:
        """round(planes() * 255) — the form stored by generate_games."""
    def config(self) -> dict[str, Any]:
        """{"version", "num_planes", "belief_states"} (what checkpoints record)."""
    def belief_info(self) -> Optional[dict[str, Any]]:
        """v2: {"len", "status", "entropy"} of the feature belief; None for v1."""
    @property
    def num_planes(self) -> int: ...
    @property
    def version(self) -> int: ...
    @property
    def version_id(self) -> str: ...
    @property
    def belief_states(self) -> Optional[int]: ...
    @property
    def plane_names(self) -> list[str]: ...
    @property
    def color(self) -> Optional[int]: ...
    @property
    def ply(self) -> Optional[int]: ...

class Tokenizer:
    """Raw observation-stream tokens (python/fogchess/seq/README.md): reset(color),
    then observe(obs) for every observation of that player; returns the new
    tokens as int32 rows (k, TOKEN_FIELDS): changed squares, then one step row."""

    def __init__(self, color: Optional[int] = None) -> None: ...
    def reset(self, color: int) -> None: ...
    def observe(self, obs: Observation) -> npt.NDArray[np.int32]: ...
    def board(self) -> npt.NDArray[np.uint8]:
        """Oriented square contents (8, 8) after the latest observation."""
    @property
    def color(self) -> Optional[int]: ...
    @property
    def observations(self) -> int: ...

def decode_tokens(rows: npt.NDArray[np.int32], color: Optional[int] = None) -> list[Observation]:
    """Every observation of a token stream, rebuilt exactly (inverse of Tokenizer)."""

def replay_games(
    actions: npt.NDArray[np.int64], offsets: npt.NDArray[np.int64], max_plies: Optional[int] = 300
) -> dict[str, Any]:
    """Replays games (move lists as mover-oriented actions) from the start:
    both players' token streams, per-decision legal actions, belief labels."""
class VecEnv:
    """N learner-vs-opponent games stepped in parallel in Rust (fow-rl).
    The learner's inputs come from an encoder fed only its own
    observations; "external:<label>" opponents are driven by the caller
    (external_requests / step_external) and get their own inputs. The true
    board is available only as belief_targets() labels."""

    def __init__(
        self,
        num_envs: int,
        opponents: Any,
        seed: int = 0,
        threads: int = 1,
        max_plies: int = 300,
        learner_color: Any = None,
        features_version: Optional[int] = None,
        belief_states: Optional[int] = None,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
        encoding: str = "planes",
    ) -> None: ...
    def reset(self, seed: Optional[int] = None) -> Optional[dict[str, Any]]:
        """Results dict, or None while external opponents must move first."""
    def step(self, actions: Any) -> Optional[dict[str, Any]]:
        """One learner action per env; results dict or None (externals pending)."""
    def external_requests(self) -> Optional[dict[str, Any]]:
        """{"env", "opponent", "color", "planes" | "raw", "action_mask"} or None."""
    def step_external(self, env: Any, actions: Any) -> Optional[dict[str, Any]]: ...
    def results(self) -> dict[str, Any]:
        """{"planes" | "raw", "action_mask", "reward", "terminated", "truncated",
        "learner_color", "opponent", "ply", "episodes"}."""
    def belief_targets(self) -> Tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
        """LABELS only (true board, learner orientation) and the hidden-square mask."""
    def set_opponents(self, opponents: Any) -> list[int]: ...
    def counters(self) -> dict[str, int]: ...
    def learner_observation(self, i: int) -> Observation: ...
    def external_observation(self, i: int) -> Optional[Observation]: ...
    def __len__(self) -> int: ...
    @property
    def opponent_names(self) -> list[str]: ...
    @property
    def mix(self) -> list[tuple[str, float]]: ...
    @property
    def external_ids(self) -> list[int]: ...
    @property
    def num_envs(self) -> int: ...
    @property
    def num_planes(self) -> int: ...
    @property
    def threads(self) -> int: ...
    @property
    def max_plies(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def features(self) -> Optional[dict[str, Any]]: ...
    @property
    def encoding(self) -> str: ...
    @property
    def episodes(self) -> npt.NDArray[np.int64]: ...

def feature_plane_names(version: Optional[int] = None) -> list[str]: ...
def num_feature_planes(version: Optional[int] = None) -> int: ...

def generate_games(
    white_specs: list[str],
    black_specs: list[str],
    games: int,
    seed: int = 0,
    threads: int = 0,
    max_plies: int = 300,
    opening_random_plies: int = 0,
    opening_random_prob: float = 1.0,
    temperature: float = 1.0,
    game_offset: int = 0,
    nodes: Optional[int] = None,
    depth: Optional[int] = None,
    features_version: Optional[int] = None,
    belief_states: Optional[int] = None,
) -> dict[str, Any]:
    """Engine-vs-engine imitation data: per-decision and per-game NumPy
    arrays plus metadata (see python/README.md, "Data format")."""

def engine_names() -> list[str]: ...
def engine_help() -> str: ...
def engine_info() -> list[dict[str, Any]]:
    """Per engine of engine_names(): {"name", "id", "summary",
    "params": [{"key", "default", "help"}, ...]}."""
