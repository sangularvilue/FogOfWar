"""fogchess: Fog of War chess (Rust core) for Python.

Information isolation
---------------------
Playing agents must only ever receive :class:`Observation` objects. The true
board is reachable only through the referee :class:`Game` (whose
board-revealing methods are documented as REFEREE ONLY). The environments in
:mod:`fogchess.env` never pass a ``Game`` (or anything derived from the true
board) to an agent.

Quick reference
---------------
``Game(fen=None, max_plies=None)``      referee (true board; never give to agents)
``Observation``                         one player's view (immutable, picklable)
``Outcome``                             winner / reason / result of a finished game
``stack_planes`` / ``stack_masks``      batched NN encoders
``FogChessEnv``                         two-player turn-based environment
``SingleAgentEnv``                      gym-style env vs an ``Opponent``
``Engine(spec, seed=0)``                Rust engine (random/greedy/scout/guardian/bayes/search/issearch) as an ``Opponent``
``FeatureEncoder(version=2)``           NN input features from one player's observation stream (v1: 32, v2: 41 planes)
``Belief(color)``                      positions consistent with one player's own observations; marginals
``Tokenizer(color)``                    raw observation-stream tokens for sequence models (``decode_tokens`` inverts them)
``replay_games``                        both players' token streams + training labels of games rebuilt from move lists
``generate_games``                      parallel engine-vs-engine imitation data (dict of arrays)
``fogchess.nn``                         PyTorch model / training / NNAgent (needs torch; import explicitly)
``fogchess.seq``                        sequence (transformer) model over the token stream / SeqAgent (needs torch)
``VecEnv(num_envs, opponents)``         batched Rust RL env: N learner games vs engines / external opponents
``fogchess.rl``                         PPO + league on ``VecEnv`` (needs torch; import explicitly)
``fogchess.play``                       desktop GUI: play against any engine or network (``python -m fogchess.play``)
"""

from ._fogchess import (
    BLACK,
    DEFAULT_BELIEF_STATES,
    FEATURE_PLANE_NAMES,
    FEATURE_VERSIONS,
    FEATURES_VERSION,
    NUM_ACTIONS,
    NUM_FEATURE_PLANES,
    NUM_PLANES,
    NUM_TOKEN_CONTENTS,
    OBS_BYTES_LEN,
    START_FEN,
    TOKEN_CONTENT_NAMES,
    TOKEN_FIELD_NAMES,
    TOKEN_FIELDS,
    TOKEN_FORMAT_VERSION,
    WHITE,
    Belief,
    Engine,
    FeatureEncoder,
    Game,
    IllegalMoveError,
    Observation,
    Outcome,
    Tokenizer,
    VecEnv,
    __version__,
    decode_tokens,
    encode_batch,
    engine_help,
    engine_info,
    engine_names,
    feature_plane_names,
    generate_games,
    num_feature_planes,
    replay_games,
    stack_masks,
    stack_planes,
)
from .env import (
    HAS_GYMNASIUM,
    CallableOpponent,
    FogChessEnv,
    Opponent,
    RandomOpponent,
    SingleAgentEnv,
    as_opponent,
    play_game,
    render_observation,
)

__all__ = [
    "BLACK",
    "DEFAULT_BELIEF_STATES",
    "FEATURE_PLANE_NAMES",
    "FEATURE_VERSIONS",
    "FEATURES_VERSION",
    "HAS_GYMNASIUM",
    "NUM_ACTIONS",
    "NUM_FEATURE_PLANES",
    "NUM_PLANES",
    "NUM_TOKEN_CONTENTS",
    "OBS_BYTES_LEN",
    "START_FEN",
    "TOKEN_CONTENT_NAMES",
    "TOKEN_FIELD_NAMES",
    "TOKEN_FIELDS",
    "TOKEN_FORMAT_VERSION",
    "WHITE",
    "Belief",
    "CallableOpponent",
    "Engine",
    "FeatureEncoder",
    "FogChessEnv",
    "Game",
    "IllegalMoveError",
    "Observation",
    "Opponent",
    "Outcome",
    "RandomOpponent",
    "SingleAgentEnv",
    "Tokenizer",
    "VecEnv",
    "__version__",
    "as_opponent",
    "decode_tokens",
    "encode_batch",
    "engine_help",
    "engine_info",
    "engine_names",
    "feature_plane_names",
    "generate_games",
    "num_feature_planes",
    "play_game",
    "render_observation",
    "replay_games",
    "stack_masks",
    "stack_planes",
]


def __getattr__(name):
    # The gymnasium wrapper is optional: resolve it lazily so that importing
    # fogchess never requires gymnasium.
    if name == "SingleAgentGymEnv":
        from . import env

        return env.SingleAgentGymEnv
    raise AttributeError(f"module 'fogchess' has no attribute {name!r}")
