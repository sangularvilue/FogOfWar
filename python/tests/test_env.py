"""Environments, the Opponent protocol and information isolation."""

from __future__ import annotations

import random

import numpy as np
import pytest

import fogchess as fc
from fogchess import env as fenv


def _contains_game(x, depth=0) -> bool:
    """Recursively looks for a referee Game anywhere inside `x`."""
    if isinstance(x, fc.Game):
        return True
    if depth > 4:
        return False
    if isinstance(x, dict):
        return any(_contains_game(v, depth + 1) for v in x.values())
    if isinstance(x, (list, tuple, set)):
        return any(_contains_game(v, depth + 1) for v in x)
    return False


class SpyOpponent(fc.RandomOpponent):
    """Random play while recording every argument it receives."""

    def __init__(self, seed=None):
        super().__init__(seed)
        self.calls = []

    def reset(self, color, seed=None):
        assert color in (0, 1) and (seed is None or isinstance(seed, int))
        self.calls.append(("reset", color, seed))
        super().reset(color, seed)

    def observe(self, obs):
        assert type(obs) is fc.Observation and obs.observer == self.color
        self.calls.append(("observe", obs))

    def act(self, obs):
        assert type(obs) is fc.Observation and obs.observer == self.color and obs.is_my_turn
        # act always gets the most recently observed observation
        assert self.calls[-1] == ("observe", obs)
        self.calls.append(("act", obs))
        return super().act(obs)


def test_two_player_env_random_games():
    env = fc.FogChessEnv()
    rng = random.Random(0)
    ends = set()
    for episode in range(100):
        obs, info = env.reset(seed=episode)
        assert set(info) >= {"legal_action_mask", "to_play", "observations", "ply", "outcome"}
        done = False
        while not done:
            assert obs.observer == info["to_play"] == env.to_play and obs.is_my_turn
            w, b = info["observations"]
            assert (w.observer, b.observer) == (0, 1) and info["observations"][obs.observer] == obs
            np.testing.assert_array_equal(info["legal_action_mask"], obs.legal_action_mask())
            assert not _contains_game(info)
            mover = env.to_play
            action = rng.choice(np.flatnonzero(info["legal_action_mask"]).tolist())
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            o = info["outcome"]
            if o is None:
                assert reward == 0.0 and not done
            else:
                assert done and not info["legal_action_mask"].any()
                assert reward == (1.0 if o.winner == mover else 0.0)
                assert obs.outcome == o == info["observations"][1 - obs.observer].outcome
                ends.add(o.reason)
        with pytest.raises(RuntimeError):
            env.step(0)
    assert "king_captured" in ends


def test_two_player_env_truncation_and_illegal():
    env = fc.FogChessEnv(max_plies=6)
    obs, info = env.reset()
    with pytest.raises(fc.IllegalMoveError):
        env.step(0)  # a1 north 1: blocked by the own pawn
    assert env.ply == 0
    truncated = False
    for _ in range(6):
        obs, reward, terminated, truncated, info = env.step(obs.legal_actions()[0])
        if terminated or truncated:
            break
    if not terminated:
        assert truncated and env.outcome.reason == "max_plies" and reward == 0.0
    with pytest.raises(RuntimeError):
        fc.FogChessEnv().step(0)
    obs, _ = env.reset(fen="8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1")
    assert "a7a8q" in obs.legal_moves()


@pytest.mark.parametrize("agent_color", [fc.WHITE, fc.BLACK, None])
def test_single_agent_env_episodes(agent_color):
    spy = SpyOpponent(seed=1)
    env = fc.SingleAgentEnv(spy, agent_color=agent_color)
    rng = random.Random(2)
    colors = set()
    for episode in range(40):
        spy.calls.clear()
        obs, info = env.reset(seed=1000 + episode)
        me = env.agent_color
        colors.add(me)
        assert info["agent_color"] == me
        total_new = list(info["new_observations"])
        reward, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            # The learner only ever gets its own Observation, at its turn.
            assert type(obs) is fc.Observation and obs.observer == me and obs.is_my_turn
            assert info["new_observations"][-1] is obs
            assert all(type(o) is fc.Observation and o.observer == me for o in info["new_observations"])
            assert not _contains_game(info)
            mask = info["legal_action_mask"]
            assert int(mask.sum()) == len(obs.legal_moves())
            action = rng.choice(np.flatnonzero(mask).tolist())
            obs, reward, terminated, truncated, info = env.step(action)
            new = info["new_observations"]
            total_new.extend(new)
            # First new observation is the one right after the learner's own move.
            assert new[0].last_own_move is not None
            assert reward in (-1.0, 0.0, 1.0)
        game = env.referee
        o = game.outcome
        assert o is not None and obs.outcome == o and info["outcome"] == o
        assert reward == o.reward_for(me)
        assert not info["legal_action_mask"].any()
        # The learner received one observation per position, in order.
        assert [x.ply for x in total_new] == list(range(game.ply + 1))
        # The opponent was reset once, then observed every position, in order.
        assert spy.calls[0] == ("reset", 1 - me, spy.calls[0][2])
        observed = [c[1] for c in spy.calls if c[0] == "observe"]
        assert [x.ply for x in observed] == list(range(game.ply + 1))
        assert all(x.observer == 1 - me for x in observed)
        acts = [c for c in spy.calls if c[0] == "act"]
        assert len(acts) == sum(1 for x in observed[:-1] if x.is_my_turn)
        with pytest.raises(RuntimeError):
            env.step(0)
    if agent_color is None:
        assert colors == {0, 1}


def test_single_agent_env_determinism_and_callable_opponent():
    def first_legal(obs):
        assert type(obs) is fc.Observation
        return obs.legal_actions()[0]

    def run(seed):
        env = fc.SingleAgentEnv(fc.RandomOpponent(), agent_color=None, max_plies=80)
        obs, info = env.reset(seed=seed)
        rng = random.Random(seed)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(rng.choice(obs.legal_actions()))
            done = term or trunc
        return env.referee.moves(), env.agent_color

    assert run(5) == run(5)
    env = fc.SingleAgentEnv(first_legal, agent_color=fc.BLACK, max_plies=10)
    obs, info = env.reset(seed=0)
    assert env.referee.moves() == ["b1c3"]  # white's lowest legal action index
    assert isinstance(env.opponent, fc.CallableOpponent)
    with pytest.raises(fc.IllegalMoveError):
        env.step(0)
    with pytest.raises(TypeError):
        fc.SingleAgentEnv(opponent=42)
    with pytest.raises(ValueError):
        fc.SingleAgentEnv(agent_color=2)
    assert "black's view" in env.render()


def test_illegal_action_policies():
    env = fc.SingleAgentEnv(agent_color=fc.WHITE, illegal_action="lose")
    obs, info = env.reset(seed=0)
    assert info["illegal_action"] is False
    obs2, reward, terminated, truncated, info = env.step(0)
    assert (reward, terminated, truncated, info["illegal_action"]) == (-1.0, True, False, True)
    assert obs2 is obs and info["new_observations"] == () and not info["legal_action_mask"].any()
    assert env.is_over() and env.referee.ply == 0
    with pytest.raises(RuntimeError):
        env.step(obs.legal_actions()[0])
    env = fc.SingleAgentEnv(agent_color=fc.WHITE, illegal_action="random")
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(0)
    assert info["illegal_action"] and env.referee.ply == 2 and obs.is_my_turn
    with pytest.raises(ValueError):
        fc.SingleAgentEnv(illegal_action="ignore")


def test_illegal_opponent_is_reported():
    env = fc.SingleAgentEnv(lambda obs: 0, agent_color=fc.BLACK)
    with pytest.raises(fc.IllegalMoveError, match="opponent"):
        env.reset()


def test_play_game():
    white, black = SpyOpponent(), SpyOpponent()
    game = fc.play_game(white, black, seed=3, max_plies=200)
    assert game.is_over()
    for spy, color in ((white, 0), (black, 1)):
        assert spy.calls[0][0] == "reset" and spy.calls[0][1] == color
        observed = [c[1] for c in spy.calls if c[0] == "observe"]
        assert [o.ply for o in observed] == list(range(game.ply + 1))
    again = fc.play_game(SpyOpponent(), SpyOpponent(), seed=3, max_plies=200)
    assert again.moves() == game.moves()


def test_opponent_protocol():
    assert isinstance(fc.RandomOpponent(), fc.Opponent)
    assert fc.as_opponent(fc.RandomOpponent()).__class__ is fc.RandomOpponent


needs_gym = pytest.mark.skipif(not fenv.HAS_GYMNASIUM, reason="gymnasium not installed")


@needs_gym
def test_gym_env_checker_and_episodes():
    from gymnasium.utils.env_checker import check_env

    # The checker plays unmasked random actions, so illegal actions must not raise.
    import gymnasium as gym

    env = gym.make(
        "fogchess/FogChess-v0", agent_color=None, max_plies=120, illegal_action="lose", render_mode="ansi"
    ).unwrapped
    assert isinstance(env, fenv.SingleAgentGymEnv)
    check_env(env, skip_render_check=False)
    assert env.action_space.n == fc.NUM_ACTIONS
    rng = np.random.default_rng(0)
    for episode in range(10):
        obs, info = env.reset(seed=episode)
        done = False
        while not done:
            assert env.observation_space.contains(obs)
            assert type(info["observation"]) is fc.Observation
            np.testing.assert_array_equal(obs["planes"], info["observation"].planes())
            np.testing.assert_array_equal(obs["action_mask"].astype(bool), env.action_masks())
            action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        assert reward == info["outcome"].reward_for(info["agent_color"])
        assert isinstance(env.render(), str)


@needs_gym
def test_gym_make():
    import gymnasium as gym

    env = gym.make("fogchess/FogChess-v0", max_plies=30)
    obs, info = env.reset(seed=1)
    assert obs["planes"].shape == (16, 8, 8)
    assert fc.SingleAgentGymEnv is fenv.SingleAgentGymEnv
    env.close()


def test_gymnasium_is_optional():
    import subprocess
    import sys

    code = """
import sys
sys.modules["gymnasium"] = None  # make `import gymnasium` fail
import fogchess as fc
assert not fc.HAS_GYMNASIUM
env = fc.SingleAgentEnv(max_plies=20)
obs, info = env.reset(seed=0)
assert type(obs) is fc.Observation
try:
    fc.SingleAgentGymEnv
except ImportError as e:
    assert "pip install gymnasium" in str(e)
else:
    raise AssertionError("expected ImportError")
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
