"""fogchess.Engine: the Rust engines behind the Opponent protocol."""

from __future__ import annotations

import numpy as np
import pytest

import fogchess as fc
from conftest import equivalent_pairs


def test_construction_and_names():
    names = fc.engine_names()
    assert {"random", "greedy", "scout", "guardian"} <= set(names)
    assert "guardian" in fc.engine_help()
    e = fc.Engine("greedy:temp=0.5", seed=3)
    assert e.spec == "greedy:temp=0.5"
    assert e.name.startswith("greedy(temp=0.5")
    assert e.seed == 3 and e.color is None
    assert isinstance(e, fc.Opponent)
    # The full name is accepted back as a spec.
    assert fc.Engine(e.name).name == e.name
    with pytest.raises(ValueError):
        fc.Engine("nosuch")
    with pytest.raises(ValueError):
        fc.Engine("greedy:bogus=1")
    with pytest.raises(ValueError):
        fc.Engine("oracle-greedy")  # cheating oracles are not agents


@pytest.mark.parametrize("spec", ["random", "greedy", "scout", "guardian"])
def test_plays_legal_games(spec):
    for seed in range(3):
        g = fc.play_game(fc.Engine(spec), fc.RandomOpponent(seed), max_plies=150, seed=seed)
        assert g.is_over()
        g = fc.play_game(fc.RandomOpponent(seed), fc.Engine(spec), max_plies=150, seed=seed)
        assert g.is_over()


def test_deterministic_given_seeds():
    def moves(seed):
        return fc.play_game(fc.Engine("guardian"), fc.Engine("greedy:temp=1"), max_plies=200, seed=seed).moves()

    assert moves(5) == moves(5)
    assert any(moves(5) != moves(s) for s in (6, 7, 8))


def test_policy_act_and_info():
    g = fc.Game()
    e = fc.Engine("guardian", seed=1)
    e.reset(fc.WHITE, 2)
    o = g.observation(fc.WHITE)
    e.observe(o)
    p = e.policy(o)
    assert p.shape == (fc.NUM_ACTIONS,) and p.dtype == np.float32
    assert p.sum() == pytest.approx(1.0, abs=1e-5)
    legal = np.zeros(fc.NUM_ACTIONS, bool)
    legal[o.legal_actions()] = True
    assert not p[~legal].any()
    pm = dict(e.policy_moves(o))
    assert set(pm) == set(o.legal_moves())
    for uci, prob in pm.items():
        assert p[o.move_to_action(uci)] == pytest.approx(prob)
    a = e.act(o)
    assert a in o.legal_actions()
    info = e.last_info()
    assert set(info) == {"value", "belief_size", "notes"}
    # policy() is pure: calling it again gives the same array.
    assert e.policy(o).tobytes() == p.tobytes()
    # Not our turn / wrong colour / game over.
    g.push_action(a)
    ob = g.observation(fc.WHITE)
    with pytest.raises(ValueError):
        e.act(ob)
    with pytest.raises(ValueError):
        e.observe(g.observation(fc.BLACK))


def test_implicit_start_and_act_feeds_new_observations():
    # Without reset/observe, act() starts a game and feeds the observation.
    g = fc.Game()
    e = fc.Engine("greedy", seed=4)
    a = e.act(g.observation(fc.WHITE))
    assert e.color == fc.WHITE and a in g.legal_actions()
    # Same result as the explicit protocol.
    e2 = fc.Engine("greedy", seed=4)
    e2.reset(fc.WHITE)
    e2.observe(g.observation(fc.WHITE))
    assert e2.act(g.observation(fc.WHITE)) == a


def test_never_receives_a_game():
    g = fc.Game()
    e = fc.Engine("guardian")
    for method in (e.observe, e.act, e.policy, e.policy_moves):
        with pytest.raises(TypeError, match="Observation"):
            method(g)
        with pytest.raises(TypeError):
            method(g.observation(0).planes())


class Spy:
    """Wraps an Opponent and records the type of every argument it gets."""

    def __init__(self, inner):
        self.inner = inner
        self.color = None
        self.seen = []

    def reset(self, color, seed=None):
        self.color = color
        self.inner.reset(color, seed)

    def observe(self, obs):
        self.seen.append(obs)
        self.inner.observe(obs)

    def act(self, obs):
        self.seen.append(obs)
        return self.inner.act(obs)


def test_environments_only_hand_out_own_observations():
    for seed in range(3):
        w, b = Spy(fc.Engine("guardian")), Spy(fc.Engine("scout"))
        fc.play_game(w, b, max_plies=120, seed=seed)
        for s in (w, b):
            assert s.seen and all(type(x) is fc.Observation for x in s.seen)
            assert all(x.observer == s.color for x in s.seen)
        opp = Spy(fc.Engine("greedy"))
        env = fc.SingleAgentEnv(opp, agent_color=None, max_plies=80)
        obs, info = env.reset(seed=seed)
        while not env.is_over():
            obs, *_ = env.step(obs.legal_actions()[0])
        assert all(type(x) is fc.Observation and x.observer == opp.color for x in opp.seen)


@pytest.mark.parametrize("spec", ["greedy:temp=1", "guardian", "scout"])
def test_policy_depends_only_on_the_observation_stream(spec):
    """Anti-cheat: identical observation streams from different hidden
    states give bit-identical policies."""
    compared = 0
    for tested in (fc.WHITE, fc.BLACK):
        for sa, sb, diff in equivalent_pairs(15, seed=20 + tested, tested=tested):
            ea, eb = fc.Engine(spec, seed=9), fc.Engine(spec, seed=9)
            ea.reset(tested)
            eb.reset(tested)
            for oa, ob, d in zip(sa, sb, diff):
                ea.observe(oa)
                eb.observe(ob)
                if oa.is_my_turn and not oa.is_terminal:
                    assert ea.policy(oa).tobytes() == eb.policy(ob).tobytes()
                    compared += d
    assert compared >= 10
