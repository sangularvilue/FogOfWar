"""Throughput of the Python API (prints a small report; always passes if it runs)."""

from __future__ import annotations

import random
import time

import numpy as np

import fogchess as fc

BUDGET = 1.0  # seconds per measurement


def _timed(fn):
    """Runs fn() (returning a work count) repeatedly for ~BUDGET seconds."""
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < BUDGET:
        n += fn()
    return n / (time.perf_counter() - t0)


def test_throughput(capsys):
    rng = random.Random(0)

    def game_only():
        g = fc.Game()
        n = 0
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
            n += 1
        return n

    def two_player_env():
        env = fc.FogChessEnv()
        obs, info = env.reset()
        n, done = 0, False
        while not done:
            a = rng.choice(np.flatnonzero(info["legal_action_mask"]).tolist())
            obs, r, term, trunc, info = env.step(a)
            n += 1
            done = term or trunc
        return n

    def two_player_env_planes():
        # What a self-play data generator does: both players' planes + mover's mask per ply.
        env = fc.FogChessEnv()
        obs, info = env.reset()
        n, done = 0, False
        while not done:
            planes = fc.stack_planes(info["observations"])
            assert planes.shape == (2, 16, 8, 8)
            a = rng.choice(obs.legal_actions())
            obs, r, term, trunc, info = env.step(a)
            n += 1
            done = term or trunc
        return n

    def single_agent_env():
        env = fc.SingleAgentEnv(fc.RandomOpponent(seed=1), agent_color=None)
        obs, info = env.reset(seed=rng.getrandbits(32))
        n0, done = 0, False
        while not done:
            obs, r, term, trunc, info = env.step(rng.choice(obs.legal_actions()))
            done = term or trunc
        return env.referee.ply - n0

    # A pool of observations from random positions for the encoders.
    pool = []
    g = fc.Game()
    while len(pool) < 512:
        if g.is_over():
            g = fc.Game()
        pool.extend(g.observations())
        if not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))

    def encode_single():
        for o in pool:
            o.planes()
            o.legal_action_mask()
        return len(pool)

    def encode_batch():
        p, m = fc.encode_batch(pool)
        return len(pool)

    planes_buf = np.zeros((len(pool), 16, 8, 8), np.float32)
    masks_buf = np.zeros((len(pool), fc.NUM_ACTIONS), bool)

    def encode_batch_reuse():
        fc.encode_batch(pool, planes_out=planes_buf, masks_out=masks_buf)
        return len(pool)

    def observation_only():
        g = fc.Game()
        for _ in range(100):
            g.observation(0)
            g.observation(1)
        return 200

    def pickling():
        data = [o.to_bytes() for o in pool]
        [fc.Observation.from_bytes(d) for d in data]
        return len(pool)

    results = [
        ("random games, Game only (legal_actions + push_action)", "plies/s", _timed(game_only)),
        ("random games, FogChessEnv (both obs + mask per ply)", "plies/s", _timed(two_player_env)),
        ("random games, FogChessEnv + stack_planes(both obs)", "plies/s", _timed(two_player_env_planes)),
        ("random games, SingleAgentEnv vs RandomOpponent", "plies/s", _timed(single_agent_env)),
        ("Game.observation()", "obs/s", _timed(observation_only)),
        ("obs.planes() + obs.legal_action_mask()", "obs/s", _timed(encode_single)),
        ("encode_batch(512 obs) (planes + masks)", "obs/s", _timed(encode_batch)),
        ("encode_batch(512 obs) into reused out= buffers", "obs/s", _timed(encode_batch_reuse)),
        ("to_bytes + from_bytes", "obs/s", _timed(pickling)),
    ]
    with capsys.disabled():
        print("\n\nfogchess Python throughput (single thread):")
        for name, unit, rate in results:
            print(f"  {name:<58} {rate:>12,.0f} {unit}")
    assert all(rate > 0 for _, _, rate in results)
