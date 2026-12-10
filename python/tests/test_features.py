"""fogchess.FeatureEncoder: layout, determinism and information isolation."""

from __future__ import annotations

import pickle
import random

import numpy as np
import pytest

import fogchess as fc
from conftest import equivalent_pairs, oriented

C = fc.NUM_FEATURE_PLANES


def encode_stream(stream, color=None):
    """Planes (float, u8) after every observation of a stream."""
    enc = fc.FeatureEncoder(color)
    out = []
    for o in stream:
        enc.observe(o)
        out.append((enc.planes(), enc.planes_u8()))
    return out


def random_streams(n_games, seed, max_plies=120):
    """Both players' observation streams of random games."""
    rng = random.Random(seed)
    for _ in range(n_games):
        g = fc.Game(max_plies=max_plies)
        streams = ([g.observation(0)], [g.observation(1)])
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
            for c in (0, 1):
                streams[c].append(g.observation(c))
        yield streams


def test_constants():
    assert C == 32 == len(fc.FEATURE_PLANE_NAMES)
    assert fc.FEATURES_VERSION == 1
    enc = fc.FeatureEncoder()
    assert enc.num_planes == C and enc.version == 1 and enc.version_id == "v1"
    assert enc.color is None and enc.ply is None
    assert enc.planes().shape == (C, 8, 8) and enc.planes().dtype == np.float32
    assert not enc.planes().any()


def test_layout_and_quantisation():
    for streams in random_streams(6, seed=1):
        for c in (0, 1):
            for o, (p, q) in zip(streams[c], encode_stream(streams[c])):
                assert p.shape == (C, 8, 8) and q.dtype == np.uint8
                # Planes 0-15 are exactly the observation planes.
                np.testing.assert_array_equal(p[:16], o.planes())
                assert ((p >= 0) & (p <= 1)).all()
                # round half away from zero (Rust f32::round), not numpy's half-to-even
                np.testing.assert_array_equal(q, np.floor(p * 255 + 0.5).astype(np.uint8))
                vis = o.visible
                # Memory and staleness live on fogged squares only.
                assert not p[16:22][:, vis].any()
                assert not p[31][vis].any()
                # Constant planes.
                for k in list(range(24, 31)):
                    assert (p[k] == p[k, 0, 0]).all()
                assert p[29, 0, 0] == pytest.approx(min(o.ply / 300, 1.0))


def test_start_position_memory_orientation():
    g = fc.Game()
    for c in (fc.WHITE, fc.BLACK):
        enc = fc.FeatureEncoder(c)
        enc.observe(g.observation(c))
        p = enc.planes()
        # The enemy king is remembered on its home square (rules knowledge),
        # on the far rank from the observer's side, file e.
        ek = "e8" if c == fc.WHITE else "e1"
        assert oriented(ek, c) == (7, 4)
        assert p[16 + 5][7, 4] == 1.0
        assert p[16:22].sum() == 16
        assert p[24:29].min() == 1.0


def test_loss_and_post_move_planes():
    # 1.e4 d5 2.exd5 Qxd5: White lost its pawn on d5 on the last opponent ply.
    g = fc.Game.from_moves(["e2e4", "d7d5", "e4d5", "d8d5"])
    replay = fc.Game()
    enc = fc.FeatureEncoder(fc.WHITE)
    enc.observe(replay.observation(fc.WHITE))
    after_own = None
    for m in g.moves():
        replay.push(m)
        o = replay.observation(fc.WHITE)
        enc.observe(o)
        if o.last_own_move is not None:
            after_own = o.visible
    p = enc.planes()
    r, f = oriented("d5", fc.WHITE)
    assert p[23][r, f] == 1.0 and p[23].sum() == 1.0
    np.testing.assert_array_equal(p[22].astype(bool), after_own)
    assert p[24, 0, 0] == pytest.approx(7 / 8)  # one enemy pawn captured


def test_rejects_games_and_foreign_observations():
    g = fc.Game()
    enc = fc.FeatureEncoder(fc.WHITE)
    with pytest.raises(TypeError):
        enc.observe(g)
    with pytest.raises(TypeError):
        enc.observe(g.observation(0).planes())
    with pytest.raises(ValueError):
        enc.observe(g.observation(fc.BLACK))
    with pytest.raises(ValueError):
        fc.FeatureEncoder(2)
    # Without a colour, the first observation sets it.
    e2 = fc.FeatureEncoder()
    e2.observe(g.observation(fc.BLACK))
    assert e2.color == fc.BLACK


def test_refeeding_recorded_observations_is_deterministic():
    for streams in random_streams(4, seed=2):
        for c in (0, 1):
            first = encode_stream(streams[c])
            # Same stream again (also after a pickle / bytes round trip, i.e.
            # in another process): bit-identical planes.
            copied = [pickle.loads(pickle.dumps(o)) for o in streams[c]]
            again = encode_stream(copied, c)
            for (p1, q1), (p2, q2) in zip(first, again):
                assert p1.tobytes() == p2.tobytes() and q1.tobytes() == q2.tobytes()
            # An encoder that is reset and reused gives the same result.
            enc = fc.FeatureEncoder(c)
            for o in streams[c][:5]:
                enc.observe(o)
            enc.reset(c)
            for o, (p1, _) in zip(streams[c], first):
                enc.observe(o)
                assert enc.planes().tobytes() == p1.tobytes()


@pytest.mark.parametrize("tested", [fc.WHITE, fc.BLACK])
def test_planes_depend_only_on_the_observation_stream(tested):
    """Anti-cheat: games with different hidden states but identical
    observation streams for the tested player give identical features."""
    diverged = 0
    for sa, sb, diff in equivalent_pairs(40, seed=10 + tested, tested=tested):
        assert sa == sb
        ea, eb = fc.FeatureEncoder(tested), fc.FeatureEncoder(tested)
        for oa, ob, d in zip(sa, sb, diff):
            ea.observe(oa)
            eb.observe(ob)
            assert ea.planes_u8().tobytes() == eb.planes_u8().tobytes()
            assert ea.planes().tobytes() == eb.planes().tobytes()
            diverged += d
    assert diverged >= 30, "the test had no power (hidden states never differed)"


def test_explicit_hidden_difference():
    # 1.a3 h6 vs 1.a3 h5: White cannot see either Black move.
    ga = fc.Game.from_moves(["a2a3", "h7h6"])
    gb = fc.Game.from_moves(["a2a3", "h7h5"])
    assert ga.fen() != gb.fen()
    feats = []
    for g in (ga, gb):
        replay = fc.Game()
        enc = fc.FeatureEncoder(fc.WHITE)
        enc.observe(replay.observation(fc.WHITE))
        for m in g.moves():
            replay.push(m)
            enc.observe(replay.observation(fc.WHITE))
        feats.append(enc.planes())
    assert ga.observation(fc.WHITE) == gb.observation(fc.WHITE)
    assert feats[0].tobytes() == feats[1].tobytes()
