"""fogchess.FeatureEncoder (v1 and v2): layout, determinism and information
isolation."""

from __future__ import annotations

import pickle
import random

import numpy as np
import pytest

import fogchess as fc
from conftest import equivalent_pairs, oriented

C = fc.NUM_FEATURE_PLANES
C1 = fc.num_feature_planes(1)
#: Small feature-belief cap for test speed (the planes are a pure function of
#: the stream for any cap; small caps also exercise resampling).
BS = 2000
VERSIONS = [1, 2]


def make_encoder(color=None, version=2):
    return fc.FeatureEncoder(color, version=version, belief_states=BS if version >= 2 else None)


def encode_stream(stream, color=None, version=2):
    """Planes (float, u8) after every observation of a stream."""
    enc = make_encoder(color, version)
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
    assert C == 41 == len(fc.FEATURE_PLANE_NAMES) and C1 == 32
    assert fc.FEATURES_VERSION == 2 and list(fc.FEATURE_VERSIONS) == [1, 2]
    assert fc.feature_plane_names(1) == fc.FEATURE_PLANE_NAMES[:32] == fc.feature_plane_names(2)[:32]
    assert fc.FEATURE_PLANE_NAMES[32:39] == [f"belief_{k}" for k in
                                             ("pawn", "knight", "bishop", "rook", "queen", "king", "empty")]
    assert fc.num_feature_planes() == C and fc.num_feature_planes(2) == C
    with pytest.raises(ValueError):
        fc.num_feature_planes(3)
    enc = fc.FeatureEncoder()
    assert enc.num_planes == C and enc.version == 2 and enc.version_id == "v2"
    assert enc.belief_states == fc.DEFAULT_BELIEF_STATES and enc.plane_names == fc.FEATURE_PLANE_NAMES
    assert enc.config() == {"version": 2, "num_planes": C, "belief_states": fc.DEFAULT_BELIEF_STATES}
    assert enc.color is None and enc.ply is None
    assert enc.planes().shape == (C, 8, 8) and enc.planes().dtype == np.float32
    assert not enc.planes().any()
    v1 = fc.FeatureEncoder(version=1)
    assert (v1.num_planes, v1.version, v1.version_id, v1.belief_states) == (C1, 1, "v1", None)
    assert v1.belief_info() is None and v1.config()["belief_states"] is None
    with pytest.raises(ValueError):
        fc.FeatureEncoder(version=3)
    with pytest.raises(ValueError):
        fc.FeatureEncoder(belief_states=1)


@pytest.mark.parametrize("version", VERSIONS)
def test_layout_and_quantisation(version):
    nplanes = fc.num_feature_planes(version)
    for streams in random_streams(6, seed=1):
        for c in (0, 1):
            v1 = encode_stream(streams[c], version=1) if version >= 2 else None
            for j, (o, (p, q)) in enumerate(zip(streams[c], encode_stream(streams[c], version=version))):
                assert p.shape == (nplanes, 8, 8) and q.dtype == np.uint8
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
                if version >= 2 and not o.is_terminal:
                    # v2 = v1 + belief planes.
                    assert p[:32].tobytes() == v1[j][0].tobytes()
                    check_belief_planes(p, o)


def check_belief_planes(p, o):
    """Belief marginals (planes 32-38) are a distribution over (enemy P..K,
    empty) on every square without an own piece, exact on visible squares;
    39 (log-size) and 40 (status) are constant."""
    b = p[32:39]
    own = p[0:6].sum(0) > 0
    total = b.sum(0)
    np.testing.assert_allclose(total[~own], 1.0, atol=1e-4)
    assert np.abs(total[own]).max() < 1e-6
    vis = o.visible & ~own
    np.testing.assert_allclose(b[0:6][:, vis], p[6:12][:, vis], atol=1e-5)
    np.testing.assert_allclose(b[6][vis], (p[6:12].sum(0) == 0)[vis].astype(np.float32), atol=1e-5)
    for k in (39, 40):
        assert (p[k] == p[k, 0, 0]).all()
    assert p[40, 0, 0] in (0.0, 0.5, 1.0)
    assert 0.0 <= p[39, 0, 0] <= 1.0


def test_v2_belief_planes_track_the_opening():
    # 1.e4 h6: White cannot see Black's reply; the belief is exact, certain
    # about the visible squares, and the black king stayed on e8.
    g = fc.Game.from_moves(["e2e4", "h7h6"])
    replay = fc.Game()
    enc = fc.FeatureEncoder(fc.WHITE)
    enc.observe(replay.observation(fc.WHITE))
    for m in g.moves():
        replay.push(m)
        enc.observe(replay.observation(fc.WHITE))
    p = enc.planes()
    info = enc.belief_info()
    assert info["status"] == "exact" and 1 < info["len"] <= 20 and info["entropy"] > 0
    assert p[40, 0, 0] == 1.0 and p[39, 0, 0] == pytest.approx(np.log(info["len"]) / np.log(1e6), abs=1e-6)
    assert p[32 + 5][oriented("e8", fc.WHITE)] == pytest.approx(1.0)
    assert p[32].sum() == pytest.approx(8.0, abs=1e-4)  # no black pawn can be missing
    check_belief_planes(p, replay.observation(fc.WHITE))
    # fogchess.Belief (another opponent prior) agrees on the squares both are certain about.
    b = fc.Belief(fc.WHITE, max_states=fc.DEFAULT_BELIEF_STATES)
    replay = fc.Game()
    b.update(replay.observation(fc.WHITE))
    for m in g.moves():
        replay.push(m)
        b.update(replay.observation(fc.WHITE))
    m = b.marginals()
    sure = (m.max(0) > 0.999) & (p[32:39].max(0) > 0.999)
    np.testing.assert_allclose(p[32:39][:, sure], m[:, sure], atol=1e-5)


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


@pytest.mark.parametrize("version", VERSIONS)
def test_refeeding_recorded_observations_is_deterministic(version):
    for streams in random_streams(4, seed=2):
        for c in (0, 1):
            first = encode_stream(streams[c], version=version)
            # Same stream again (also after a pickle / bytes round trip, i.e.
            # in another process): bit-identical planes.
            copied = [pickle.loads(pickle.dumps(o)) for o in streams[c]]
            again = encode_stream(copied, c, version=version)
            for (p1, q1), (p2, q2) in zip(first, again):
                assert p1.tobytes() == p2.tobytes() and q1.tobytes() == q2.tobytes()
            # An encoder that is reset and reused gives the same result.
            enc = make_encoder(c, version)
            for o in streams[c][:5]:
                enc.observe(o)
            enc.reset(c)
            for o, (p1, _) in zip(streams[c], first):
                enc.observe(o)
                assert enc.planes().tobytes() == p1.tobytes()


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("tested", [fc.WHITE, fc.BLACK])
def test_planes_depend_only_on_the_observation_stream(tested, version):
    """Anti-cheat: games with different hidden states but identical
    observation streams for the tested player give identical features —
    v2 included (its belief planes track the stream, never the referee)."""
    diverged = 0
    for sa, sb, diff in equivalent_pairs(40, seed=10 + tested, tested=tested):
        assert sa == sb
        ea, eb = make_encoder(tested, version), make_encoder(tested, version)
        for oa, ob, d in zip(sa, sb, diff):
            ea.observe(oa)
            eb.observe(ob)
            assert ea.planes_u8().tobytes() == eb.planes_u8().tobytes()
            assert ea.planes().tobytes() == eb.planes().tobytes()
            diverged += d
    assert diverged >= 30, "the test had no power (hidden states never differed)"


@pytest.mark.parametrize("version", VERSIONS)
def test_explicit_hidden_difference(version):
    # 1.a3 h6 vs 1.a3 h5: White cannot see either Black move.
    ga = fc.Game.from_moves(["a2a3", "h7h6"])
    gb = fc.Game.from_moves(["a2a3", "h7h5"])
    assert ga.fen() != gb.fen()
    feats = []
    for g in (ga, gb):
        replay = fc.Game()
        enc = make_encoder(fc.WHITE, version)
        enc.observe(replay.observation(fc.WHITE))
        for m in g.moves():
            replay.push(m)
            enc.observe(replay.observation(fc.WHITE))
        feats.append(enc.planes())
    assert ga.observation(fc.WHITE) == gb.observation(fc.WHITE)
    assert feats[0].tobytes() == feats[1].tobytes()
