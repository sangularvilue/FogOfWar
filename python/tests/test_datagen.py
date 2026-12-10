"""fogchess.generate_games: format, determinism and no train/serve skew."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import fogchess as fc

C = fc.NUM_FEATURE_PLANES
#: v2 features with a small belief cap (test speed).
BS = 2000
KW = dict(max_plies=120, opening_random_plies=6, opening_random_prob=0.5, belief_states=BS)
TEACHERS = (["guardian", "greedy"], ["greedy", "random"])

DTYPES = {
    "planes": np.uint8,
    "action": np.int16,
    "legal_offsets": np.int64,
    "legal_actions": np.int16,
    "legal_probs": np.float32,
    "outcome": np.int8,
    "hidden_label": np.uint8,
    "hidden_mask": np.uint64,
    "ply": np.uint16,
    "game": np.int64,
    "color": np.uint8,
    "teacher": np.uint8,
    "value": np.float32,
    "random_move": np.uint8,
    "game_index": np.int64,
    "game_white": np.uint8,
    "game_black": np.uint8,
    "game_result": np.int8,
    "game_reason": np.uint8,
    "game_plies": np.uint16,
}


@pytest.fixture(scope="module")
def data():
    return fc.generate_games(*TEACHERS, 16, seed=7, threads=2, **KW)


def test_shapes_and_dtypes(data):
    n = data["action"].shape[0]
    g = data["game_index"].shape[0]
    assert g == 16 and n == int(data["game_plies"].sum()) > 0
    for k, dt in DTYPES.items():
        assert data[k].dtype == dt, k
    assert data["planes"].shape == (n, C, 8, 8)
    assert data["hidden_label"].shape == (n, 8, 8)
    assert data["legal_offsets"].shape == (n + 1,)
    assert data["legal_offsets"][0] == 0 and data["legal_offsets"][-1] == data["legal_actions"].size
    assert data["specs"] == ["guardian", "greedy", "random"]
    assert data["agent_names"][0].startswith("guardian(")
    assert data["features_version"] == fc.FEATURES_VERSION == 2 and data["num_planes"] == C
    assert data["belief_states"] == BS and data["feature_id"] == f"v2:belief_states={BS}"
    # Heuristic engines report a value only when they capture the king (1.0).
    v = data["value"]
    assert (np.isnan(v) | (v == 1.0)).all() and np.isnan(v).any()
    assert (data["outcome"][v == 1.0] == 1).all()
    assert set(np.unique(data["outcome"])) <= {-1, 0, 1}
    assert data["random_move"][data["ply"] >= 6].sum() == 0
    assert 0 < data["random_move"].sum()


def test_csr(data):
    off = data["legal_offsets"]
    for i in range(data["action"].size):
        acts = data["legal_actions"][off[i] : off[i + 1]]
        probs = data["legal_probs"][off[i] : off[i + 1]]
        assert acts.size > 0 and (np.diff(acts) > 0).all()
        assert data["action"][i] in acts
        assert probs.sum() == pytest.approx(1.0, abs=1e-4)
        assert (probs >= 0).all()


def test_thread_independent_and_shardable(data):
    one = fc.generate_games(*TEACHERS, 16, seed=7, threads=1, **KW)
    for k in DTYPES:
        np.testing.assert_array_equal(one[k], data[k], err_msg=k)
    head = fc.generate_games(*TEACHERS, 10, seed=7, threads=3, **KW)
    tail = fc.generate_games(*TEACHERS, 6, seed=7, threads=4, game_offset=10, **KW)
    n_head = head["action"].size
    np.testing.assert_array_equal(np.concatenate([head["planes"], tail["planes"]]), data["planes"])
    np.testing.assert_array_equal(np.concatenate([head["game"], tail["game"]]), data["game"])
    np.testing.assert_array_equal(
        np.concatenate([head["legal_offsets"], tail["legal_offsets"][1:] + head["legal_offsets"][-1]]),
        data["legal_offsets"],
    )
    assert n_head < data["action"].size
    other = fc.generate_games(*TEACHERS, 16, seed=8, threads=2, **KW)
    assert other["action"].size != data["action"].size or (other["action"] != data["action"]).any()


def test_replay_matches_records_no_skew(data):
    """Replaying every game from its records: the stored inputs equal what a
    fresh FeatureEncoder computes from the player's own observations (what
    NNAgent does at play time); legal sets, labels and outcomes match the
    referee."""
    off = data["legal_offsets"]
    i = 0
    for gi, game_id in enumerate(data["game_index"]):
        g = fc.Game(max_plies=120)
        enc = [fc.FeatureEncoder(0, belief_states=BS), fc.FeatureEncoder(1, belief_states=BS)]
        for c in (0, 1):
            enc[c].observe(g.observation(c))
        while not g.is_over():
            c = g.turn
            assert data["game"][i] == game_id and data["color"][i] == c and data["ply"][i] == g.ply
            o = g.observation(c)
            assert list(data["legal_actions"][off[i] : off[i + 1]]) == o.legal_actions()
            assert enc[c].planes_u8().tobytes() == data["planes"][i].tobytes()
            # Label: the true enemy pieces (observer orientation); mask: fog.
            truth = g.true_board_planes(c)[6:12]
            label = np.zeros((8, 8), np.uint8)
            for k in range(6):
                label[truth[k] == 1] = k + 1
            np.testing.assert_array_equal(data["hidden_label"][i], label)
            bits = np.unpackbits(
                np.array([data["hidden_mask"][i]], "<u8").view(np.uint8), bitorder="little"
            ).reshape(8, 8)
            np.testing.assert_array_equal(bits.astype(bool), ~o.visible)
            g.push_action(int(data["action"][i]))
            for c2 in (0, 1):
                enc[c2].observe(g.observation(c2))
            i += 1
        o = g.outcome
        assert data["game_result"][gi] == (0 if o.winner is None else (1 if o.winner == 0 else -1))
        assert data["game_plies"][gi] == g.ply
        recs = data["game"] == game_id
        np.testing.assert_array_equal(
            data["outcome"][recs], [int(o.reward_for(int(c))) for c in data["color"][recs]]
        )
    assert i == data["action"].size


def test_v1_data_is_a_prefix_of_v2(data):
    """features_version=1 records the same games (features never influence
    the teachers) with exactly the first 32 v2 planes."""
    v1 = fc.generate_games(*TEACHERS, 16, seed=7, threads=2, features_version=1,
                           **{k: v for k, v in KW.items() if k != "belief_states"})
    assert v1["features_version"] == 1 and v1["num_planes"] == 32 and v1["belief_states"] is None
    assert v1["planes"].shape[1:] == (32, 8, 8)
    np.testing.assert_array_equal(v1["planes"], data["planes"][:, :32])
    np.testing.assert_array_equal(v1["action"], data["action"])
    # The belief planes: distributions over (P..K, empty) on squares without own pieces.
    b = data["planes"][:, 32:39].astype(np.int64).sum(1)
    own = data["planes"][:, 0:6].sum(1) > 0
    assert np.abs(b[~own] - 255).max() <= 4 and (b[own] == 0).all()
    with pytest.raises(ValueError):
        fc.generate_games(["greedy"], ["greedy"], 1, features_version=3)


def test_strong_teachers_record_their_value():
    d = fc.generate_games(["search:worlds=4,depth=1,kcworlds=16,states=2000"], ["bayes:worlds=16,states=2000"], 2,
                          seed=5, max_plies=60, belief_states=BS)
    v = d["value"]
    assert np.isfinite(v).mean() > 0.9 and ((v[np.isfinite(v)] >= 0) & (v[np.isfinite(v)] <= 1)).all()
    assert d["agent_names"][0].startswith("search(") and d["agent_names"][1].startswith("bayes(")


def test_argmax_temperature():
    d = fc.generate_games(["guardian"], ["greedy"], 3, seed=1, temperature=0.0, max_plies=100, belief_states=BS)
    off = d["legal_offsets"]
    for i in range(d["action"].size):
        probs = d["legal_probs"][off[i] : off[i + 1]]
        acts = d["legal_actions"][off[i] : off[i + 1]]
        assert probs[list(acts).index(d["action"][i])] == probs.max()


def test_errors():
    with pytest.raises(ValueError):
        fc.generate_games(["nosuch"], ["greedy"], 1)
    with pytest.raises(ValueError):
        fc.generate_games([], ["greedy"], 1)
    with pytest.raises(ValueError):
        fc.generate_games(["greedy"], ["greedy"], 1, opening_random_prob=2.0)
    with pytest.raises(TypeError):
        fc.generate_games("greedy", ["greedy"], 1)


def test_releases_the_gil():
    done = threading.Event()
    result = {}

    def work():
        result["d"] = fc.generate_games(["guardian"], ["guardian"], 400, seed=3, threads=1, features_version=1)
        done.set()

    t = threading.Thread(target=work)
    t0 = time.time()
    t.start()
    ticks = 0
    while not done.is_set():
        ticks += 1
        time.sleep(0.001)
    t.join()
    if time.time() - t0 > 0.05:  # only meaningful if generation took a while
        assert ticks > 10
    assert result["d"]["game_index"].size == 400
