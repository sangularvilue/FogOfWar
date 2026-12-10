"""fogchess.nn: model shapes, action layout, data round trip, training,
NNAgent and evaluation (skipped without torch)."""

from __future__ import annotations

import json
import random
import sys
import subprocess
import time

import numpy as np
import pytest

import fogchess as fc
from conftest import FENS, random_games

torch = pytest.importorskip("torch")

from fogchess.nn import data as fdata  # noqa: E402
from fogchess.nn import evaluate as feval  # noqa: E402
from fogchess.nn import gen_data, train  # noqa: E402
from fogchess.nn.agent import NNAgent, load_checkpoint  # noqa: E402
from fogchess.nn.model import FogNet, ModelConfig, count_parameters, policy_logits_from_map  # noqa: E402

C = fc.NUM_FEATURE_PLANES
#: Feature-belief cap of the test shards (small for speed).
BS = 2000

# ---------------------------------------------------------------------------
# Independent AlphaZero action encoding (DESIGN.md §4), from UCI strings.
# ---------------------------------------------------------------------------
QUEEN_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def az_encode(uci: str, color: int):
    """(action, (rank', file), plane) of a move from the mover's view."""
    ff, fr = "abcdefgh".index(uci[0]), int(uci[1]) - 1
    tf, tr = "abcdefgh".index(uci[2]), int(uci[3]) - 1
    if color == fc.BLACK:
        fr, tr = 7 - fr, 7 - tr
    df, dr = tf - ff, tr - fr
    promo = uci[4] if len(uci) == 5 else None
    if promo in ("n", "b", "r"):
        plane = 64 + 3 * "nbr".index(promo) + (df + 1)
    elif (df, dr) in KNIGHT:
        plane = 56 + KNIGHT.index((df, dr))
    else:
        dist = max(abs(df), abs(dr))
        plane = QUEEN_DIRS.index((int(np.sign(df)), int(np.sign(dr)))) * 7 + dist - 1
    return (fr * 8 + ff) * 73 + plane, (fr, ff), plane


def test_model_shapes_and_size():
    m = FogNet()
    n = count_parameters(m)
    assert 1.5e6 < n < 2.5e6, n  # default 8 blocks x 96 channels ~ 2M
    small = FogNet(ModelConfig(blocks=1, channels=16))
    x = torch.randint(0, 256, (3, C, 8, 8), dtype=torch.uint8)
    out = small(x)
    assert out["policy"].shape == (3, fc.NUM_ACTIONS)
    assert out["value"].shape == (3, 3)
    assert out["belief"].shape == (3, 7, 8, 8)
    # uint8 input is exactly x / 255.
    small.eval()
    a = small(x)["policy"]
    b = small(x.float() / 255.0)["policy"]
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        small(torch.zeros(1, C + 1, 8, 8))


def test_policy_flatten_layout():
    """logits[(rank*8+file)*73 + plane] == map[plane, rank, file]."""
    m = torch.randn(2, 73, 8, 8)
    flat = policy_logits_from_map(m)
    for a in range(fc.NUM_ACTIONS):
        sq, plane = divmod(a, 73)
        assert flat[1, a] == m[1, plane, sq // 8, sq % 8]
    # The model uses exactly this flattening for its policy head.
    net = FogNet(ModelConfig(blocks=1, channels=16))

    class Fixed(torch.nn.Module):
        def forward(self, h):
            return m[:1].expand(h.shape[0], -1, -1, -1)

    net.policy_head = Fixed()
    assert torch.equal(net(torch.zeros(2, C, 8, 8))["policy"], policy_logits_from_map(m[:1].expand(2, -1, -1, -1)))


def test_action_layout_matches_legal_actions_and_features():
    """Independent check of the action encoding against
    Observation.legal_actions() / move_to_action(), the network's policy map
    layout, and the orientation of the feature planes (every legal action's
    origin square holds an own piece in planes 0-5)."""
    checked = 0
    for g in random_games(8, seed=4, max_plies=80, fens=FENS):
        if g.is_over():
            continue
        c = g.turn
        o = g.observation(c)
        enc = fc.FeatureEncoder(c, version=1)
        enc.observe(o)  # a fresh encoder; planes 0-15 do not need history
        feats = enc.planes()
        hot = torch.zeros(1, 73, 8, 8)
        for uci in o.legal_moves():
            a, (r, f), plane = az_encode(uci, c)
            assert a == o.move_to_action(uci), uci
            assert o.action_to_move(a) == uci
            assert feats[0:6, r, f].sum() == 1.0, (uci, c)
            hot[0, plane, r, f] = 1.0
            checked += 1
        flat = policy_logits_from_map(hot)[0]
        assert list(torch.nonzero(flat)[:, 0].numpy()) == o.legal_actions()
    assert checked > 1000


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("shards")
    argv = ["--out", str(d), "--games", "12", "--shard-games", "5", "--teachers", "guardian", "greedy",
            "--seed", "3", "--max-plies", "120", "--opening-random-plies", "6", "--opening-random-prob", "0.5",
            "--belief-states", str(BS), "--quiet"]
    gen_data.main(argv)
    return d


def test_shards_round_trip(shard_dir):
    meta = fdata.read_meta(shard_dir)
    assert len(meta["shards"]) == 3 and meta["num_planes"] == C
    assert meta["features_version"] == 2 and meta["belief_states"] == BS
    assert meta["plane_names"] == fc.FEATURE_PLANE_NAMES
    assert meta["summary"]["games"] == 12
    data = fdata.load_data(shard_dir)
    assert data.feature_config() == {"version": 2, "num_planes": C, "belief_states": BS}
    ref = fc.generate_games(["guardian", "greedy"], ["guardian", "greedy"], 12, seed=3, max_plies=120,
                            opening_random_plies=6, opening_random_prob=0.5, belief_states=BS)
    for k in fdata.RECORD_KEYS:
        np.testing.assert_array_equal(getattr(data, k), ref[k], err_msg=k)
    assert data.specs == ref["specs"] and data.num_games == 12
    assert data.bytes_per_record() > C * 64
    # Resuming with the same arguments is a no-op; different arguments fail.
    with pytest.raises(SystemExit):
        gen_data.main(["--out", str(shard_dir), "--games", "12", "--quiet"])
    gen_data.main(["--out", str(shard_dir), "--games", "12", "--shard-games", "5", "--teachers", "guardian",
                   "greedy", "--seed", "3", "--max-plies", "120", "--opening-random-plies", "6",
                   "--opening-random-prob", "0.5", "--belief-states", str(BS), "--quiet", "--resume"])
    with pytest.raises(SystemExit):
        gen_data.main(["--out", str(shard_dir), "--games", "13", "--quiet", "--resume"])
    # Subsets and multiple directories.
    part = fdata.load_data(shard_dir, max_games=7)
    assert part.num_games == 7
    np.testing.assert_array_equal(part.planes, data.planes[: len(part)])
    two = fdata.load_data([shard_dir, shard_dir])
    assert len(two) == 2 * len(data) and two.num_games == 24
    np.testing.assert_array_equal(two.legal_probs[two.legal_offsets[len(data)] :], data.legal_probs)
    tr, va = data.split_by_game(0.25, seed=1)
    assert set(np.unique(data.game[tr])).isdisjoint(np.unique(data.game[va]))
    assert tr.size + va.size == len(data)
    # v1 view of v2 data: the first 32 planes, everything else identical.
    v1 = fdata.load_data(shard_dir, features_version=1)
    assert v1.feature_config() == {"version": 1, "num_planes": 32, "belief_states": None}
    np.testing.assert_array_equal(v1.planes, data.planes[:, :32])
    np.testing.assert_array_equal(v1.legal_probs, data.legal_probs)
    assert v1.planes.flags.c_contiguous
    with pytest.raises(ValueError):
        fdata.load_data(shard_dir, features_version=3)


def test_collate(shard_dir):
    data = fdata.load_data(shard_dir)
    idx = np.array([0, 5, len(data) - 1, 17])
    b = fdata.collate(data, idx)
    assert b["planes"].shape == (4, C, 8, 8) and b["planes"].dtype == np.uint8
    for j, i in enumerate(idx):
        s, e = data.legal_offsets[i], data.legal_offsets[i + 1]
        acts = data.legal_actions[s:e]
        assert b["legal_mask"][j].sum() == e - s
        assert b["legal_mask"][j, acts].all()
        np.testing.assert_array_equal(b["policy_target"][j, acts], data.legal_probs[s:e])
        assert b["policy_target"][j].sum() == pytest.approx(1.0, abs=1e-4)
        assert b["legal_mask"][j, b["action"][j]]
        assert b["value_target"][j] == {1: 0, 0: 1, -1: 2}[int(data.outcome[i])]
        # Belief mask = squares not visible (input plane 12 is the visible mask).
        np.testing.assert_array_equal(b["belief_mask"][j], data.planes[i, 12] == 0)
        np.testing.assert_array_equal(b["belief_target"][j], data.hidden_label[i])
    # Value target blended with the teacher's estimate (here: only the king
    # captures of the heuristic teachers carry one, v = 1).
    soft = fdata.collate(data, np.arange(len(data)), value_blend=0.5)["value_soft"]
    assert soft.shape == (len(data), 3) and np.allclose(soft.sum(1), 1.0)
    has_v = np.isfinite(data.value)
    np.testing.assert_array_equal(soft[~has_v], np.eye(3, dtype=np.float32)[1 - data.outcome[~has_v].astype(int)])
    t = fdata.value_soft_target(np.array([1, -1, 0], np.int8), np.array([0.2, 0.2, np.nan], np.float32), 0.5)
    np.testing.assert_allclose(t, [[0.6, 0, 0.4], [0.1, 0, 0.9], [0, 1, 0]], atol=1e-6)
    ds = fdata.FogDataset(data)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, collate_fn=ds.collate_fn)
    batch = next(iter(dl))
    assert batch["policy_target"].shape == (8, fc.NUM_ACTIONS)
    assert batch["legal_mask"].dtype == torch.bool


def test_losses_and_overfit_one_batch(shard_dir):
    torch.manual_seed(0)
    data = fdata.load_data(shard_dir)
    b = fdata.to_torch(fdata.collate(data, np.arange(64)))
    net = FogNet(ModelConfig(blocks=1, channels=32))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    first = None
    for _ in range(60):
        losses = train.compute_losses(net(b["planes"]), b)
        assert all(torch.isfinite(v) for v in losses.values())
        first = first or {k: v.item() for k, v in losses.items()}
        opt.zero_grad()
        losses["loss"].backward()
        opt.step()
    assert losses["policy"].item() < 0.6 * first["policy"]
    assert losses["belief"].item() < 0.6 * first["belief"]
    net.eval()
    st = train.finish_stats(train.batch_stats(net(b["planes"]), b))
    assert 0 <= st["policy_top1"] <= 1 and st["belief_acc_hidden"] >= st["belief_baseline_empty"] - 0.05


def test_train_cli_agent_and_evaluate(shard_dir, tmp_path):
    out = tmp_path / "run"
    train.main(["--data", str(shard_dir), "--out", str(out), "--blocks", "1", "--channels", "16",
                "--steps", "24", "--batch-size", "32", "--warmup", "4", "--log-every", "8",
                "--eval-every", "12", "--val-frac", "0.2", "--quiet"])
    for f in ("best.pt", "last.pt", "log.jsonl", "summary.json"):
        assert (out / f).exists(), f
    summary = json.loads((out / "summary.json").read_text())["summary"]
    assert summary["steps"] == 24 and np.isfinite(summary["best_val_loss"])
    lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert {"config", "train", "val", "summary"} <= {x["type"] for x in lines}

    model, ckpt = load_checkpoint(out / "best.pt")
    assert ckpt["model_config"]["blocks"] == 1 and ckpt["features_version"] == fc.FEATURES_VERSION
    assert ckpt["features"] == {"version": 2, "num_planes": C, "belief_states": BS}
    agent = NNAgent((model, ckpt), temperature=0.0)
    assert agent.encoder.version == 2 and agent.encoder.belief_states == BS
    assert isinstance(agent, fc.Opponent)
    for seed in range(2):
        g = fc.play_game(agent, fc.Engine("random"), max_plies=100, seed=seed)
        assert g.is_over()
        g = fc.play_game(fc.Engine("greedy"), NNAgent((model, ckpt), temperature=1.0, seed=seed), max_plies=100, seed=seed)
        assert g.is_over()
    # Inputs are only Observations.
    game = fc.Game()
    with pytest.raises(TypeError):
        agent.observe(game)
    with pytest.raises(TypeError):
        agent.act(game)
    agent.reset(fc.WHITE, 0)
    o = game.observation(fc.WHITE)
    p = agent.policy(o)
    assert p.sum() == pytest.approx(1.0) and p[o.legal_actions()].sum() == pytest.approx(1.0)
    assert agent.act(o) in o.legal_actions()
    v = agent.value(o)
    assert v["win"] + v["draw"] + v["loss"] == pytest.approx(1.0, abs=1e-5)
    # Sampling is reproducible given the seed.
    def moves(seed):
        a = NNAgent((model, ckpt), temperature=1.0, seed=seed)
        return fc.play_game(a, fc.Engine("random"), max_plies=60, seed=1).moves()
    assert moves(3) == moves(3)

    res = feval.run(feval.build_parser().parse_args(
        ["--checkpoint", str(out / "best.pt"), "--opponents", "random", "--games", "2", "--baseline", "greedy",
         "--out", str(tmp_path / "eval.json")]))
    r = res["nn"]["random"]
    assert r["games"] == 2 and r["wins"] + r["draws"] + r["losses"] == 2
    assert r["as_white"]["games"] == 1 and r["as_black"]["games"] == 1
    assert "greedy" in res["baselines"]
    assert json.loads((tmp_path / "eval.json").read_text())["games"] == 2


def test_train_v1_on_v2_data_value_blend_and_old_checkpoints(shard_dir, tmp_path):
    """--features 1 trains a 32-plane network on the same records; NNAgent
    builds the matching v1 encoder; --value-blend trains on soft value
    targets; checkpoints without a ``features`` entry (older runs) load."""
    out = tmp_path / "v1"
    train.main(["--data", str(shard_dir), "--out", str(out), "--blocks", "1", "--channels", "8", "--features", "1",
                "--value-blend", "0.5", "--steps", "6", "--batch-size", "16", "--warmup", "2", "--val-frac", "0.2",
                "--quiet"])
    model, ckpt = load_checkpoint(out / "best.pt")
    assert ckpt["features"] == {"version": 1, "num_planes": 32, "belief_states": None}
    assert model.config.in_planes == 32 and ckpt["args"]["value_blend"] == 0.5
    agent = NNAgent((model, ckpt))
    assert agent.encoder.version == 1 and agent.encoder.num_planes == 32
    g = fc.play_game(agent, fc.Engine("random"), max_plies=60, seed=2)
    assert g.is_over()
    # An old-style checkpoint (no "features"; v1 in model_config) still loads as v1.
    old = dict(ckpt)
    old.pop("features")
    torch.save(old, tmp_path / "old.pt")
    m2, c2 = load_checkpoint(tmp_path / "old.pt")
    assert NNAgent((m2, c2)).encoder.version == 1
    # Unsupported feature sets are refused.
    bad = dict(ckpt, features={"version": 9, "num_planes": 32})
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "bad.pt")
    with pytest.raises(SystemExit):
        train.main(["--data", str(shard_dir), "--out", str(tmp_path / "x"), "--value-blend", "2", "--quiet"])


def test_train_time_budget(shard_dir, tmp_path):
    # --minutes alone: wall-clock cosine schedule, stops at the deadline, evaluates on a timer.
    out = tmp_path / "timed"
    t0 = time.time()
    train.main(["--data", str(shard_dir), "--out", str(out), "--blocks", "1", "--channels", "8",
                "--minutes", "0.1", "--batch-size", "16", "--warmup", "2", "--val-frac", "0.2", "--quiet"])
    assert time.time() - t0 < 60
    lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    summary = json.loads((out / "summary.json").read_text())["summary"]
    assert summary["steps"] > 0 and np.isfinite(summary["best_val_loss"])
    assert any(x["type"] == "val" for x in lines)
    lrs = [x["lr"] for x in lines if x["type"] == "train" and "lr" in x]
    if len(lrs) >= 2:
        assert lrs[-1] < lrs[0]  # decays on the clock


def test_parallel_evaluation_matches_sequential():
    """--jobs: games split over worker processes give exactly the results of
    one process (every game depends only on its index and the seed)."""
    seq = feval.play_match(lambda: fc.Engine("greedy", seed=8), "guardian", 6, 3, 80)
    par = feval.play_match_parallel({"kind": "engine", "spec": "greedy", "seed": 8}, "guardian", 6, 3, 80, jobs=2)
    timing = {"agent_ms_per_move", "opponent_ms_per_move"}
    assert {k: v for k, v in seq.items() if k not in timing} == {k: v for k, v in par.items() if k not in timing}
    assert par["games"] == 6 and par["as_white"]["games"] == 3


def test_score_summary():
    s = feval.score_summary([1, 1, 0.5, 0])
    assert s["score"] == pytest.approx(0.625) and s["wins"] == 2 and s["draws"] == 1
    assert s["ci95"] > 0 and s["elo"] > 0
    assert feval.elo(0.5) == 0


def test_device_selection():
    assert train.select_device("cpu").type == "cpu"
    assert train.select_device("auto").type in ("cpu", "cuda", "mps")
    assert not train.make_amp(torch.device("cpu"), "auto").enabled
    assert train.make_amp(torch.device("cpu"), "bf16").dtype == torch.bfloat16


def test_import_without_torch():
    """`import fogchess` (and the data tools) must not need torch."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import fogchess, fogchess.nn, fogchess.nn.data, fogchess.nn.gen_data\n"
        "assert fogchess.NUM_FEATURE_PLANES == 41\n"
        "try:\n    fogchess.nn.FogNet\nexcept ImportError:\n    pass\nelse:\n    raise SystemExit('torch leaked')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
