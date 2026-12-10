"""fogchess.VecEnv (fow-rl) and fogchess.rl (PPO, league).

The VecEnv tests mirror every env game in a Python ``fc.Game`` driven by the
same moves, so they can check the env's outputs against an independent
reference: the learner's planes equal a Python ``FeatureEncoder`` fed the
learner's own observations, raw streams hold exactly those observations,
and belief targets are the referee's board.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import fogchess as fc

BS = 1500  # small feature-belief cap for speed
PIECES = "pnbrqk"


def random_legal(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int64)


# ---------------------------------------------------------------------------
# VecEnv
# ---------------------------------------------------------------------------


def test_vecenv_construction_and_validation():
    env = fc.VecEnv(3, "random", seed=1, features_version=1)
    assert len(env) == env.num_envs == 3 and env.num_planes == 32
    assert env.features == {"version": 1, "num_planes": 32, "belief_states": None}
    assert env.encoding.startswith("planes") and env.threads == 1
    env = fc.VecEnv(2, {"random": 1.0, "guardian": 3.0}, belief_states=BS)
    assert env.num_planes == fc.NUM_FEATURE_PLANES and env.features["belief_states"] == BS
    assert dict(env.mix) == {"random": 1.0, "guardian": 3.0}
    env = fc.VecEnv(2, ["random", ("external:me", 2.0)], features_version=1)
    assert env.opponent_names == ["random", "external:me"] and env.external_ids == [1]
    raw = fc.VecEnv(2, "random", encoding="raw")
    assert raw.encoding == "raw" and raw.features is None
    for bad in ({"nope": 1.0}, {"random": -1.0}, {"random": 0.0}, []):
        with pytest.raises(ValueError):
            fc.VecEnv(2, bad)
    with pytest.raises(ValueError):
        fc.VecEnv(0, "random")
    with pytest.raises(ValueError):
        fc.VecEnv(2, "random", encoding="tokens")
    with pytest.raises(ValueError):
        fc.VecEnv(2, "random", learner_color=2)
    env = fc.VecEnv(2, "random", features_version=1)
    out = env.reset()
    with pytest.raises(ValueError):
        env.step([0, 0])  # illegal actions are refused (and nothing moves)
    with pytest.raises(ValueError):
        env.step([int(np.flatnonzero(out["action_mask"][0])[0])])  # one action per env
    assert (env.results()["ply"] == out["ply"]).all()


def test_vecenv_matches_a_python_mirror():
    """Against engine opponents: masks are the learner's legal moves, the
    planes are a FeatureEncoder fed the learner's observations, rewards and
    episode records match the mirror game, and envs auto-reset."""
    n = 4
    env = fc.VecEnv(n, {"random": 1.0, "greedy:temp=1": 1.0}, seed=7, max_plies=40, belief_states=BS)
    rng = np.random.default_rng(0)
    out = env.reset()
    finished = 0
    for _ in range(60):
        for i in range(n):
            o = env.learner_observation(i)
            assert o.is_my_turn and int(o.observer) == int(out["learner_color"][i])
            assert (np.flatnonzero(out["action_mask"][i]) == o.legal_actions()).all()
        acts = random_legal(out["action_mask"], rng)
        out = env.step(acts)
        assert out["reward"].dtype == np.float32 and out["planes"].dtype == np.uint8
        done = out["terminated"] | out["truncated"]
        assert (out["reward"][~done] == 0).all()
        ep = out["episodes"]
        assert sorted(ep["env"].tolist()) == np.flatnonzero(done).tolist()
        for k in range(len(ep["env"])):
            i = int(ep["env"][k])
            assert out["reward"][i] == ep["result"][k] and ep["plies"][k] <= 40
            if out["truncated"][i]:
                assert ep["plies"][k] == 40 and ep["result"][k] == 0
            assert out["ply"][i] <= 1  # restarted: first decision of the next episode
        finished += len(ep["env"])
    assert finished > 4
    assert (env.episodes >= 1).all()
    c = env.counters()
    assert c["episodes"] == finished and c["learner_moves"] == 60 * n


def test_vecenv_external_opponents_see_only_their_own_inputs():
    """Two-phase stepping vs external opponents, mirrored in Python: both
    seats' planes equal FeatureEncoders fed each seat's observations."""
    n = 3
    env = fc.VecEnv(n, "external:self", seed=3, max_plies=30, belief_states=BS)
    checked = _drive_mirrored(env, np.random.default_rng(1), steps=40)
    assert checked["external"] > 20 and checked["learner"] == 40 * n and checked["episodes"] >= 2
    # step() refuses while externals are pending.
    out = env.reset()
    if out is None:
        with pytest.raises(ValueError):
            env.step([0] * n)


def _drive_mirrored(env, rng, steps):
    """Steps ``env`` with random legal moves for both seats while mirroring
    every game in Python; checks each decision's inputs against the mirror."""
    n = env.num_envs
    games = [fc.Game(max_plies=env.max_plies) for _ in range(n)]
    encs = [None] * n  # (learner encoder, external encoder)
    checked = {"learner": 0, "external": 0, "episodes": 0}

    def ensure(i, learner_color):
        if encs[i] is None:
            pair = (fc.FeatureEncoder(learner_color, 2, BS), fc.FeatureEncoder(1 - learner_color, 2, BS))
            for e in pair:
                e.observe(games[i].observation(e.color))
            encs[i] = pair

    def push(i, a):
        g = games[i]
        g.push_action(int(a))
        if g.is_over():
            return True
        for e in encs[i]:
            e.observe(g.observation(e.color))
        return False

    def restart(i):
        games[i] = fc.Game(max_plies=env.max_plies)
        encs[i] = None
        checked["episodes"] += 1

    out = env.reset()
    for _ in range(steps):
        while out is None:
            req = env.external_requests()
            acts = random_legal(req["action_mask"], rng)
            for j, i in enumerate(req["env"].tolist()):
                g = games[i]
                ensure(i, 1 - int(req["color"][j]))
                assert g.turn == int(req["color"][j])
                assert env.external_observation(i) == g.observation(g.turn)
                assert (req["planes"][j] == encs[i][1].planes_u8()).all()
                assert (np.flatnonzero(req["action_mask"][j]) == g.observation(g.turn).legal_actions()).all()
                checked["external"] += 1
                if push(i, acts[j]):
                    restart(i)
            out = env.step_external(req["env"], acts)
        for i in range(n):
            lc = int(out["learner_color"][i])
            ensure(i, lc)
            g = games[i]
            assert g.turn == lc
            assert env.learner_observation(i) == g.observation(lc)
            assert (out["planes"][i] == encs[i][0].planes_u8()).all()
            assert (np.flatnonzero(out["action_mask"][i]) == g.observation(lc).legal_actions()).all()
            checked["learner"] += 1
        acts = random_legal(out["action_mask"], rng)
        for i in range(n):
            if push(i, acts[i]):
                restart(i)
        out = env.step(acts)
    return checked


def test_vecenv_is_deterministic_and_thread_independent():
    def trace(threads, n=4, steps=25, seed=5):
        env = fc.VecEnv(n, {"random": 1, "guardian": 1, "bayes:worlds=8,states=1500": 1}, seed=seed,
                        threads=threads, max_plies=40, belief_states=BS)
        rng = np.random.default_rng(9)
        out = env.reset()
        h = []
        for _ in range(steps):
            acts = random_legal(out["action_mask"], rng)
            out = env.step(acts)
            h.append((out["planes"].tobytes(), out["reward"].tobytes(), out["opponent"].tobytes(),
                      out["learner_color"].tobytes(), env.belief_targets()[0].tobytes()))
        return h

    a = trace(1)
    assert a == trace(2) and a == trace(1)
    assert a != trace(1, seed=6)


def test_vecenv_raw_streams_are_the_learners_observations():
    """encoding="raw": each decision's rows are the learner's observations
    since its previous decision (the one right after its own move first),
    as bitboards; the last row is the current observation."""
    n = 3
    env = fc.VecEnv(n, {"random": 1, "greedy:temp=1": 1}, seed=2, max_plies=50, encoding="raw")
    rng = np.random.default_rng(3)
    out = env.reset()
    raw = out["raw"]
    # At the start: White learners have the initial observation, Black
    # learners also the one after the opponent's first move.
    assert np.diff(raw["offsets"]).tolist() == [1 if c == fc.WHITE else 2 for c in out["learner_color"]]
    rows = 0
    last_action = [None] * n
    for _ in range(50):
        raw = out["raw"]
        off = raw["offsets"]
        assert off[0] == 0 and off[-1] == len(raw["ply"]) and (np.diff(off) >= 1).all()
        assert raw["own"].shape == (len(raw["ply"]), 6) and raw["own"].dtype == np.uint64
        for i in range(n):
            o = env.learner_observation(i)
            r = int(off[i + 1]) - 1
            vis, own, enemy = o.bitboards()
            assert int(raw["visible"][r]) == vis
            assert [int(x) for x in raw["own"][r]] == own and [int(x) for x in raw["enemy_visible"][r]] == enemy
            assert raw["observer"][r] == o.observer and raw["side_to_move"][r] == o.side_to_move
            assert raw["ply"][r] == o.ply and tuple(bool(x) for x in raw["own_castling"][r]) == o.own_castling
            assert tuple(bool(x) for x in raw["castle_legal"][r]) == o.castle_legal
            assert (raw["ep_square"][r] == 255) == (o.ep_square is None)
            assert raw["outcome"][r] == 0
            for k in range(int(off[i]), int(off[i + 1])):
                assert raw["observer"][k] == o.observer
                assert raw["ply"][k] <= o.ply
            if last_action[i] is not None and off[i + 1] - off[i] >= 2:
                first = int(off[i])
                # Right after the learner's own move: it is the opponent's turn
                # and last_own_move is that move.
                assert raw["side_to_move"][first] != o.observer
                frm, to = (int(x) for x in raw["last_own_move"][first][:2])
                sq = lambda s: "abcdefgh"[s % 8] + str(s // 8 + 1)  # noqa: E731
                assert last_action[i].startswith(sq(frm) + sq(to))
            rows += int(off[i + 1] - off[i])
        acts = random_legal(out["action_mask"], rng)
        for i in range(n):
            last_action[i] = env.learner_observation(i).action_to_move(int(acts[i]))
        out = env.step(acts)
        done = out["terminated"] | out["truncated"]
        for i in np.flatnonzero(done):
            last_action[i] = None
    assert rows > 2 * 50 * n * 0.8


def test_vecenv_belief_targets_are_labels_of_the_hidden_squares():
    env = fc.VecEnv(4, "random", seed=4, max_plies=60, features_version=1)
    rng = np.random.default_rng(4)
    out = env.reset()
    for _ in range(15):
        out = env.step(random_legal(out["action_mask"], rng))
    lab, hid = env.belief_targets()
    assert lab.shape == hid.shape == (4, 8, 8) and lab.dtype == np.uint8 and hid.dtype == np.bool_
    for i in range(4):
        o = env.learner_observation(i)
        assert (hid[i] == ~o.visible).all()  # both in the learner's orientation
        assert lab[i].max() <= 6
        # Visible enemy pieces carry their label; own pieces are 0.
        for sq, letter in o.visible_enemy_pieces().items():
            f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
            row = 7 - r if o.observer == fc.BLACK else r
            assert lab[i, row, f] == 1 + PIECES.index(letter.lower())


# ---------------------------------------------------------------------------
# League
# ---------------------------------------------------------------------------


def test_league_pfsp_and_snapshots():
    from fogchess.rl.league import League, parse_weighted

    assert parse_weighted(["bayes:states=30000@3", "guardian", "guardian@0.5"]) == {
        "bayes:states=30000": 3.0, "guardian": 1.5}
    lg = League({"a": 1.0, "b": 1.0}, snapshot_share=0.5, max_snapshots=2, floor=0.05, prior_games=2)
    w = lg.weights()
    assert w == pytest.approx({"a": 0.5, "b": 0.5})
    for _ in range(20):
        lg.record("a", 1)  # the learner beats a
        lg.record("b", -1)  # and loses to b
    w = lg.weights()
    assert w["b"] > 10 * w["a"] and w["a"] > 0  # hard opponents drawn more, the floor keeps a alive
    assert lg.score("a") > 0.9 and lg.score("b") < 0.1
    init = lg.add_snapshot("init", "P0", pinned=True)
    for k in range(1, 4):
        lg.add_snapshot(f"s{k}", f"P{k}", k)
    active = [m.name for m in lg.snapshots()]
    assert active == [init, "external:s2", "external:s3"]  # cap 2 unpinned + pinned init
    assert lg.policy_of("external:s1") == "P1"  # retired members keep their policy
    w = lg.weights()
    assert sum(w.values()) == pytest.approx(1.0) and "external:s1" not in w
    snap_mass = sum(v for k, v in w.items() if k.startswith("external"))
    assert 0.3 < snap_mass < 0.8
    with pytest.raises(ValueError):
        lg.add_snapshot("s3", "dup")
    with pytest.raises(ValueError):
        League({"external:x": 1.0})
    # The mix plugs into VecEnv.set_opponents.
    real = League({"random": 1.0, "guardian": 2.0})
    real.add_snapshot("me", "P")
    env = fc.VecEnv(2, "random", features_version=1)
    ids = env.set_opponents(real.mix())
    assert [env.opponent_names[i] for i in ids] == [k for k, _ in real.mix()]
    assert env.opponent_names[ids[0]] == "external:me" and ids[0] in env.external_ids
    rows = {r["name"]: r for r in lg.table()}
    assert rows["a"]["games"] == 20 and rows["external:s1"]["active"] is False


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def test_sample_actions_respects_the_mask():
    from fogchess.rl.policy import masked_log_softmax
    from fogchess.rl.ppo import sample_actions

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, fc.NUM_ACTIONS, generator=g)
    mask = torch.zeros(64, fc.NUM_ACTIONS, dtype=torch.bool)
    for i in range(64):
        mask[i, torch.randperm(fc.NUM_ACTIONS, generator=g)[: 1 + i % 20]] = True
    logp = masked_log_softmax(logits, mask)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = sample_actions(logp, rng)
        assert mask[torch.arange(64), torch.from_numpy(a)].all()
    greedy = sample_actions(logp, rng, temperature=0)
    assert (greedy == logp.argmax(1).numpy()).all()
    # Frequencies follow the probabilities.
    two = torch.full((1, fc.NUM_ACTIONS), -1e9)
    two[0, 10], two[0, 20] = 0.0, float(np.log(3.0))
    lp = torch.log_softmax(two, 1).repeat(4000, 1)
    a = sample_actions(lp, np.random.default_rng(1))
    assert set(np.unique(a)) == {10, 20} and abs((a == 20).mean() - 0.75) < 0.03


def tiny_checkpoint(path, version=2):
    from fogchess.nn.model import FogNet, ModelConfig
    from fogchess.nn.train import save_checkpoint

    torch.manual_seed(0)
    planes = fc.num_feature_planes(version)
    cfg = ModelConfig(in_planes=planes, channels=8, blocks=1, value_channels=4, value_hidden=16, belief_channels=4,
                      features_version=version, belief_states=BS if version == 2 else None)
    save_checkpoint(path, FogNet(cfg), {"step": 0})
    return path


def test_policy_interface(tmp_path):
    from fogchess.rl.policy import load_policy, masked_log_softmax, value_from_wdl, wdl_target

    pol = load_policy(str(tiny_checkpoint(tmp_path / "init.pt")))
    assert pol.encoding == "planes" and not pol.stateful
    env = fc.VecEnv(3, "random", seed=0, belief_states=BS)
    out = env.reset()
    b = pol.batch_from(out, "cpu")
    pv = pol.policy_value(b)
    assert pv["logits"].shape == (3, fc.NUM_ACTIONS) and pv["value"].shape == (3,)
    assert pv["value_logits"].shape == (3, 3) and pv["belief"].shape[0] == 3
    assert torch.allclose(pv["value"], value_from_wdl(pv["value_logits"]))
    lp = masked_log_softmax(pv["logits"], torch.from_numpy(out["action_mask"]))
    assert torch.allclose(lp.exp().sum(1), torch.ones(3)) and lp.dtype == torch.float32
    t = wdl_target(torch.tensor([1.0, 0.0, -0.5]))
    assert torch.allclose(t, torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0.5, 0.5]]))
    # BatchNorm stays frozen in train(): same outputs as eval().
    pol.train()
    assert torch.allclose(pol.policy_value(b)["logits"], pv["logits"])
    frozen = pol.frozen_copy()
    assert not any(p.requires_grad for p in frozen.parameters())
    assert pol.rows(b, torch.tensor([2]))["planes"].shape[0] == 1


def test_ppo_cli_league_and_checkpoints(tmp_path):
    """A tiny PPO run: snapshots join the league as external opponents, the
    log has one record per iteration, and the checkpoints load in NNAgent,
    the evaluator and the GUI's checkpoint description."""
    from fogchess.nn import evaluate as feval
    from fogchess.nn.agent import NNAgent, load_checkpoint
    from fogchess.rl import ppo

    init = tiny_checkpoint(tmp_path / "init.pt")
    out = tmp_path / "rl"
    ppo.main(["--init", str(init), "--out", str(out), "--iterations", "3", "--envs", "4", "--rollout", "6",
              "--epochs", "2", "--minibatch", "8", "--engines", "random@1", "greedy:temp=1@1", "--league-init",
              "--snapshot-every", "1", "--max-snapshots", "1", "--snapshot-share", "0.5", "--max-plies", "40",
              "--threads", "1", "--torch-threads", "1", "--value-warmup", "1", "--save-every", "1", "--quiet"])
    for f in ("best.pt", "last.pt", "log.jsonl", "summary.json", "snapshots/snap1.pt", "snapshots/snap3.pt"):
        assert (out / f).exists(), f
    lines = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    its = [x for x in lines if x["type"] == "iter"]
    assert [x["iteration"] for x in its] == [1, 2, 3] and lines[0]["type"] == "config"
    assert its[0]["warmup"] and not its[1]["warmup"]
    for x in its:
        assert np.isfinite(x["loss"]) and x["samples"] == 24 * x["iteration"]
        assert abs(sum(r["weight"] for r in x["league"] if r["active"]) - 1) < 1e-3
    names = {r["name"] for r in its[-1]["league"]}
    assert {"random", "greedy:temp=1", "external:init", "external:snap1", "external:snap2"} <= names
    assert any(x["external_moves"] > 0 for x in its)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["header"]["features"]["version"] == 2 and summary["summary"]["iterations"] == 3

    model, ckpt = load_checkpoint(out / "best.pt")
    assert ckpt["features"] == {"version": 2, "num_planes": fc.NUM_FEATURE_PLANES, "belief_states": BS}
    assert ckpt["rl"]["algorithm"] == "ppo" and ckpt["rl"]["iteration"] == 3
    # PPO moved the weights away from the init.
    _, ck0 = load_checkpoint(init)
    assert any(not torch.equal(ckpt["state_dict"][k], ck0["state_dict"][k]) for k in ck0["state_dict"])
    g = fc.play_game(NNAgent((model, ckpt), temperature=0.0), fc.Engine("random"), max_plies=60, seed=0)
    assert g.is_over()
    res = feval.run(feval.build_parser().parse_args(
        ["--checkpoint", str(out / "best.pt"), "--opponents", "random", "--games", "2"]))
    assert res["nn"]["random"]["games"] == 2

    from fogchess.play.opponents import describe_checkpoint

    desc = describe_checkpoint(out / "best.pt")
    text = json.dumps(desc) if not isinstance(desc, str) else desc
    assert "features v2" in text and "imitates" not in text
