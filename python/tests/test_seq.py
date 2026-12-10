"""Token format (fogchess.Tokenizer / decode_tokens / replay_games), the
compact games format, and the sequence model (fogchess.seq): exact
invertibility, information isolation, incremental-vs-full equivalence,
training, the agent and its integration with evaluation and the GUI."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

import fogchess as fc
from conftest import FENS, equivalent_pairs

F = fc.TOKEN_FIELDS


def streams_of(n, seed, fens=FENS, max_plies=140):
    """Both players' observation streams of random games."""
    rng = random.Random(seed)
    for i in range(n):
        g = fc.Game(fens[i % len(fens)], max_plies)
        s = ([g.observation(0)], [g.observation(1)])
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
            for c in (0, 1):
                s[c].append(g.observation(c))
        yield g, s


def tokenize(stream):
    t = fc.Tokenizer()
    return [t.observe(o) for o in stream]


# --------------------------------------------------------------------------
# Token format
# --------------------------------------------------------------------------


def test_constants_and_start_snapshot():
    assert fc.TOKEN_FORMAT_VERSION == 1 and F == 8
    assert fc.TOKEN_FIELD_NAMES == ["type", "ply", "square", "content", "promo", "flags", "ep", "outcome"]
    assert fc.NUM_TOKEN_CONTENTS == 14 == len(fc.TOKEN_CONTENT_NAMES)
    g = fc.Game()
    w, b = fc.Tokenizer(fc.WHITE), fc.Tokenizer(fc.BLACK)
    assert w.color == 0 and fc.Tokenizer().color is None
    tw, tb = w.observe(g.observation(0)), b.observe(g.observation(1))
    assert tw.dtype == np.int32 and tw.shape == (33, F)
    # Oriented frame: both colours see the same 32 squares; only the step row differs.
    np.testing.assert_array_equal(tw[:32], tb[:32])
    assert (tw[:32, 0] == 0).all() and list(tw[:32, 2]) == sorted(tw[:32, 2])
    names = fc.TOKEN_CONTENT_NAMES
    content = {int(r[2]): names[r[3]] for r in tw[:32]}
    assert content[4] == "own_king" and content[3] == "own_queen" and content[12] == "own_pawn"
    assert content[20] == "empty" and content[28] == "empty"
    assert tw[32].tolist() == [1, 0, 64, 64, 0, 1 | 2 | 16, 0, 0]
    assert tb[32].tolist() == [1, 0, 64, 64, 0, 1 | 2 | 32, 0, 0]
    assert w.board().shape == (8, 8) and w.observations == 1


def test_own_move_rows_use_the_action_orientation():
    g = fc.Game()
    t = [fc.Tokenizer(0), fc.Tokenizer(1)]
    for c in (0, 1):
        t[c].observe(g.observation(c))
    for uci in ("e2e4", "e7e5", "g1f3"):
        mover = g.turn
        g.push(uci)
        own = t[mover].observe(g.observation(mover))[-1]
        opp = t[1 - mover].observe(g.observation(1 - mover))[-1]
        assert own[0] == 2 and opp[0] == 3 and opp[2] == opp[3] == 64
        a = g.observation(mover).move_to_action(uci)
        assert a // 73 == own[2]
        assert own[5] & 16 == 0 and opp[5] & 16 == 16  # who is to move


def test_decoding_reconstructs_every_observation():
    n_obs = 0
    seen = {"ep": False, "promo": False, "outcome": False}
    for _, s in streams_of(24, seed=3):
        for stream in s:
            rows = tokenize(stream)
            assert all(r[-1, 0] != 0 and (r[:-1, 0] == 0).all() for r in rows)
            allrows = np.concatenate(rows)
            seen["ep"] |= bool((allrows[:, 6] > 0).any())
            seen["promo"] |= bool((allrows[:, 4] > 0).any())
            seen["outcome"] |= bool((allrows[:, 7] > 0).any())
            for color in (None, stream[0].observer):
                dec = fc.decode_tokens(allrows, color)
                assert dec == stream
                assert all(a.same_info(b) for a, b in zip(dec, stream))
            n_obs += len(stream)
    assert n_obs > 2000 and all(seen.values()), seen


def test_zero_redundancy_square_rows_are_changes_only():
    for _, s in streams_of(6, seed=5):
        for stream in s:
            t = fc.Tokenizer()
            prev = np.zeros(64, np.uint8)
            for o in stream:
                rows = t.observe(o)
                now = t.board().reshape(64)
                changed = np.flatnonzero(now != prev)
                assert list(rows[:-1, 2]) == list(changed)
                assert list(rows[:-1, 3]) == list(now[changed])
                prev = now.copy()


def test_tokens_are_a_function_of_the_observation_stream():
    diverged = 0
    for tested in (fc.WHITE, fc.BLACK):
        for sa, sb, diff in equivalent_pairs(40, seed=20 + tested, tested=tested):
            assert sa == sb
            ta, tb = fc.Tokenizer(tested), fc.Tokenizer(tested)
            for oa, ob, d in zip(sa, sb, diff):
                assert ta.observe(oa).tobytes() == tb.observe(ob).tobytes()
                diverged += d
    assert diverged >= 30, "the test had no power (hidden states never differed)"


def test_explicit_hidden_difference():
    ga = fc.Game.from_moves(["a2a3", "h7h6"])
    gb = fc.Game.from_moves(["a2a3", "h7h5"])
    assert ga.fen() != gb.fen()
    ra = np.concatenate(tokenize([fc.Game().observation(0)] + [ga.observation(0)]))
    rb = np.concatenate(tokenize([fc.Game().observation(0)] + [gb.observation(0)]))
    np.testing.assert_array_equal(ra, rb)


def test_tokenizer_rejects_other_inputs():
    g = fc.Game()
    t = fc.Tokenizer(fc.WHITE)
    with pytest.raises(TypeError):
        t.observe(g)
    with pytest.raises(ValueError):
        t.observe(g.observation(fc.BLACK))
    with pytest.raises(ValueError):
        fc.decode_tokens(np.zeros((2, 7), np.int32))
    bad = t.observe(g.observation(fc.WHITE)).copy()
    bad[0, 3] = 14
    with pytest.raises(ValueError):
        fc.decode_tokens(bad)


def test_replay_games_matches_the_referee():
    rng = random.Random(9)
    games, acts, offs = [], [], [0]
    for _ in range(8):
        g = fc.Game(max_plies=90)
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
        games.append(g)
        h = fc.Game(max_plies=90)
        for u in g.moves():
            acts.append(h.observation(h.turn).move_to_action(u))
            h.push(u)
        offs.append(len(acts))
    r = fc.replay_games(np.array(acts, np.int64), np.array(offs, np.int64), max_plies=90)
    assert r["tokens"].shape[1] == F and r["stream_offsets"].size == 2 * len(games) + 1
    assert list(r["game_plies"]) == [g.ply for g in games]
    assert list(r["game_result"]) == [{"1-0": 1, "0-1": -1}.get(g.result(), 0) for g in games]
    i = 0
    for gi, g in enumerate(games):
        h = fc.Game(max_plies=90)
        streams = [r["tokens"][r["stream_offsets"][2 * gi + c]: r["stream_offsets"][2 * gi + c + 1]] for c in (0, 1)]
        for c in (0, 1):
            assert fc.decode_tokens(streams[c])[0] == h.observation(c)
        for u in g.moves():
            mover = h.turn
            o = h.observation(mover)
            assert r["color"][i] == mover and r["ply"][i] == h.ply and r["game"][i] == gi
            assert r["decision_stream"][i] == 2 * gi + mover
            step = streams[mover][r["decision_token"][i]]
            assert step[0] in (1, 3) and step[1] == h.ply and step[5] & 16
            legal = r["legal_actions"][r["legal_offsets"][i]: r["legal_offsets"][i + 1]]
            assert list(legal) == o.legal_actions()
            # Label: the hidden enemy planes of the referee (mover orientation).
            hidden = h.hidden_enemy_planes(mover)
            lab = r["hidden_label"][i]
            for k in range(6):
                np.testing.assert_array_equal(lab == k + 1, hidden[k] + (o.planes()[6 + k] > 0) > 0)
            h.push(u)
            i += 1
    with pytest.raises(ValueError):
        fc.replay_games(np.array([0], np.int64), np.array([0, 1], np.int64))
    with pytest.raises(ValueError):
        fc.replay_games(np.array([1, 2], np.int64), np.array([0, 3], np.int64))


# --------------------------------------------------------------------------
# Compact games + training data
# --------------------------------------------------------------------------

torch = pytest.importorskip("torch")

from fogchess.nn import data as ndata  # noqa: E402
from fogchess.nn import gen_data  # noqa: E402
from fogchess.seq import data as sdata  # noqa: E402
from fogchess.seq import train as strain  # noqa: E402
from fogchess.seq.agent import SeqAgent, load_seq_checkpoint  # noqa: E402
from fogchess.seq.model import FIRST_ARCHITECTURE, SeqConfig, SeqNet, action_to_squares, count_parameters  # noqa: E402


@pytest.fixture(scope="module")
def games_dir(tmp_path_factory):
    shards = tmp_path_factory.mktemp("shards")
    gen_data.main(["--out", str(shards), "--games", "14", "--shard-games", "5", "--teachers", "guardian", "greedy",
                   "--seed", "4", "--max-plies", "120", "--opening-random-plies", "6", "--opening-random-prob", "0.5",
                   "--features", "1", "--quiet"])
    out = tmp_path_factory.mktemp("games")
    meta = sdata.convert_imitation(shards, out)
    return shards, out, meta


def test_convert_and_load_reproduce_the_shards(games_dir):
    shards, out, meta = games_dir
    assert meta["games"] == 14 and not meta["result_stored"] and meta["max_plies"] == 120
    arrays, m2 = sdata.read_games(out)
    assert set(arrays) == {"plies", "game_index", "white", "black", "action", "value", "random_move",
                           "policy_count", "policy_action", "policy_prob"}
    fd = ndata.load_data(shards)
    sd = sdata.load_seq_data(out)
    assert len(sd) == len(fd) and sd.num_games == 14 and sd.num_streams == 28
    np.testing.assert_array_equal(sd.action, fd.action)
    np.testing.assert_array_equal(sd.legal_offsets, fd.legal_offsets)
    np.testing.assert_array_equal(sd.legal_actions, fd.legal_actions)
    np.testing.assert_array_equal(sd.hidden_label.reshape(-1, 8, 8), fd.hidden_label)
    np.testing.assert_array_equal(sd.hidden_mask, fd.hidden_mask)
    np.testing.assert_array_equal(sd.outcome, fd.outcome)
    np.testing.assert_array_equal(sd.color, fd.color)
    # Sparse teacher policy == the dense CSR one.
    b = sdata.collate(sd, np.arange(sd.num_streams))
    order = b["decision"]
    dense = ndata.collate(fd, order)
    np.testing.assert_array_equal(b["policy_target"], dense["policy_target"])
    np.testing.assert_array_equal(b["legal_mask"], dense["legal_mask"])
    np.testing.assert_array_equal(b["belief_mask"], dense["belief_mask"])
    np.testing.assert_array_equal(b["belief_target"], dense["belief_target"])
    # Same validation games as fogchess.nn on the same ids.
    _, fval = fd.split_by_game(0.3, seed=2)
    _, sval = sd.split_by_game(0.3, seed=2)
    assert sorted(sd.decisions_of(sval)) == sorted(fval)
    st = sdata.token_statistics(sd)
    assert st["start_snapshot"]["max"] == 33 and st["per_ply"]["mean"] >= 1
    assert st["per_stream"]["max"] == int(sd.stream_lengths().max())


def test_slot_indices():
    toks = np.array([[0, 0, 5, 2, 0, 0, 0, 0], [1, 0, 64, 64, 0, 0, 0, 0],
                     [0, 1, 5, 1, 0, 0, 0, 0], [0, 1, 9, 3, 0, 0, 0, 0], [3, 1, 64, 64, 0, 16, 0, 0]])
    s = sdata.slot_indices(toks, np.array([1, 4]))
    assert s.shape == (2, 64)
    assert s[0, 5] == 0 and s[1, 5] == 2 and s[1, 9] == 3 and s[0, 9] == -1 and s[1, 0] == -1


def test_human_converter(tmp_path):
    rng = random.Random(1)
    lines = []
    for i in range(4):
        g = fc.Game()
        for _ in range(30 + 7 * i):
            if g.is_over():
                break
            g.push_action(rng.choice(g.legal_actions()))
        over = g.is_over()
        res = g.result() if over else ("1-0" if i % 2 else "0-1")
        term = "king_capture" if over and g.outcome.reason == "king_captured" else ("timeout" if i == 2 else "resign")
        if over and term != "king_capture":
            continue
        lines.append(json.dumps({"idx": i, "result": res, "termination": term, "moves": g.moves()}))
    src = tmp_path / "h.jsonl"
    src.write_text("\n".join(lines) + "\n")
    meta = sdata.convert_human(src, tmp_path / "h")
    assert meta["result_stored"] and not meta["teacher_policy"]
    d = sdata.load_seq_data(tmp_path / "h", timeout_value_weight=0.0)
    assert d.num_games == len(lines)
    # One-hot targets on the human move.
    np.testing.assert_array_equal(d.policy_actions, d.action)
    timeouts = [j for j, x in enumerate(lines) if json.loads(x)["termination"] == "timeout"]
    for j in range(d.num_games):
        w = d.value_weight[d.game == j]
        assert (w == (0.0 if j in timeouts else 1.0)).all()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def small_config(**kw):
    return SeqConfig(**{"d_model": 32, "layers": 2, "heads": 2, "mlp_ratio": 2, **kw})


@pytest.mark.parametrize(
    "kw", [{}, {"chunk": 3}, {"belief_head": False}, {"decoder_cross": True}, {"square_link": False},
           {"pair_policy": False}, dict(FIRST_ARCHITECTURE), {**FIRST_ARCHITECTURE, "decoder_cross": False},
           {**FIRST_ARCHITECTURE, "decoder_layers": 2}, {**FIRST_ARCHITECTURE, "belief_head": False}])
def test_incremental_equals_full_sequence(games_dir, kw):
    torch.manual_seed(0)
    _, out, _ = games_dir
    d = sdata.load_seq_data(out)
    kw = dict(kw)
    chunk = kw.pop("chunk", 1)  # observations per extend() call (decisions only at chunk ends)
    m = SeqNet(small_config(**kw)).eval()
    with torch.no_grad():  # make the optional parts matter (they start near zero)
        if m.config.square_link:
            for blk in m.blocks:
                blk.link.weight.normal_(0, 0.3)
        if m.config.pair_policy:
            m.pol_q.weight.normal_(0, 0.3)
            m.pol_k.weight.normal_(0, 0.3)
    streams = [0, 1, 6, 9]
    b = sdata.to_torch(sdata.collate(d, streams))
    with torch.no_grad():
        full = m(b)
    assert full["policy"].shape == (b["dec_b"].shape[0], fc.NUM_ACTIONS)
    assert ("belief" in full) == (kw.get("belief_head", True))
    k = 0
    for s in streams:
        toks = d.stream_tokens(s)
        st = m.init_state()
        steps = np.flatnonzero(toks[:, 0] != 0)
        decs = set(d.decision_token[d.stream_decisions[s]].tolist())
        prev = 0
        for i, t in enumerate(steps):
            if t in decs or (i + 1) % chunk == 0 or i == steps.size - 1:
                m.extend(st, toks[prev: t + 1])
                prev = t + 1
            if t in decs:
                o = m.decide(st)
                for key, v in o.items():
                    torch.testing.assert_close(v, full[key][k], atol=2e-5, rtol=1e-4)
                k += 1
        assert st.length == toks.shape[0]
    assert k == b["dec_b"].shape[0]


def test_prev_same_square(games_dir):
    t = np.zeros((6, 8), np.int32)
    t[:, 0] = [0, 0, 1, 0, 0, 2]
    t[:, 2] = [12, 28, 64, 12, 28, 0]
    assert sdata.prev_same_square(t).tolist() == [-1, -1, -1, 0, 1, -1]
    _, out, _ = games_dir
    d = sdata.load_seq_data(out)
    for s in (0, 3):
        toks = d.stream_tokens(s)
        last, want = {}, []
        for i, row in enumerate(toks):
            if row[0] == 0:
                want.append(last.get(int(row[2]), -1))
                last[int(row[2])] = i
            else:
                want.append(-1)
        assert sdata.prev_same_square(toks).tolist() == want


def test_policy_layout_and_parameter_count():
    assert 1.7e6 < count_parameters(SeqNet()) < 1.9e6
    assert 1.5e6 < count_parameters(SeqNet(SeqConfig(**FIRST_ARCHITECTURE))) < 1.6e6
    torch.manual_seed(0)
    small = SeqNet(small_config()).eval()
    with torch.no_grad():
        small.policy.weight.zero_()
        small.policy.bias.copy_(torch.arange(73, dtype=torch.float32))
        small.pol_q.weight.zero_()  # pair term off: only the per-slot planes
        small.pol_q.bias.zero_()
    st = small.init_state()
    small.extend(st, fc.Tokenizer(0).observe(fc.Game().observation(0)))
    logits = small.decide(st)["policy"]
    # logits[(sq * 73) + plane] == plane: the AlphaZero layout from_sq' * 73 + plane.
    assert torch.equal(logits.view(64, 73), torch.arange(73, dtype=torch.float32).expand(64, 73))


def test_config_defaults_and_legacy_checkpoints():
    cfg = SeqConfig()
    assert (cfg.square_link, cfg.pair_policy, cfg.decoder_layers, cfg.decoder_cross) == (True, True, 2, False)
    # a config stored before the options existed loads as it was trained
    old = {k: v for k, v in SeqConfig(**FIRST_ARCHITECTURE).to_dict().items()
           if k not in ("square_link", "pair_policy")}
    assert SeqConfig.from_dict(old) == SeqConfig(**FIRST_ARCHITECTURE)
    assert SeqConfig.from_dict(cfg.to_dict()) == cfg


def test_pair_policy_targets():
    """The pair term of action a scores (from', to') of its move, in the
    mover's orientation, for both colours."""
    m = SeqNet(small_config(pair_policy=True))
    g = fc.Game()
    w = g.observation(0)
    a = w.move_to_action("e2e4")
    assert int(m.action_pair[a]) == 12 * 64 + 28
    g.push("e2e4")
    b = g.observation(1)
    assert int(m.action_pair[b.move_to_action("e7e5")]) == 12 * 64 + 28  # oriented: e2 -> e4
    assert int(m.action_pair[b.move_to_action("g8f6")]) == 6 * 64 + 21   # oriented: g1 -> f3
    to = action_to_squares()
    assert int((to >= 0).sum()) == 1858  # on-board (from, plane) pairs of the 4672 layout


# --------------------------------------------------------------------------
# Training, agent, evaluation, GUI
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(games_dir, tmp_path_factory):
    _, out, _ = games_dir
    run = tmp_path_factory.mktemp("seqrun")
    strain.main(["--games", str(out), "--out", str(run), "--d-model", "32", "--layers", "2", "--heads", "2",
                 "--mlp-ratio", "2", "--steps", "16", "--tokens", "1024", "--warmup", "4", "--log-every", "4",
                 "--eval-every", "8", "--val-frac", "0.2", "--value-blend", "0.3", "--quiet"])
    return run


def test_train_cli_and_checkpoint(trained):
    for f in ("best.pt", "last.pt", "log.jsonl", "summary.json"):
        assert (trained / f).exists(), f
    s = json.loads((trained / "summary.json").read_text())
    assert s["summary"]["steps"] == 16 and np.isfinite(s["summary"]["best_val_loss"])
    assert "belief_acc_hidden" in s["summary"]["final"]
    model, ckpt = load_seq_checkpoint(trained / "best.pt")
    assert ckpt["format"] == "fogchess-seq" and ckpt["model_type"] == "seq-transformer"
    assert ckpt["token_format_version"] == fc.TOKEN_FORMAT_VERSION
    bad = dict(ckpt, token_format_version=99)
    torch.save(bad, trained / "bad.pt")
    with pytest.raises(ValueError, match="token format"):
        load_seq_checkpoint(trained / "bad.pt")


def test_agent_plays_and_is_isolated(trained):
    pair = load_seq_checkpoint(trained / "best.pt")
    agent = SeqAgent(pair, temperature=0.0)
    assert isinstance(agent, fc.Opponent)
    for seed in range(2):
        g = fc.play_game(agent, fc.Engine("random"), max_plies=80, seed=seed)
        assert g.is_over()
        g = fc.play_game(fc.Engine("greedy"), SeqAgent(pair, temperature=1.0, seed=seed), max_plies=80, seed=seed)
        assert g.is_over()
    game = fc.Game()
    with pytest.raises(TypeError):
        agent.observe(game)
    with pytest.raises(TypeError):
        agent.act(game)
    agent.reset(fc.WHITE, 0)
    o = game.observation(fc.WHITE)
    p = agent.policy(o)
    assert p.sum() == pytest.approx(1.0) and p[o.legal_actions()].sum() == pytest.approx(1.0)
    v = agent.value(o)
    assert v["win"] + v["draw"] + v["loss"] == pytest.approx(1.0, abs=1e-5)
    assert agent.evaluate(o)["belief"].shape == (7, 8, 8)
    # Identical observation streams (different hidden states) -> identical outputs.
    for sa, sb, _ in equivalent_pairs(12, seed=31, tested=fc.WHITE):
        a, b = SeqAgent(pair), SeqAgent(pair)
        a.reset(0)
        b.reset(0)
        for oa, ob in zip(sa, sb):
            a.observe(oa)
            b.observe(ob)
            if oa.is_my_turn and not oa.is_terminal:
                assert a.evaluate(oa)["policy"].tobytes() == b.evaluate(ob)["policy"].tobytes()


def test_loader_evaluate_and_gui_accept_seq_checkpoints(trained, tmp_path):
    from fogchess.nn import evaluate as feval
    from fogchess.nn.agent import NNAgent, checkpoint_info, load_agent, load_checkpoint
    from fogchess.play.opponents import describe_checkpoint, discover_models

    pair = load_checkpoint(trained / "best.pt")
    assert isinstance(pair[0], SeqNet)
    assert checkpoint_info(pair[1]) == {"model_type": "seq-transformer", "token_format_version": 1}
    assert isinstance(load_agent(trained / "best.pt"), SeqAgent)
    with pytest.raises(ValueError):
        NNAgent(pair)
    res = feval.run(feval.build_parser().parse_args(
        ["--checkpoint", str(trained / "best.pt"), "--opponents", "random", "--games", "2"]))
    assert res["nn"]["random"]["games"] == 2
    summary, details = describe_checkpoint(trained / "best.pt")
    assert "transformer on raw observation tokens" in summary and "token format v1" in summary
    models = tmp_path / "models" / "seqnet"
    models.mkdir(parents=True)
    for f in ("best.pt", "summary.json"):
        (models / f).write_bytes((trained / f).read_bytes())
    found = discover_models([tmp_path / "models"], None)
    assert [m.name for m in found] == ["seqnet"]
