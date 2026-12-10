"""The GUI backend (fogchess.play): HTTP API, opponents, and the guarantee
that during a game the browser receives nothing but the human's own view."""

from __future__ import annotations

import http.client
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

import fogchess as fc
from fogchess.play import paths
from fogchess.play.opponents import Catalog, describe_checkpoint, discover_models, engine_catalog, engine_spec
from fogchess.play.server import PlayServer
from fogchess.play.session import GameSession, san

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO / "models" / "starter-imitation-6x64" / "best.pt"
#: Every network shipped in the repository (v1 and v2 feature sets).
SHIPPED = sorted((REPO / "models").glob("*/best.pt"))


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


class Client:
    def __init__(self, server: PlayServer):
        self.server = server

    def call(self, path, body=None, token=True, host=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Fogchess-Token"] = self.server.token
        if host:
            headers["Host"] = host
        req = urllib.request.Request(
            self.server.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, raw.decode()

    def ok(self, path, body=None):
        status, data = self.call(path, body)
        assert status == 200, (path, status, data)
        return data

    def new(self, opponent, color="white", **extra):
        return self.ok("/api/new", {"opponent": opponent, "color": color, **extra})

    def wait_turn(self, st, timeout=60.0):
        """Long-polls until it is the human's turn or the game is over."""
        deadline = time.monotonic() + timeout
        while st["status"] == "thinking":
            assert time.monotonic() < deadline, "opponent took too long"
            st = self.ok(f"/api/state?session={st['session']}&since={st['version']}")
        return st


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("FOGCHESS_DATA_DIR", str(tmp_path / "data"))
    extra = {
        "scripted-a": lambda seed: (ScriptedOpponent(["h7h6", "g7g6", "a7a6"]), "scripted A"),
        "scripted-b": lambda seed: (ScriptedOpponent(["h7h5", "g7g5", "a7a6"]), "scripted B"),
        "gated": lambda seed: (GatedOpponent(), "gated"),
        "crash": lambda seed: (CrashingOpponent(), "crash"),
    }
    catalog = Catalog(models_dir=tmp_path / "models", repo_root=REPO, extra=extra)
    srv = PlayServer(catalog, min_think=0, prefs_file=tmp_path / "prefs.json").start()
    yield srv
    srv.close()


@pytest.fixture
def client(server):
    return Client(server)


class ScriptedOpponent:
    """Plays a fixed list of moves; records every observation it gets."""

    def __init__(self, moves):
        self.moves = list(moves)
        self.seen = []

    def reset(self, color, seed=None):
        self.color = color

    def observe(self, obs):
        assert isinstance(obs, fc.Observation)
        self.seen.append(obs)

    def act(self, obs):
        assert isinstance(obs, fc.Observation) and obs.observer == self.color
        return obs.move_to_action(self.moves.pop(0))


class GatedOpponent:
    """Random mover that thinks until released (to test 'not your turn')."""

    def __init__(self):
        self.go = threading.Event()
        self.rng = random.Random(0)

    def reset(self, color, seed=None):
        pass

    def observe(self, obs):
        pass

    def act(self, obs):
        self.go.wait(30)
        return self.rng.choice(obs.legal_actions())


class CrashingOpponent(GatedOpponent):
    def act(self, obs):
        raise RuntimeError("boom")


TOP_KEYS = {
    "session", "version", "you", "opponent", "status", "ply", "turn", "view", "moves",
    "last_own_move", "just_lost", "captured", "lost", "result", "reveal",
}
VIEW_KEYS = {"visible", "own", "enemy", "legal_moves"}
OPPONENT_KEYS = {"kind", "name", "label", "full_name", "limits", "summary", "device", "temperature"}
OWN_MOVE_KEYS = {"ply", "by", "uci", "san", "captured"}
OPP_MOVE_KEYS = {"ply", "by", "lost"}


def assert_no_leak(st, session: GameSession):
    """An in-game response holds exactly the human's own view: the
    observation of that ply, the human's own moves, nothing else."""
    assert st["status"] in ("your_turn", "thinking"), st["status"]
    assert set(st) == TOP_KEYS, set(st) ^ TOP_KEYS
    assert st["result"] is None and st["reveal"] is None
    assert set(st["opponent"]) <= OPPONENT_KEYS
    human = fc.WHITE if st["you"] == "white" else fc.BLACK
    obs = session._human_obs[st["ply"]]  # the human's observation of that ply
    assert obs.ply == st["ply"] and obs.observer == human
    view = st["view"]
    assert set(view) == VIEW_KEYS
    visible = set(view["visible"])
    assert visible == set(obs.visible_squares())
    assert view["own"] == obs.own_pieces()
    assert view["enemy"] == obs.visible_enemy_pieces()
    # no enemy piece on a square the human cannot see
    assert set(view["enemy"]) <= visible
    enemy_letters = str.islower if human == fc.WHITE else str.isupper
    assert all(enemy_letters(p) for p in view["enemy"].values())
    if st["status"] == "your_turn":
        assert sorted(view["legal_moves"]) == sorted(obs.legal_moves())
    else:
        assert view["legal_moves"] == []
    # no opponent move: opponent plies carry only "?" + the human's own losses
    true_moves = session._game.moves()
    assert len(st["moves"]) == st["ply"]
    for i, e in enumerate(st["moves"]):
        assert e["ply"] == i
        mover = i % 2 == (0 if human == fc.WHITE else 1)
        if mover:
            assert e["by"] == "you" and set(e) <= OWN_MOVE_KEYS
            assert e["uci"] == true_moves[i]
        else:
            assert e["by"] == "opponent" and set(e) <= OPP_MOVE_KEYS, e
            for lost in e.get("lost", []):
                assert set(lost) == {"square", "piece"}
                assert not enemy_letters(lost["piece"])
    own_moves = [e["uci"] for e in st["moves"] if e["by"] == "you"]
    assert st["last_own_move"] == (own_moves[-1] if own_moves else None)
    assert all(not enemy_letters(p) for p in st["lost"])
    assert all(enemy_letters(p) for p in st["captured"])
    # and nothing else that could carry a move string or a board
    raw = json.dumps(st)
    for forbidden in ('"fen"', '"board"', '"hidden"', '"belief_size"', '"value"', '"notes"'):
        assert forbidden not in raw


# --------------------------------------------------------------------------
# bindings used by the GUI
# --------------------------------------------------------------------------


def test_engine_info_follows_the_registry():
    names = fc.engine_names()
    info = fc.engine_info()
    assert [e["name"] for e in info] == names
    for e in info:
        assert e["id"] and e["summary"]
        for p in e["params"]:
            assert set(p) == {"key", "default", "help"}
            # every listed parameter is accepted back as a spec
            fc.Engine(f"{e['name']}:{p['key']}={p['default']}")
    assert not any("oracle" in n for n in names)
    assert [e["name"] for e in engine_catalog()] == names


def test_engine_catalog_falls_back_to_help_text(monkeypatch):
    monkeypatch.delattr(fc, "engine_info")
    cat = engine_catalog()
    assert [e["name"] for e in cat] == fc.engine_names()
    greedy = next(e for e in cat if e["name"] == "greedy")
    assert greedy["id"] == "E1" and any(p["key"] == "temp" for p in greedy["params"])


def test_engine_limits_and_spec_validation():
    e = fc.Engine("greedy", seed=3, nodes=100, depth=2, time_ms=50)
    assert e.limits == {"nodes": 100, "depth": 2, "time_ms": 50}
    assert engine_spec("greedy", " temp=0.3, mix=0.1 ") == "greedy:temp=0.3,mix=0.1"
    with pytest.raises(ValueError):
        engine_spec("greedy", "temp=0.3;rm -rf")


def test_belief_binding_consumes_only_own_observations():
    g = fc.Game()
    b = fc.Belief(fc.WHITE, max_states=10_000)
    with pytest.raises(TypeError):
        b.update(g)
    with pytest.raises(TypeError):
        b.update({"visible": []})
    with pytest.raises(ValueError):
        b.update(g.observation(fc.BLACK))
    b.update(g.observation(fc.WHITE))
    for uci in ("e2e4", "e7e5", "g1f3"):
        g.push(uci)
        b.update(g.observation(fc.WHITE))
    m = b.marginals()
    assert m.shape == (7, 8, 8) and m.dtype == np.float32
    own = g.observation(fc.WHITE).planes()[:6].sum(0)  # same orientation
    np.testing.assert_allclose(m.sum(0) + own, 1.0, atol=1e-5)
    assert len(b) >= 1 and b.status == "exact" and b.ply == 3


def _streams(white, black):
    g = fc.Game()
    obs = [g.observation(fc.WHITE)]
    for w, bl in zip(white, black):
        g.push(w)
        obs.append(g.observation(fc.WHITE))
        g.push(bl)
        obs.append(g.observation(fc.WHITE))
    return obs


WHITE_MOVES = ["a2a3", "b2b3", "a3a4"]


def test_belief_is_a_function_of_the_observation_stream():
    a = _streams(WHITE_MOVES, ["h7h6", "g7g6", "a7a6"])
    b = _streams(WHITE_MOVES, ["h7h5", "g7g5", "a7a6"])
    assert all(x.same_info(y) for x, y in zip(a, b))  # identical for White
    ba, bb = fc.Belief(fc.WHITE), fc.Belief(fc.WHITE)
    for x, y in zip(a, b):
        ba.update(x)
        bb.update(y)
        np.testing.assert_array_equal(ba.marginals(), bb.marginals())


# --------------------------------------------------------------------------
# HTTP API
# --------------------------------------------------------------------------


def test_catalog_and_page(client, server):
    cat = client.ok("/api/catalog")
    assert [e["name"] for e in cat["engines"]] == fc.engine_names()
    assert cat["belief_available"] is True
    if _has_torch() and CHECKPOINT.exists():
        nets = {n["name"]: n for n in cat["networks"]}
        assert "starter-imitation-6x64" in nets and "ResNet" in nets["starter-imitation-6x64"]["summary"]
    # the page is self-contained and locked down
    conn = http.client.HTTPConnection("127.0.0.1", server.port)
    conn.request("GET", "/")
    r = conn.getresponse()
    html = r.read().decode()
    assert r.status == 200 and "default-src 'none'" in r.getheader("Content-Security-Policy")
    assert "Fog of War Chess" in html
    for bad in ("<script src", "<link rel=\"stylesheet\"", "https://", "@import", "cdn"):
        assert bad not in html
    assert set(__import__("re").findall(r"https?://[^\s\"'<>)]+", html)) <= {"http://www.w3.org/2000/svg"}


def test_api_requires_token_and_local_host(client):
    status, _ = client.call("/api/catalog", token=False)
    assert status == 403
    status, _ = client.call("/api/catalog", host="evil.example:80")
    assert status == 403
    status, _ = client.call("/api/nope")
    assert status == 404


@pytest.mark.parametrize("name", fc.engine_names())
@pytest.mark.parametrize("color", ["white", "black"])
def test_new_game_against_every_engine(client, server, name, color):
    st = client.wait_turn(client.new({"kind": "engine", "name": name}, color))
    assert st["you"] == color and st["status"] == "your_turn"
    assert st["opponent"]["kind"] == "engine" and st["opponent"]["name"] == name
    assert_no_leak(st, server.session)
    for _ in range(3):
        st = client.ok("/api/move", {"session": st["session"], "uci": st["view"]["legal_moves"][0]})
        if st["status"] == "over":
            break
        assert_no_leak(st, server.session)
        st = client.wait_turn(st)
        if st["status"] == "over":
            break
        assert_no_leak(st, server.session)
    assert len(st["moves"]) == st["ply"]


def test_engine_parameters_and_limits(client):
    st = client.new({"kind": "engine", "name": "greedy", "params": "temp=0.5", "nodes": "1000", "depth": "", "time_ms": 200})
    assert st["opponent"]["label"] == "greedy:temp=0.5"
    assert st["opponent"]["limits"] == {"nodes": 1000, "time_ms": 200}
    status, err = client.call("/api/new", {"opponent": {"kind": "engine", "name": "greedy", "params": "nosuch=1"}})
    assert status == 400 and "nosuch" in err["error"]
    status, err = client.call("/api/new", {"opponent": {"kind": "engine", "name": "oracle-greedy"}})
    assert status == 400
    status, err = client.call("/api/new", {"opponent": {"kind": "engine", "name": "greedy", "depth": "x"}})
    assert status == 400
    status, err = client.call("/api/new", {"opponent": {"kind": "engine", "name": "greedy"}, "color": "green"})
    assert status == 400


def test_illegal_and_untimely_moves(client, server):
    st = client.wait_turn(client.new({"kind": "engine", "name": "random"}, "white"))
    sid = st["session"]
    for bad in ("e2e5", "e7e5", "e1e2", "zz", "e2e4q", ""):
        status, err = client.call("/api/move", {"session": sid, "uci": bad})
        assert status == 400, bad
    status, _ = client.call("/api/move", {"session": sid})
    assert status == 400
    status, _ = client.call("/api/move", {"session": "0000", "uci": "e2e4"})
    assert status == 409
    # while the opponent thinks, the human may not move
    st = client.new({"kind": "gated"}, "black")
    assert st["status"] == "thinking"
    status, err = client.call("/api/move", {"session": st["session"], "uci": "e7e5"})
    assert status == 400 and "not your turn" in err["error"]
    server.session.opponent.go.set()
    st = client.wait_turn(st)
    assert st["status"] == "your_turn"


def test_full_game_vs_random_through_the_api(client, server):
    rng = random.Random(7)
    st = client.wait_turn(client.new({"kind": "engine", "name": "random"}, "random"))
    session = server.session
    responses = 0
    while st["status"] != "over":
        assert_no_leak(st, session)
        legal = st["view"]["legal_moves"]
        kings = [u for u in legal if st["view"]["enemy"].get(u[2:4], "").lower() == "k"]
        caps = [u for u in legal if u[2:4] in st["view"]["enemy"]]
        uci = kings[0] if kings else (rng.choice(caps) if caps and rng.random() < 0.7 else rng.choice(legal))
        st = client.ok("/api/move", {"session": st["session"], "uci": uci})
        responses += 1
        if st["status"] != "over":
            assert_no_leak(st, session)
            st = client.wait_turn(st)
        assert responses < 2000
    # the fog lifts
    res, rev = st["result"], st["reveal"]
    assert res["outcome"] in ("win", "loss", "draw") and res["reason"]
    game = session._game
    assert rev["board"] == game.board()
    assert [m["uci"] for m in rev["moves"]] == game.moves()
    assert all(m["san"] for m in rev["moves"])
    # replay: true board and the human's view for every ply
    rp = client.ok(f"/api/replay?session={st['session']}")
    assert len(rp["plies"]) == game.ply + 1
    replay_game = fc.Game()
    human = fc.WHITE if st["you"] == "white" else fc.BLACK
    for i, p in enumerate(rp["plies"]):
        if i:
            replay_game.push(p["move"]["uci"])
        assert p["board"] == replay_game.board()
        obs = replay_game.observation(human)
        assert p["view"] == {"visible": obs.visible_squares(), "own": obs.own_pieces(), "enemy": obs.visible_enemy_pieces()}
    # no more moves, no belief
    status, _ = client.call("/api/move", {"session": st["session"], "uci": "e2e4"})
    assert status == 400
    status, _ = client.call(f"/api/belief?session={st['session']}")
    assert status == 409


def test_responses_depend_only_on_the_humans_observations(client, server):
    """Two games whose hidden opponent moves differ but look identical to the
    human produce identical responses (up to session id / version)."""
    a = _streams(WHITE_MOVES, ["h7h6", "g7g6", "a7a6"])
    b = _streams(WHITE_MOVES, ["h7h5", "g7g5", "a7a6"])
    assert all(x.same_info(y) for x, y in zip(a, b))

    def play(kind):
        out = []
        st = client.wait_turn(client.new({"kind": kind}, "white"))
        out.append(st)
        for w in WHITE_MOVES:
            st = client.ok("/api/move", {"session": st["session"], "uci": w})
            out.append(st)
            st = client.wait_turn(st)
            out.append(st)
        assert len(server.session.opponent.seen) == 2 * len(WHITE_MOVES) + 1  # every observation, in order
        assert [o.ply for o in server.session.opponent.seen] == list(range(2 * len(WHITE_MOVES) + 1))
        belief = client.ok(f"/api/belief?session={st['session']}")
        moves = server.session._game.moves()
        return out, belief, moves

    def norm(st):
        st = dict(st)
        st.pop("session")
        st.pop("version")
        st["opponent"] = None
        return st

    ra, ba, ma = play("scripted-a")
    rb, bb, mb = play("scripted-b")
    assert ma != mb  # different hidden moves ...
    assert [norm(x) for x in ra] == [norm(x) for x in rb]  # ... same responses
    ba.pop("session"), bb.pop("session")
    assert ba == bb


def test_resign_reveals_and_replay_only_after_game_over(client, server):
    st = client.wait_turn(client.new({"kind": "engine", "name": "guardian"}, "white"))
    status, err = client.call(f"/api/replay?session={st['session']}")
    assert status == 409
    st = client.ok("/api/move", {"session": st["session"], "uci": "e2e4"})
    st = client.wait_turn(st)
    st = client.ok("/api/resign", {"session": st["session"]})
    assert st["status"] == "over"
    assert st["result"]["outcome"] == "loss" and st["result"]["reason"] == "resignation"
    assert st["result"]["result"] == "0-1"
    assert len(st["reveal"]["moves"]) == 2 and st["reveal"]["moves"][1]["by"] == "opponent"
    rp = client.ok(f"/api/replay?session={st['session']}")
    assert len(rp["plies"]) == 3
    # a new game replaces the old one
    st2 = client.new({"kind": "engine", "name": "random"})
    status, _ = client.call("/api/resign", {"session": st["session"]})
    assert status == 409
    assert client.ok(f"/api/state?session={st['session']}")["session"] == st2["session"]


def test_opponent_crash_aborts_the_game(client, server):
    st = client.wait_turn(client.new({"kind": "crash"}, "black"))
    assert st["status"] == "over" and st["result"]["outcome"] == "aborted"
    assert "boom" in st["result"]["detail"]


def test_belief_endpoint(client, server):
    st = client.wait_turn(client.new({"kind": "engine", "name": "greedy"}, "black"))
    b = client.ok(f"/api/belief?session={st['session']}")
    assert b["ply"] == st["ply"] and b["positions"] >= 1
    every = {f + r for f in "abcdefgh" for r in "12345678"}
    assert set(b["squares"]) == every - set(server.session._human_obs[b["ply"]].visible_squares())
    for sq, v in b["squares"].items():
        assert 0.0 <= v["p"] <= 1.0 and v["piece"].isupper()  # White's pieces, seen by Black
    # the session's tracker saw exactly the human's observations
    assert server.session._belief_fed == len(server.session._human_obs)


def test_fen_start_promotion_and_castling(client, server):
    fen = "4k3/6P1/8/8/8/8/8/4K2R w K - 0 1"
    st = client.wait_turn(client.new({"kind": "engine", "name": "random"}, "white", fen=fen))
    assert {"g7g8q", "g7g8n", "e1g1"} <= set(st["view"]["legal_moves"])
    st = client.ok("/api/move", {"session": st["session"], "uci": "g7g8n"})
    assert st["moves"][0]["san"] == "g8=N"
    status, _ = client.call("/api/new", {"opponent": {"kind": "engine", "name": "random"}, "fen": "garbage"})
    assert status == 400


def test_prefs_roundtrip(client, tmp_path):
    client.ok("/api/prefs", {"theme": "dark", "opponent": "engine:scout", "junk": 1})
    prefs = client.ok("/api/prefs")
    assert prefs == {"theme": "dark", "opponent": "engine:scout"}
    assert client.ok("/api/catalog")["prefs"]["theme"] == "dark"


@pytest.mark.skipif(not (_has_torch() and SHIPPED), reason="needs torch and a network in models/*/best.pt")
@pytest.mark.parametrize("name", [p.parent.name for p in SHIPPED] or ["none"])
def test_network_opponent(client, server, name):
    """Every shipped network (whatever its feature version: NNAgent builds
    the matching encoder from the checkpoint) plays through the API."""
    cat = client.ok("/api/catalog")
    net = next(n for n in cat["networks"] if n["name"] == name)
    assert "features v" in net["summary"] or "token format v" in net["summary"]
    st = client.wait_turn(client.new({"kind": "nn", "id": net["id"], "temperature": 0}, "black"))
    assert st["opponent"]["kind"] == "nn" and st["opponent"]["device"] in ("cpu", "mps", "cuda")
    rng = random.Random(1)
    while st["status"] != "over" and st["ply"] < 80:
        assert_no_leak(st, server.session)
        st = client.ok("/api/move", {"session": st["session"], "uci": rng.choice(st["view"]["legal_moves"])})
        st = client.wait_turn(st)
    assert st["ply"] >= 10
    status, err = client.call("/api/new", {"opponent": {"kind": "nn", "id": "nope"}})
    assert status == 400


# --------------------------------------------------------------------------
# model discovery, paths, notation
# --------------------------------------------------------------------------


def test_model_discovery(tmp_path):
    models = tmp_path / "models"
    (models / "netA").mkdir(parents=True)
    (models / "netA" / "best.pt").write_bytes(b"A" * 100)
    (models / "netA" / "last.pt").write_bytes(b"L" * 100)
    (models / "netA" / "summary.json").write_text(json.dumps({
        "header": {"params": 1020499, "model_config": {"blocks": 6, "channels": 64}, "specs": ["guardian", "greedy"]},
        "summary": {"final": {"policy_top1": 0.81}},
    }))
    (models / "loose.pt").write_bytes(b"B" * 50)
    (models / "named").mkdir()
    (models / "named" / "model.pt").write_bytes(b"C" * 10)
    (models / "named" / "model.json").write_text(json.dumps({"name": "My net", "description": "hand-made"}))
    checkout = tmp_path / "checkout"
    (checkout / "runs" / "train" / "netA").mkdir(parents=True)
    shutil.copy(models / "netA" / "best.pt", checkout / "runs" / "train" / "netA" / "best.pt")  # duplicate
    (checkout / "runs" / "train" / "netB").mkdir(parents=True)
    (checkout / "runs" / "train" / "netB" / "best.pt").write_bytes(b"D" * 10)
    found = discover_models([models], checkout)
    names = [m.name for m in found]
    assert names == ["loose", "My net", "netA", "netB"]
    a = found[2]
    assert a.summary.startswith("6×64 ResNet · 1.02M params · imitates guardian, greedy")
    assert a.details["policy_top1"] == 0.81 and a.source == "models"
    assert found[1].summary.startswith("hand-made")
    assert found[3].source == "checkout"
    assert len({m.id for m in found}) == 4
    s, _ = describe_checkpoint(models / "loose.pt")
    assert "MB" in s


def test_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("FOGCHESS_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.delenv("FOGCHESS_MODELS", raising=False)
    assert paths.data_dir() == tmp_path / "d"
    assert paths.models_dir() == tmp_path / "d" / "models"
    monkeypatch.setenv("FOGCHESS_MODELS", str(tmp_path / "m"))
    assert paths.models_dir() == tmp_path / "m"
    assert paths.models_dir(str(tmp_path / "x")) == tmp_path / "x"
    assert paths.find_repo_root() == REPO
    monkeypatch.delenv("FOGCHESS_DATA_DIR")
    if sys.platform == "darwin":
        assert paths.data_dir().parts[-3:] == ("Library", "Application Support", "FogOfWarChess")
    else:
        assert paths.data_dir().name == "fogofwarchess"


def test_san():
    g = fc.Game("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    legal, board = g.legal_moves(), g.board()
    assert san("e1g1", "K", False, legal, board.get) == "O-O"
    assert san("e1c1", "K", False, legal, board.get) == "O-O-O"
    assert san("a1a8", "R", False, legal, board.get) == "Ra8"
    assert san("a1d1", "R", False, legal, board.get) == "Rd1"  # the king blocks the h1 rook
    g = fc.Game("4k3/8/8/8/8/8/4K3/R6R w - - 0 1")
    assert san("a1d1", "R", False, g.legal_moves(), g.board().get) == "Rad1"
    g = fc.Game("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1")  # rooks on a1 and a3
    assert san("a1a2", "R", False, g.legal_moves(), g.board().get) == "R1a2"
    assert san("a1b1", "R", False, g.legal_moves(), g.board().get) == "Rb1"
    assert san("e7e8q", "P", False, [], {}.get) == "e8=Q"
    assert san("d5e6", "P", True, [], {}.get) == "dxe6"


def test_cli_help():
    out = subprocess.run([sys.executable, "-m", "fogchess.play", "--help"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0
    for flag in ("--browser", "--port", "--models", "--no-open"):
        assert flag in out.stdout


# --------------------------------------------------------------------------
# updates: /api/update* (fogchess.play.updater; git + fake installer from conftest)
# --------------------------------------------------------------------------


@pytest.fixture
def update_server(tmp_path, update_world, monkeypatch):
    """A server whose UpdateManager follows update_world's origin/stable."""
    from fogchess.play.updater import UpdateManager

    monkeypatch.setenv("FOGCHESS_DATA_DIR", str(tmp_path / "data"))
    extra = {"gated": lambda seed: (GatedOpponent(), "gated")}
    catalog = Catalog(models_dir=tmp_path / "models", repo_root=None, extra=extra)
    srv = PlayServer(catalog, min_think=0, prefs_file=tmp_path / "data" / "prefs.json")
    srv.updates = UpdateManager(
        update_world.updater(), prefs=srv.load_prefs, game_active=srv.game_active, restart=srv.restart, restart_delay=0.2
    )
    srv.start()
    yield srv, update_world
    srv.close()


def wait_update(client, pred, timeout=30.0):
    """Long-polls /api/update until pred(status)."""
    st = client.ok("/api/update")
    deadline = time.monotonic() + timeout
    while not pred(st):
        assert time.monotonic() < deadline, st
        st = client.ok(f"/api/update?since={st['version']}")
    return st


def test_update_api_without_updater(client):
    st = client.ok("/api/update")
    assert st["available"] is False and st["state"] == "unavailable" and st["boot"]
    for path in ("/api/update/check", "/api/update/install"):
        status, err = client.call(path, {})
        assert status == 409 and "not set up" in err["error"]
    status, _ = client.call("/api/update", token=False)
    assert status == 403


def test_update_check_install_and_restart(update_server):
    srv, w = update_server
    c = Client(srv)
    st = c.ok("/api/update")
    assert st["available"] is True and st["state"] == "idle" and st["channel"] == "stable" and st["auto"] is True
    new = w.push(message="Sharper engine")
    st = c.ok("/api/update/check", {})
    st = wait_update(c, lambda s: not s["busy"] and s["state"] != "checking")
    assert st["state"] == "available" and st["check"]["behind"] == 1
    assert st["check"]["commits"][0]["subject"] == "Sharper engine"
    assert st["check"]["remote_short"] == new[:7] and st["check"]["local_short"] == w.head()[:7]
    boot = st["boot"]
    c.ok("/api/update/install", {})
    st = wait_update(c, lambda s: s["state"] == "restarting")
    assert "installed" in st["detail"]
    assert srv.quit_event.wait(10) and srv.exit_code == 75  # the launcher starts it again
    assert w.head() == new and len(w.calls()) == 1
    # the restarted app reuses port and token (an open browser tab reconnects)
    handoff = json.loads((srv.prefs_file.with_name("restart.json")).read_text())
    assert handoff["port"] == srv.port and handoff["token"] == srv.token and boot == srv.boot


def test_update_waits_for_the_game_in_progress(update_server):
    srv, w = update_server
    c = Client(srv)
    w.push()
    st = c.new({"kind": "gated"}, "black")  # the opponent thinks until released: game in progress
    assert st["status"] == "thinking" and srv.game_active()
    c.ok("/api/update/install", {})
    st = wait_update(c, lambda s: not s["busy"] and s["state"] not in ("idle", "checking", "updating"))
    assert st["state"] == "installed" and st["game_active"] is True
    time.sleep(0.4)
    assert not srv.quit_event.is_set() and srv.exit_code == 0
    assert c.ok("/api/update/restart", {}) == {"ok": True}
    assert srv.quit_event.wait(10) and srv.exit_code == 75


def test_update_failure_is_reported(update_server):
    srv, w = update_server
    c = Client(srv)
    w.push()
    w.fail_next()
    c.ok("/api/update/install", {})
    st = wait_update(c, lambda s: s["state"] == "failed")
    assert "see the log" in st["message"] and "keeps working" in st["detail"] and st["log"] in st["detail"]
    assert st["failed"]["commit"] == w.head("origin/stable")
    assert not srv.quit_event.is_set() and srv.exit_code == 0
    # A check now shows the failure again (with a retry button in the page).
    c.ok("/api/update/check", {})
    st = wait_update(c, lambda s: not s["busy"] and s["state"] != "checking")
    assert st["state"] == "failed"


def test_update_prefs(update_server):
    srv, _ = update_server
    c = Client(srv)
    v = c.ok("/api/update")["version"]
    c.ok("/api/prefs", {"auto_update": False})
    st = c.ok(f"/api/update?since={v}")  # the change wakes the long poll
    assert st["auto"] is False and st["version"] > v
    status, err = c.call("/api/prefs", {"auto_update": "no"})
    assert status == 400
    status, err = c.call("/api/prefs", {"update_channel": "--evil"})
    assert status == 400
    c.ok("/api/prefs", {"update_channel": "main"})
    assert c.ok("/api/update")["channel"] == "main"
    status, _ = c.call("/api/update?since=x")
    assert status == 400
