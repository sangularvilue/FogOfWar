"""Targeted rule tests for the FoW Python reference (DESIGN.md sections 1-3).

Run: python3 -m pytest -q tools/reference/test_fow_ref.py
"""

from __future__ import annotations

import json
import os
import random
import sys

import chess
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_dump  # noqa: E402
import fow_ref as R  # noqa: E402
import gen_dump  # noqa: E402

W, B = chess.WHITE, chess.BLACK


def board(fen):
    return R.parse_fen(fen)


def vis_names(fen, color):
    return {chess.square_name(s) for s in R.visible(board(fen), color)}


def play(fen, moves, **kw):
    g = R.RefGame(fen, **kw)
    for m in moves:
        g.push(m)
    return g


# ---------------------------------------------------------------------------
# Castling
# ---------------------------------------------------------------------------

def test_castling_through_attacked_square_allowed():
    fen = "4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1"  # f1 attacked by the f8 rook
    assert "e1g1" in R.legal_moves(board(fen))
    # python-chess (standard chess) forbids it -- we deliberately differ
    assert chess.Move.from_uci("e1g1") not in chess.Board(fen).legal_moves
    fen = "2r1k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"  # c1 (destination) attacked
    assert "e1c1" in R.legal_moves(board(fen))


def test_castling_out_of_and_into_check_allowed():
    fen = "4r1k1/8/8/8/8/8/8/R3K2R w KQ - 0 1"  # king on e1 attacked
    lm = R.legal_moves(board(fen))
    assert "e1g1" in lm and "e1c1" in lm
    fen = "4k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1"  # g1 attacked
    assert "e1g1" in R.legal_moves(board(fen))


def test_castling_blocked_by_piece_on_b1():
    assert "e1c1" not in R.legal_moves(board("4k3/8/8/8/8/8/8/RN2K3 w Q - 0 1"))  # own knight
    assert "e1c1" not in R.legal_moves(board("4k3/8/8/8/8/8/8/Rn2K3 w Q - 0 1"))  # enemy knight
    # b1 merely attacked (bishop c2 hits b1 and d1): castling allowed
    assert "e1c1" in R.legal_moves(board("4k3/8/8/8/8/8/2b5/R3K3 w Q - 0 1"))
    # black side, b8 occupied
    assert "e8c8" not in R.legal_moves(board("rn2k3/8/8/8/8/8/8/4K3 b q - 0 1"))
    assert "e8c8" in R.legal_moves(board("r3k3/8/8/8/8/8/8/4K3 b q - 0 1"))


def test_castling_right_lost_when_rook_captured_on_home_square():
    g = play("4k3/8/8/8/8/8/6b1/R3K2R b KQ - 0 1", ["g2h1"])
    assert g.fen().split()[2] == "Q"
    obs = g.observation(W)
    assert obs["own_castling"] == [False, True]
    assert obs["castle_legal"] == [False, True]
    assert "e1g1" not in g.legal_moves()


def test_castling_right_lost_when_king_or_rook_moves():
    g = play("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["h1h2", "e8d8", "h2h1", "d8e8"])
    assert g.fen().split()[2] == "Q"  # rook came back: right stays lost; black king moved
    assert "e1g1" not in g.legal_moves()
    g = play("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1e2", "a8b8", "e2e1"])
    assert g.fen().split()[2] == "k"


def test_castling_execution_and_waiter_visibility():
    g = play("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ["e1g1"])
    assert g.board.piece_at(chess.G1) == chess.Piece(chess.KING, W)
    assert g.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, W)
    assert g.board.piece_at(chess.H1) is None
    assert g.fen() == "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1"
    g.push("e8c8")
    assert g.fen() == "2kr3r/8/8/8/8/8/8/R4RK1 w - - 2 2"
    # castle_legal and castling destinations are as-if-to-move for the waiter
    b = board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    obs_b = R.observation(b, B)
    assert obs_b["castle_legal"] == [True, True]
    assert {"g8", "c8"} <= set(obs_b["visible"])


# ---------------------------------------------------------------------------
# En passant
# ---------------------------------------------------------------------------

EP_START = "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1"


def test_ep_only_immediately_after_double_push():
    g = play(EP_START, ["e2e4"])
    assert g.fen() == "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"
    assert "d4e3" in g.legal_moves()
    assert g.observation(B)["ep"] == "e3"
    g.push("e8d8")
    g.push("e1d1")
    assert "d4e3" not in g.legal_moves()
    assert g.observation(B)["ep"] is None
    assert "e3" not in g.observation(B)["visible"]
    # the capture itself removes the pawn behind the ep square
    g2 = play(EP_START, ["e2e4", "d4e3"])
    assert g2.board.piece_at(chess.E4) is None
    assert g2.board.piece_at(chess.E3) == chess.Piece(chess.PAWN, B)


def test_ep_destination_visible_only_to_side_to_move():
    b = board("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1")
    assert "e3" in vis_names(b.fen(), B)
    assert R.observation(b, W)["ep"] is None  # the side that just moved has no e.p. right
    # Same placement and raw ep square, but black is not to move: black's
    # as-if-to-move moves exclude e.p., so neither e3 nor e4 is visible to it.
    b2 = board("4k3/8/8/8/3pP3/8/8/4K3 w - e3 0 1")
    assert "e3" not in vis_names(b2.fen(), B)
    assert "e4" not in vis_names(b2.fen(), B)
    assert "d4e3" not in R.moves_for(b2, B)
    assert R.observation(b2, B)["ep"] is None


def test_ep_victim_pawn_visible_to_side_to_move():
    """DESIGN.md section 2 extra rule: when c is to move and has an e.p.
    capture, the square of the enemy pawn capturable e.p. is visible too."""
    b = board("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1")
    obs = R.observation(b, B)
    assert "e4" in obs["visible"]
    assert obs["pieces"]["e4"] == "P"
    # it is visible only through the extra rule (no black move lands on e4)
    assert all(m[2:4] != "e4" for m in R.legal_moves(b))
    # not for the waiter
    assert "d4" not in R.observation(b, W)["visible"]
    # not when the raw ep square exists but nobody can capture
    b3 = board("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1")
    assert "e4" not in vis_names(b3.fen(), B)
    # white capturing e.p. sees the black pawn on d5, from either side
    b4 = board("4k3/8/8/2PpP3/8/8/8/4K3 w - d6 0 1")
    obs4 = R.observation(b4, W)
    assert obs4["ep"] == "d6"
    assert obs4["pieces"]["d5"] == "p"
    assert {"c5d6", "e5d6"} <= set(R.legal_moves(b4))


def test_fen_ep_written_after_every_double_push():
    g = play(R.STARTING_FEN, ["e2e4"])
    assert g.fen() == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    assert g.observation(B)["ep"] is None  # but nobody can capture
    g.push("g8f6")
    assert g.fen().split()[3] == "-"


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------

def test_pawn_blocked_by_enemy_does_not_see_it():
    fen = "4k3/8/8/8/8/4p3/4P3/4K3 w - - 0 1"
    assert "e3" not in vis_names(fen, W)
    assert "e2" not in vis_names(fen.replace(" w ", " b "), B)
    # double-push square not visible either when the first square is blocked
    assert "e4" not in vis_names(fen, W)


def test_empty_pawn_diagonal_not_visible_but_enemy_on_diagonal_is():
    fen = "4k3/8/8/8/8/8/4P3/7K w - - 0 1"
    v = vis_names(fen, W)
    assert "d3" not in v and "f3" not in v
    assert {"e3", "e4"} <= v
    v = vis_names("4k3/8/8/8/8/3n4/4P3/7K w - - 0 1", W)
    assert "d3" in v and "f3" not in v


def test_slider_sees_first_enemy_and_stops():
    fen = "4k3/8/8/p7/8/8/8/R2N2K1 w - - 0 1"
    v = vis_names(fen, W)
    assert {"a2", "a3", "a4", "a5"} <= v
    assert "a6" not in v
    assert {"b1", "c1", "d1"} <= v
    assert "e1" not in v  # ray stops at the own knight on d1
    obs = R.observation(board(fen), W)
    assert obs["pieces"]["a5"] == "p"
    assert "e8" not in obs["pieces"]


def test_knight_and_king_visibility():
    v = vis_names("4k3/8/8/8/8/2P5/8/1N5K w - - 0 1", W)
    assert {"a3", "d2"} <= v  # knight targets not occupied by own pieces
    assert {"g1", "g2", "h2"} <= v


def test_observation_start_position():
    obs = R.observation(board(R.STARTING_FEN), W)
    assert len(obs["visible"]) == 32  # ranks 1-4
    assert set(obs["pieces"]) == {chess.square_name(s) for s in range(16)}
    assert obs["own_castling"] == [True, True]
    assert obs["castle_legal"] == [False, False]
    assert obs["ep"] is None
    assert R.observation(board(R.STARTING_FEN), B)["visible"] == sorted(
        chess.square_name(s) for s in range(32, 64))


# ---------------------------------------------------------------------------
# Game end and draws
# ---------------------------------------------------------------------------

def test_king_capture_ends_game():
    g = R.RefGame("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1")
    assert g.push("e1e8") == {"winner": "w"}
    with pytest.raises(R.GameOver):
        g.push("g1g2")
    g = R.RefGame("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1")
    assert g.push("e8e7") is None
    g = R.RefGame("4k3/8/8/8/8/8/3q4/4K3 b - - 0 1")
    assert g.push("d2e1") == {"winner": "b"}


def test_king_capture_beats_max_plies():
    g = R.RefGame("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1", max_plies=1)
    assert g.push("e1e8") == {"winner": "w"}


def test_illegal_move_rejected():
    g = R.RefGame()
    with pytest.raises(R.IllegalMove):
        g.push("e2e5")


def test_fifty_move_draw():
    g = R.RefGame("4k3/8/8/8/8/8/8/R3K3 w - - 98 60")
    assert g.push("a1a2") is None
    assert g.push("e8d8") == {"draw": "FiftyMove"}
    # a pawn move resets the clock
    g = R.RefGame("4k3/p7/8/8/8/8/8/R3K3 w - - 98 60")
    g.push("a1b1")
    assert g.push("a7a6") is None
    assert g.board.halfmove_clock == 0


def test_threefold_repetition_draw():
    cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]
    g = R.RefGame()
    for m in cycle:
        assert g.push(m) is None  # start position now seen twice
    for m in cycle[:3]:
        assert g.push(m) is None
    assert g.push(cycle[3]) == {"draw": "Repetition"}
    assert g.ply == 8


def test_repetition_key_ep_only_if_capturable():
    # After e2e4 + two king-shuffle cycles, the placement right after e2e4
    # (black to move) has occurred three times (plies 1, 5, 9); every other
    # position only twice.
    cycle = ["e8d8", "e1d1", "d8e8", "d1e1"]
    # e.p. capturable after e2e4 (black pawn on d4): ply 1 has a different key
    g = play(EP_START, ["e2e4"] + cycle * 2)
    assert g.outcome is None
    assert g.rep_counts[R.rep_key(g.board)] == 2
    # not capturable (no black pawn next to e4): the raw ep square is ignored
    g = play("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", ["e2e4"] + cycle + cycle[:-1])
    assert g.outcome is None
    assert g.push(cycle[-1]) == {"draw": "Repetition"}
    assert g.ply == 9


def test_draw_precedence_fifty_before_repetition():
    fen = "4k1n1/8/8/8/8/8/8/4K1N1 w - - 92 70"
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    g = play(fen, moves)
    assert g.draw_reasons == ["FiftyMove", "Repetition"]
    assert g.outcome == {"draw": "FiftyMove"}
    g = play(fen, moves, draw_precedence=("Repetition", "FiftyMove", "NoLegalMoves", "MaxPlies"))
    assert g.outcome == {"draw": "Repetition"}


def test_no_legal_moves_draw():
    fen = "3Bb1bk/3prppp/3Nprpq/4Pbrb/3PpNpN/4P1B1/8/K7 w - - 0 1"
    assert R.legal_moves(board(fen.replace(" w ", " b "))) == []
    g = R.RefGame(fen)
    assert g.push("a1a2") == {"draw": "NoLegalMoves"}


def test_max_plies():
    g = R.RefGame(max_plies=2)
    g.push("e2e4")
    assert g.push("e7e5") == {"draw": "MaxPlies"}


# ---------------------------------------------------------------------------
# Perft (cross-check values; king-capture positions are terminal leaves)
# ---------------------------------------------------------------------------

PERFT_START = {1: 20, 2: 400, 3: 8902, 4: 197742}       # standard: 20, 400, 8902, 197281
PERFT_KIWIPETE = {1: 48, 2: 2049, 3: 98903}              # standard: 48, 2039, 97862
# Deeper values (not run by default; same conventions): startpos depth 5 =
# 4897256 (standard 4865609), Kiwipete depth 4 = 4206152 (standard 4085603).
PERFT_DEEP = {(R.STARTING_FEN, 5): 4897256, (R.KIWIPETE_FEN, 4): 4206152}


@pytest.mark.skipif(not os.environ.get("FOW_DEEP_PERFT"), reason="set FOW_DEEP_PERFT=1 to run")
@pytest.mark.parametrize("fen,depth", sorted(PERFT_DEEP))
def test_perft_deep(fen, depth):
    assert R.perft(board(fen), depth) == PERFT_DEEP[(fen, depth)]


@pytest.mark.parametrize("depth", sorted(PERFT_START))
def test_perft_start(depth):
    assert R.perft(board(R.STARTING_FEN), depth) == PERFT_START[depth]


@pytest.mark.parametrize("depth", sorted(PERFT_KIWIPETE))
def test_perft_kiwipete(depth):
    assert R.perft(board(R.KIWIPETE_FEN), depth) == PERFT_KIWIPETE[depth]


# ---------------------------------------------------------------------------
# DESIGN.md section 3 invariant: legal moves are a function of the observation
# ---------------------------------------------------------------------------

def _random_game_positions(rng, n_games=60):
    out = []
    for gid in range(n_games):
        fen = rng.choice([f for _, f in gen_dump.START_FENS])
        policy = rng.choice(["aggressive", "uniform", "noking", "shuffle"])
        for rec in gen_dump.play_game(rng, gid, fen, policy, max_plies=120):
            out.append(rec["fen"])
    return out


def _random_placement(rng):
    b = chess.Board(None)
    squares = list(chess.SQUARES)
    rng.shuffle(squares)
    for color in (W, B):
        if rng.random() < 0.95:
            b.set_piece_at(squares.pop(), chess.Piece(chess.KING, color))
        for _ in range(rng.randint(0, 12)):
            kind = rng.choice([chess.PAWN] * 4 + [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
            sq = squares.pop()
            if kind == chess.PAWN and chess.square_rank(sq) in (0, 7):
                continue
            b.set_piece_at(sq, chess.Piece(kind, color))
    b.turn = rng.choice([W, B])
    # castling rights where king and rook happen to be at home
    rights = ""
    for flag, ksq, rsq, color in (("K", chess.E1, chess.H1, W), ("Q", chess.E1, chess.A1, W),
                                  ("k", chess.E8, chess.H8, B), ("q", chess.E8, chess.A8, B)):
        if (b.piece_at(ksq) == chess.Piece(chess.KING, color) and b.piece_at(rsq) == chess.Piece(chess.ROOK, color)
                and rng.random() < 0.8):
            rights += flag
    b.set_castling_fen(rights or "-")
    # plausible ep square: enemy pawn that could just have double-pushed
    cands = []
    for sq in chess.SquareSet(b.pieces(chess.PAWN, not b.turn)):
        r = chess.square_rank(sq)
        if b.turn == W and r == 4 and b.piece_at(sq + 8) is None and b.piece_at(sq + 16) is None:
            cands.append(sq + 8)
        if b.turn == B and r == 3 and b.piece_at(sq - 8) is None and b.piece_at(sq - 16) is None:
            cands.append(sq - 8)
    if cands and rng.random() < 0.7:
        b.ep_square = rng.choice(cands)
    return b.fen(en_passant="fen")


def test_legal_moves_derivable_from_observation():
    rng = random.Random(12345)
    fens = _random_game_positions(rng) + [_random_placement(rng) for _ in range(3000)]
    n_ep = 0
    for fen in fens:
        b = board(fen)
        for color in (W, B):
            obs = R.observation(b, color)
            derived = R.legal_moves_from_observation(obs, color, strict=True)
            # mover: exactly its legal moves; waiter: its as-if-to-move moves
            assert derived == R.moves_for(b, color), (fen, color)
            if color == b.turn:
                assert derived == R.legal_moves(b)
                n_ep += obs["ep"] is not None
    assert n_ep > 20  # the sample does exercise en passant


# ---------------------------------------------------------------------------
# Dump generator / checker
# ---------------------------------------------------------------------------

def _dump(rng, n=12):
    recs = []
    for gid in range(n):
        fen = gen_dump.START_FENS[gid % len(gen_dump.START_FENS)][1]
        recs += gen_dump.play_game(rng, gid, fen, "aggressive" if gid % 2 else "shuffle", 400)
    return json.loads(json.dumps(recs))


def test_check_dump_roundtrip():
    rep = check_dump.check_records(_dump(random.Random(5)))
    assert rep.mismatches == []
    assert rep.records > 100


def _cats(recs, **kw):
    return set(check_dump.check_records(recs, **kw).by_category)


def test_check_dump_detects_mutations():
    base = _dump(random.Random(6), n=4)
    i = 3

    recs = json.loads(json.dumps(base))
    recs[i]["legal"] = recs[i]["legal"][1:]
    assert _cats(recs) == {"legal"}

    recs = json.loads(json.dumps(base))
    waiter = "b" if recs[i]["stm"] == "w" else "w"
    hidden = sorted(set(chess.SQUARE_NAMES) - set(recs[i]["obs"][waiter]["visible"]))[0]
    recs[i]["obs"][waiter]["visible"] = sorted(recs[i]["obs"][waiter]["visible"] + [hidden])
    assert _cats(recs) == {"obs.visible(waiter)"}

    recs = json.loads(json.dumps(base))
    recs[i]["obs"][recs[i]["stm"]]["castle_legal"] = [True, True]
    assert "obs.castle_legal(mover)" in _cats(recs)

    recs = json.loads(json.dumps(base))
    parts = recs[i]["fen"].split()
    parts[4] = str(int(parts[4]) + 1)
    recs[i]["fen"] = " ".join(parts)
    assert _cats(recs) == {"fen.halfmove"}

    recs = json.loads(json.dumps(base))
    recs[i]["move"] = "a1a1"
    assert {"move.illegal", "move.not_in_dumped_legal"} <= _cats(recs)

    g0 = [r for r in base if r["game"] == 0]
    assert _cats(g0[:-1]) == {"game.unterminated"}


def test_check_dump_draw_reason_ordering():
    fen = "4k1n1/8/8/8/8/8/8/4K1N1 w - - 92 70"
    g = R.RefGame(fen, max_plies=400)
    recs = []
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        rec = {"game": 0, "ply": g.ply, "fen": g.fen(), "stm": R.color_char(g.board.turn),
               "legal": g.legal_moves(), "obs": {"w": g.observation(W), "b": g.observation(B)}, "move": m}
        rec["outcome"] = g.push(m)
        recs.append(rec)
    assert recs[-1]["outcome"] == {"draw": "FiftyMove"}
    assert _cats(recs) == set()
    recs[-1]["outcome"] = {"draw": "Repetition"}
    assert _cats(recs) == {"outcome.draw_reason_ordering"}
    assert _cats(recs, draw_precedence=("Repetition", "FiftyMove", "NoLegalMoves", "MaxPlies")) == set()
    recs[-1]["outcome"] = {"draw": "MaxPlies"}
    assert _cats(recs) == {"outcome"}
