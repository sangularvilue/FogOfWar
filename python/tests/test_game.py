"""The referee `Game` binding."""

from __future__ import annotations

import copy
import pickle
import random

import numpy as np
import pytest

import fogchess as fc
from conftest import FENS, oriented, parse_fen_board, piece_color, random_games


def test_constants():
    assert fc.NUM_PLANES == 16
    assert fc.NUM_ACTIONS == 4672
    assert (fc.WHITE, fc.BLACK) == (0, 1)
    assert fc.START_FEN == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert fc.Game().fen() == fc.START_FEN
    assert issubclass(fc.IllegalMoveError, ValueError)


def test_random_games_reach_an_outcome():
    rng = random.Random(1)
    reasons = set()
    for i in range(300):
        g = fc.Game(FENS[i % len(FENS)])
        while not g.is_over():
            moves = g.legal_moves()
            assert moves, "a running game always has legal moves"
            g.push(rng.choice(moves))
        o = g.outcome
        assert o is not None and g.legal_moves() == [] and g.legal_actions() == []
        reasons.add(o.reason)
        assert g.result() == o.result
        if o.reason == "king_captured":
            assert o.winner == 1 - g.turn  # the side that just moved won
            assert o.result == ("1-0" if o.winner == fc.WHITE else "0-1")
        else:
            assert o.winner is None and o.result == "1/2-1/2" and o.is_draw
        assert len(g.moves()) == g.ply
    assert "king_captured" in reasons


def test_king_capture_through_fog():
    g = fc.Game()
    for m in ["c2c4", "d7d5", "d1a4", "d5d4"]:
        g.push(m)
    assert not g.is_over() and g.outcome is None and g.result() is None
    g.push("a4e8")
    o = g.outcome
    assert (o.winner, o.reason, o.result, o.is_draw, o.is_truncation) == (0, "king_captured", "1-0", False, False)
    assert o.score_for(fc.WHITE) == 1.0 and o.score_for(fc.BLACK) == 0.0
    assert o.reward_for(fc.WHITE) == 1.0 and o.reward_for(fc.BLACK) == -1.0
    assert o.to_dict() == {"winner": 0, "reason": "king_captured", "result": "1-0"}
    with pytest.raises(fc.IllegalMoveError):
        g.push("e7e5")
    with pytest.raises(fc.IllegalMoveError):
        g.push_action(0)
    # Both players learn the outcome.
    assert g.observation(fc.BLACK).outcome == o == g.observation(fc.WHITE).outcome


def test_max_plies_is_a_truncation():
    g = fc.Game(max_plies=4)
    assert g.max_plies == 4
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        g.push(m)
    o = g.outcome
    assert o.reason == "max_plies" and o.is_truncation and o.is_draw and o.winner is None
    assert o == fc.Outcome(None, "max_plies")


def test_push_errors_leave_state_unchanged():
    g = fc.Game()
    with pytest.raises(ValueError) as e:
        g.push("e2")
    assert not isinstance(e.value, fc.IllegalMoveError)
    with pytest.raises(fc.IllegalMoveError):
        g.push("e2e5")
    with pytest.raises(fc.IllegalMoveError):
        g.push_action(fc.NUM_ACTIONS)
    with pytest.raises(fc.IllegalMoveError):
        g.push_action(-1)
    assert g.fen() == fc.START_FEN and g.ply == 0
    with pytest.raises(ValueError):
        fc.Game("not a fen")
    with pytest.raises(ValueError):
        g.observation(2)


def test_push_action_and_legal_actions_agree_with_observation():
    for g in random_games(30, seed=2):
        if g.is_over():
            continue
        obs = g.observation(g.turn)
        assert g.legal_actions() == obs.legal_actions()
        assert sorted(g.legal_moves()) == sorted(obs.legal_moves())
    g = fc.Game()
    a = g.observation(fc.WHITE).move_to_action("e2e4")
    assert a == 12 * 73 + 1
    assert g.push_action(a) == "e2e4"
    # e7e5 is e2e4 from Black's point of view: same action index.
    assert g.push_action(a) == "e7e5"
    assert g.moves() == ["e2e4", "e7e5"]


def test_promotion_actions():
    g = fc.Game("8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1")
    obs = g.observation(fc.WHITE)
    moves = set(g.legal_moves())
    assert {"a7a8q", "a7a8r", "a7a8b", "a7a8n"} <= moves
    for m in ["a7a8q", "a7a8n", "b7b8r"]:
        a = obs.move_to_action(m)
        assert obs.action_to_move(a) == m
    g.push_action(obs.move_to_action("a7a8q"))
    assert g.piece_at("a8") == "Q"
    bobs = g.observation(fc.BLACK)
    g.push_action(bobs.move_to_action("h2h1n"))
    assert g.piece_at("h1") == "n"


def test_copy_and_pickle():
    g = fc.Game(max_plies=50)
    for m in ["e2e4", "e7e5", "g1f3"]:
        g.push(m)
    for h in (g.copy(), copy.copy(g), copy.deepcopy(g), pickle.loads(pickle.dumps(g))):
        assert h.fen() == g.fen() and h.moves() == g.moves() and h.max_plies == 50
        assert h.start_fen() == fc.START_FEN
        h.push("b8c6")
        assert h.ply == 4 and g.ply == 3
    h = fc.Game.from_moves(["e2e4", "e7e5"], fen=fc.START_FEN)
    assert h.moves() == ["e2e4", "e7e5"]
    # Repetition history survives pickling.
    g = fc.Game()
    for _ in range(2):
        for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
            g.push(m)
    assert g.is_over() and g.outcome.reason == "repetition"
    assert pickle.loads(pickle.dumps(g)).outcome == g.outcome


def test_repr_is_marked_referee_only():
    r = repr(fc.Game())
    assert "REFEREE" in r and "r n b q k b n r" in r


def test_board_and_piece_at_match_fen():
    for g in random_games(10, seed=3):
        assert g.board() == parse_fen_board(g.fen())
    g = fc.Game()
    assert g.piece_at("e1") == "K" and g.piece_at("e4") is None
    with pytest.raises(ValueError):
        g.piece_at("z9")


def test_true_board_planes_match_fen():
    n = 0
    for g in random_games(25, seed=4):
        board = parse_fen_board(g.fen())
        for color in (fc.WHITE, fc.BLACK):
            planes = g.true_board_planes(color)
            assert planes.shape == (12, 8, 8) and planes.dtype == np.float32
            expected = np.zeros((12, 8, 8), np.float32)
            for sq, letter in board.items():
                k = "pnbrqk".index(letter.lower())
                base = 0 if piece_color(letter) == color else 6
                r, f = oriented(sq, color)
                expected[base + k, r, f] = 1.0
            np.testing.assert_array_equal(planes, expected)

            # Hidden enemy planes: enemy pieces exactly on the fogged squares.
            obs = g.observation(color)
            hidden = g.hidden_enemy_planes(color)
            assert hidden.shape == (6, 8, 8) and hidden.dtype == np.float32
            vis = obs.visible
            np.testing.assert_array_equal(hidden, expected[6:] * ~vis)
            # Observation planes 6-11 are the visible part of the enemy.
            np.testing.assert_array_equal(obs.planes()[6:12], expected[6:] * vis)
            np.testing.assert_array_equal(obs.planes()[0:6], expected[:6])
            n += 1
    assert n > 500


def test_black_true_planes_orientation():
    p = fc.Game().true_board_planes(fc.BLACK)
    assert p[5, 0, 4] == 1.0  # own king e8 on the observer's back rank (row 0), e-file
    assert p[11, 7, 4] == 1.0  # white king e1 on the far rank
    assert p[0, 1].sum() == 8 and p[6, 6].sum() == 8
