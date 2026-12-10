"""The `Observation` binding: encodings, decoding, pickling, isolation."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import pickle

import numpy as np
import pytest

import fogchess as fc
from conftest import assert_mask_matches, oriented, parse_fen_board, piece_color, random_games


def test_no_public_constructor_and_immutable():
    with pytest.raises(TypeError):
        fc.Observation()
    obs = fc.Game().observation(fc.WHITE)
    with pytest.raises(AttributeError):
        obs.ply = 3


def test_start_position_fields():
    g = fc.Game()
    w, b = g.observations()
    assert (w.observer, w.side_to_move, w.ply, w.is_my_turn) == (0, 0, 0, True)
    assert (b.observer, b.side_to_move, b.is_my_turn) == (1, 0, False)
    assert w.own_castling == (True, True) and w.castle_legal == (False, False)
    assert w.ep_square is None and w.last_own_move is None and w.outcome is None
    assert not w.is_terminal
    assert len(w.own_pieces()) == 16 and w.own_pieces()["e1"] == "K"
    assert b.own_pieces()["e8"] == "k" and w.visible_enemy_pieces() == {}
    assert len(w.legal_moves()) == 20 and len(b.legal_moves()) == 20
    # White sees ranks 1-4 at the start (pawn pushes), nothing beyond.
    assert w.visible_squares() == [f"{f}{r}" for r in range(1, 5) for f in "abcdefgh"]


def test_mask_matches_legal_moves_everywhere():
    n = 0
    for g in random_games(40, seed=10):
        for obs in g.observations():  # both the mover and the waiting player
            assert_mask_matches(obs)
            n += 1
    assert n > 1000


def test_action_roundtrip_and_decoding_edge_cases():
    for g in random_games(10, seed=11):
        for obs in g.observations():
            for m in obs.legal_moves():
                a = obs.move_to_action(m)
                assert obs.action_to_move(a) == m
                assert obs.action_to_move(a, legal_only=True) == m
    obs = fc.Game().observation(fc.WHITE)
    assert obs.action_to_move(-1) is None and obs.action_to_move(fc.NUM_ACTIONS) is None
    # a1 north by 7 squares is geometrically valid but illegal at the start.
    assert obs.action_to_move(0 * 73 + 6) == "a1a8"
    assert obs.action_to_move(0 * 73 + 6, legal_only=True) is None
    # a1 south: off the board.
    assert obs.action_to_move(0 * 73 + 4 * 7) is None
    with pytest.raises(ValueError):
        obs.move_to_action("a1b4")  # no encoding
    with pytest.raises(ValueError):
        obs.move_to_action("xx")


def test_planes_shape_dtype_orientation():
    g = fc.Game()
    for color in (fc.WHITE, fc.BLACK):
        p = g.observation(color).planes()
        assert p.shape == (16, 8, 8) and p.dtype == np.float32
        # Own king on the observer's back rank (row 0), e-file — for Black too.
        assert p[5, 0, 4] == 1.0 and p[5].sum() == 1.0
        assert p[0, 1].sum() == 8.0  # own pawns on the observer's second rank
        assert p[6:12].sum() == 0.0  # no enemy piece visible at the start
        assert p[12, :4].all() and not p[12, 4:].any()  # sees its own half
        assert p[13].all() and p[14].all() and p[15].all()
        np.testing.assert_array_equal(p[12], g.observation(color).visible)
    b = g.observation(fc.BLACK)
    assert b.visible.dtype == np.bool_ and b.visible.shape == (8, 8)
    assert b.visible[0, 4]  # e8 is in Black's row 0


def test_visible_and_pieces_match_the_true_board():
    for g in random_games(25, seed=12):
        board = parse_fen_board(g.fen())
        for obs in g.observations():
            c = obs.observer
            vis = set(obs.visible_squares())
            grid = np.zeros((8, 8), bool)
            for sq in vis:
                grid[oriented(sq, c)] = True
                assert obs.is_visible(sq)
            np.testing.assert_array_equal(obs.visible, grid)
            own = {s: p for s, p in board.items() if piece_color(p) == c}
            enemy_vis = {s: p for s, p in board.items() if piece_color(p) != c and s in vis}
            assert obs.own_pieces() == own
            assert obs.visible_enemy_pieces() == enemy_vis  # nothing hidden leaks
            for sq in ("a1", "e4", "h8"):
                expected = own.get(sq) or enemy_vis.get(sq)
                assert obs.known_piece_at(sq) == expected


def test_pickle_bytes_eq_hash_same_info():
    seen = 0
    for g in random_games(10, seed=13):
        for obs in g.observations():
            data = obs.to_bytes()
            assert isinstance(data, bytes) and len(data) == fc.OBS_BYTES_LEN
            back = fc.Observation.from_bytes(data)
            assert back == obs and hash(back) == hash(obs) and back.same_info(obs)
            p = pickle.loads(pickle.dumps(obs))
            assert p == obs and p.planes().tobytes() == obs.planes().tobytes()
            seen += 1
    assert seen > 100
    with pytest.raises(ValueError):
        fc.Observation.from_bytes(b"\x01" * 10)
    with pytest.raises(ValueError):
        fc.Observation.from_bytes(b"\x07" + bytes(fc.OBS_BYTES_LEN - 1))


def test_same_info_ignores_ply_and_last_move():
    g = fc.Game()
    start = g.observation(fc.WHITE)
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        g.push(m)
    again = g.observation(fc.WHITE)
    assert again.ply == 4 and start.ply == 0
    assert again != start and again.same_info(start) and start.same_info(again)
    assert len({start, again}) == 2
    assert not start.same_info(g.observation(fc.BLACK))
    g.push("e2e4")
    after_own = g.observation(fc.WHITE)
    assert after_own.last_own_move == "e2e4" and not after_own.same_info(start)
    assert g.observation(fc.BLACK).last_own_move is None


def test_repr_shows_fog():
    g = fc.Game()
    g.push("e2e4")
    r = repr(g.observation(fc.BLACK))
    assert r.startswith("Observation(observer=black")
    assert "?" in r and "·" in r and "P" not in r.split("\n")[1]  # nothing hidden printed
    text = fc.render_observation(g.observation(fc.BLACK))
    assert "?" in text and "black's view" in text
    with pytest.raises(TypeError):
        fc.render_observation(g)


def test_batch_helpers():
    observations = [o for g in random_games(5, seed=14) for o in g.observations()]
    planes = fc.stack_planes(observations)
    masks = fc.stack_masks(observations)
    assert planes.shape == (len(observations), 16, 8, 8) and planes.dtype == np.float32
    assert masks.shape == (len(observations), fc.NUM_ACTIONS) and masks.dtype == np.bool_
    np.testing.assert_array_equal(planes, np.stack([o.planes() for o in observations]))
    np.testing.assert_array_equal(masks, np.stack([o.legal_action_mask() for o in observations]))
    p2, m2 = fc.encode_batch(iter(observations))  # any iterable
    np.testing.assert_array_equal(p2, planes)
    np.testing.assert_array_equal(m2, masks)
    assert fc.stack_planes([]).shape == (0, 16, 8, 8)
    assert fc.stack_masks(()).shape == (0, fc.NUM_ACTIONS)
    with pytest.raises(TypeError):
        fc.stack_planes([observations[0], fc.Game()])


def test_batch_out_buffers():
    observations = [o for g in random_games(3, seed=15) for o in g.observations()][:64]
    n = len(observations)
    planes_buf = np.full((n, 16, 8, 8), 7.0, np.float32)  # stale contents get overwritten
    masks_buf = np.ones((n, fc.NUM_ACTIONS), bool)
    p = fc.stack_planes(observations, out=planes_buf)
    m = fc.stack_masks(observations, out=masks_buf)
    assert p is planes_buf and m is masks_buf
    np.testing.assert_array_equal(p, fc.stack_planes(observations))
    np.testing.assert_array_equal(m, fc.stack_masks(observations))
    p2, m2 = fc.encode_batch(observations, planes_out=planes_buf, masks_out=masks_buf)
    assert p2 is planes_buf and m2 is masks_buf
    with pytest.raises(ValueError):
        fc.stack_planes(observations, out=np.zeros((n + 1, 16, 8, 8), np.float32))
    with pytest.raises(TypeError):
        fc.stack_planes(observations, out=np.zeros((n, 16, 8, 8), np.float64))
    with pytest.raises(TypeError):
        fc.stack_masks(observations, out=np.zeros((n, fc.NUM_ACTIONS), np.uint8))
    with pytest.raises(Exception):
        fc.stack_planes(observations, out=np.zeros((n, 16, 8, 16), np.float32)[..., ::2])
    readonly = np.zeros((n, fc.NUM_ACTIONS), bool)
    readonly.flags.writeable = False
    with pytest.raises(Exception):
        fc.stack_masks(observations, out=readonly)


def test_observations_cross_process_boundaries():
    g = fc.Game()
    for m in ["e2e4", "d7d5", "e4d5"]:
        g.push(m)
    observations = list(g.observations())
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        planes = ex.submit(fc.stack_planes, observations).result(timeout=120)
        roundtrip = ex.submit(list, observations).result(timeout=120)
    np.testing.assert_array_equal(planes, fc.stack_planes(observations))
    assert roundtrip == observations
