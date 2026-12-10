"""Shared helpers for the fogchess Python tests."""

from __future__ import annotations

import random
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pytest

import fogchess as fc

PIECE_ORDER = "pnbrqk"
FENS = [
    fc.START_FEN,
    # Kiwipete (castling, e.p. and promotion tactics).
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    # Promotions for both sides.
    "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
    # En passant available for White.
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
]


def parse_fen_board(fen: str) -> Dict[str, str]:
    """Independent FEN placement parser: {square: letter}."""
    placement = fen.split()[0]
    out: Dict[str, str] = {}
    for i, row in enumerate(placement.split("/")):
        rank = 8 - i
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                out[f"{'abcdefgh'[f]}{rank}"] = ch
                f += 1
    return out


def oriented(square: str, color: int) -> Tuple[int, int]:
    """(row, col) of an absolute square in `color`'s array orientation."""
    f = "abcdefgh".index(square[0])
    r = int(square[1]) - 1
    return (7 - r if color == fc.BLACK else r), f


def random_games(
    n: int, seed: int, max_plies: int | None = None, fens: List[str] = FENS
) -> Iterator[fc.Game]:
    """Yields the Game after every ply of `n` random games (incl. the start)."""
    rng = random.Random(seed)
    for i in range(n):
        g = fc.Game(fens[i % len(fens)], max_plies)
        yield g
        while not g.is_over():
            g.push_action(rng.choice(g.legal_actions()))
            yield g


def piece_color(letter: str) -> int:
    return fc.WHITE if letter.isupper() else fc.BLACK


@pytest.fixture
def rng() -> random.Random:
    return random.Random(12345)


def assert_mask_matches(obs: fc.Observation) -> None:
    mask = obs.legal_action_mask()
    assert mask.shape == (fc.NUM_ACTIONS,) and mask.dtype == np.bool_
    moves = obs.legal_moves()
    assert int(mask.sum()) == len(moves) == len(set(moves))
    decoded = {obs.action_to_move(int(a)) for a in np.flatnonzero(mask)}
    assert decoded == set(moves)
    assert list(np.flatnonzero(mask)) == obs.legal_actions()
