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


def _obs_after(g: fc.Game, action: int, color: int) -> fc.Observation:
    h = g.copy()
    h.push_action(action)
    return h.observation(color)


def _hidden_key(g: fc.Game) -> str:
    # Placement, side to move, castling rights, e.p. (move counters ignored).
    return " ".join(g.fen().split()[:4])


def equivalent_pairs(
    n: int, seed: int, tested: int = fc.WHITE, max_plies: int = 100, branch_window: int = 16
) -> Iterator[Tuple[List[fc.Observation], List[fc.Observation], List[bool]]]:
    """Yields ``(stream_a, stream_b, hidden_differs)`` for ``n`` pairs of
    referee games A and B whose observation streams for ``tested`` are
    identical while their true positions differ (Python mirror of the Rust
    anti-cheat harness): from a random ply on, B answers an opponent move of
    A with a *different* opponent move that gives ``tested`` exactly the
    same observation; afterwards B keeps playing observation-equivalent
    moves. Pairs end at game over, when no equivalent move exists, or when
    ``tested``'s own move reveals the difference. ``hidden_differs[i]`` says
    whether the true positions differed at observation ``i``.
    """
    rng = random.Random(seed)
    for _ in range(n):
        ga, gb = fc.Game(max_plies=max_plies), fc.Game(max_plies=max_plies)
        sa, sb, diff = [ga.observation(tested)], [gb.observation(tested)], [False]
        branch_at = rng.randrange(branch_window)
        diverged = False
        while not ga.is_over() and not gb.is_over():
            a = rng.choice(ga.legal_actions())
            if ga.turn == tested:
                b = a  # identical observations => identical legal actions
            else:
                target = _obs_after(ga, a, tested)
                eq = [x for x in gb.legal_actions() if _obs_after(gb, x, tested) == target]
                if not eq:
                    break
                alts = [x for x in eq if x != a]
                if not diverged and ga.ply >= branch_at and alts:
                    b, diverged = rng.choice(alts), True
                else:
                    b = a if a in eq else rng.choice(eq)
            ga.push_action(a)
            gb.push_action(b)
            oa, ob = ga.observation(tested), gb.observation(tested)
            if oa != ob:
                break
            sa.append(oa)
            sb.append(ob)
            diff.append(_hidden_key(ga) != _hidden_key(gb))
        yield sa, sb, diff
