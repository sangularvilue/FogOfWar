#!/usr/bin/env python3
"""Generate a JSONL dump of random FoW games from the Python reference.

Same format as the dump the Rust side produces (one JSON object per ply):

  {"game":0,"ply":0,"fen":"<FEN before the move>","stm":"w","legal":[...],
   "obs":{"w":{...},"b":{...}},"move":"e2e4","outcome":null}

Games are random but biased toward captures, castling, en passant,
promotions and king captures; some games use a "shuffle" policy that provokes
repetitions, and some start from FENs with a high halfmove clock (FiftyMove)
or from a position where the opponent will have no legal moves.

Usage: gen_dump.py OUT.jsonl [--games N] [--seed S] [--max-plies 400] [--kingless]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fow_ref as R  # noqa: E402

# (weight, fen).  All have both kings unless --kingless is given.
START_FENS = [
    (40, R.STARTING_FEN),
    (6, R.KIWIPETE_FEN),
    # castling available immediately, with attackers on the king's path
    (5, "r3k2r/8/8/1b6/6B1/8/8/R3K2R w KQkq - 0 1"),
    (3, "r3k2r/pppq1ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQ1PPP/R3K2R w KQkq - 0 1"),
    # castling right with a piece on b1/b8 (queenside blocked)
    (2, "rn2k2r/8/8/8/8/8/8/RN2K2R b KQkq - 0 1"),
    # en-passant heavy
    (5, "4k3/p1p1p1p1/8/1P1P1P1P/1p1p1p1p/8/P1P1P1P1/4K3 w - - 0 1"),
    (3, "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"),
    (2, "rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2"),
    # promotion heavy
    (4, "1n2k3/PPP5/8/8/8/8/5ppp/4K1N1 w - - 0 1"),
    (2, "4k3/1P4P1/8/8/8/8/1p4p1/4K3 b - - 0 1"),
    # 50-move rule close
    (3, "4k3/8/8/8/8/8/8/R3K3 w Q - 90 60"),
    (3, "4k1n1/8/8/8/8/8/8/4K1N1 w - - 92 70"),
    # opponent has no legal moves after (almost) any quiet white move
    (2, "3Bb1bk/3prppp/3Nprpq/4Pbrb/3PpNpN/4P1B1/8/K7 w - - 0 1"),
]

KINGLESS_FENS = [
    (2, "8/p7/P7/8/8/8/8/7K w - - 0 1"),  # black has no king and no moves
]


def classify(board: chess.Board, uci: str) -> set[str]:
    m = chess.Move.from_uci(uci)
    tags = set()
    piece = board.piece_at(m.from_square)
    target = board.piece_at(m.to_square)
    if target is not None:
        tags.add("capture")
        if target.piece_type == chess.KING:
            tags.add("king_capture")
    if piece.piece_type == chess.KING and abs(chess.square_file(m.from_square) - chess.square_file(m.to_square)) == 2:
        tags.add("castle")
    if piece.piece_type == chess.PAWN:
        tags.add("pawn")
        if m.to_square == board.ep_square and target is None and chess.square_file(m.from_square) != chess.square_file(m.to_square):
            tags.add("ep")
        if abs(m.to_square - m.from_square) == 16:
            tags.add("double")
    if m.promotion:
        tags.add("promo")
    return tags


AGGRESSIVE = {"king_capture": 60, "ep": 40, "castle": 25, "promo": 12, "capture": 5, "double": 3}


def choose(rng: random.Random, game: R.RefGame, policy: str, last_own: str | None) -> str:
    moves = game.legal_moves()
    weights = []
    for u in moves:
        t = classify(game.board, u)
        if policy == "aggressive":
            w = 1.0
            for k, v in AGGRESSIVE.items():
                if k in t:
                    w = max(w, v)
        elif policy == "uniform":
            w = 1.0
        elif policy == "noking":  # long games: avoid king captures, mild bias to specials
            w = 0.001 if "king_capture" in t else (4.0 if t & {"ep", "castle", "promo"} else 1.0)
        elif policy == "shuffle":  # provoke repetitions / 50-move
            if "king_capture" in t:
                w = 0.001
            elif last_own and u == last_own[2:4] + last_own[0:2]:
                w = 60.0
            elif t & {"capture", "pawn"}:
                w = 0.05
            else:
                w = 3.0
        else:
            raise ValueError(policy)
        weights.append(w)
    return rng.choices(moves, weights=weights, k=1)[0]


def play_game(rng: random.Random, game_id: int, fen: str, policy: str, max_plies: int) -> list[dict]:
    game = R.RefGame(fen, max_plies=max_plies)
    records = []
    last_move = {chess.WHITE: None, chess.BLACK: None}
    while game.outcome is None:
        board = game.board
        stm = board.turn
        move = choose(rng, game, policy, last_move[stm])
        rec = {
            "game": game_id,
            "ply": game.ply,
            "fen": game.fen(),
            "stm": R.color_char(stm),
            "legal": game.legal_moves(),
            "obs": {"w": game.observation(chess.WHITE), "b": game.observation(chess.BLACK)},
            "move": move,
        }
        last_move[stm] = move
        rec["outcome"] = game.push(move)
        records.append(rec)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--kingless", action="store_true", help="also use start FENs without a king")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    pool = START_FENS + (KINGLESS_FENS if a.kingless else [])
    policies = (["aggressive"] * 4) + (["uniform"] * 2) + (["noking"] * 2) + (["shuffle"] * 2)
    stats: dict[str, int] = {}
    n = 0
    with open(a.out, "w") as fh:
        for gid in range(a.games):
            fen = rng.choices([f for _, f in pool], weights=[w for w, _ in pool], k=1)[0]
            policy = rng.choice(policies)
            recs = play_game(rng, gid, fen, policy, a.max_plies)
            for rec in recs:
                fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            n += len(recs)
            o = recs[-1]["outcome"]
            key = ("win" if "winner" in o else o["draw"])
            stats[key] = stats.get(key, 0) + 1
    print(f"wrote {a.games} games, {n} records to {a.out}; outcomes: {dict(sorted(stats.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
