"""Convert a chess.com Fog of War crawl (JSON) into anonymous UCI game records.

    python scripts/convert_chesscom_crawl.py CRAWL.json [--out runs/human/chesscom_fow.jsonl]

Input: a crawl file such as the ``fow-crawl-*.json`` of the obscuro-chess
project: ``{"games": [{"moves": [SAN...], "result", "players": [{"username",
"rating"}...], "white", "black", "timeControl", ...}]}``.

Output: one JSON object per line, **without usernames, game ids or dates**:

    {"idx", "result": "1-0" | "0-1" | "1/2-1/2",
     "termination": "king_capture" | "resign" | "timeout" | "draw" | "unknown",
     "white_elo", "black_elo", "time_control", "plies", "moves": [UCI...]}

plus ``<out>.summary.json`` with counts and every rejection reason. Each game
is replayed with the fogchess referee. A chess.com move string is matched
against the referee's legal moves (Fog of War rules: no check, so moves that
leave the king attacked are legal and standard SAN libraries would reject
them). A game is kept only if every move resolves to exactly one legal move,
and, when it ended by king capture, the referee ends it on the same move with
the same result. The data comes from chess.com: keep the output local (``runs/``
is git-ignored) and do not publish it.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import fogchess as fc

SAN_RE = re.compile(r"^([NBRQK])?([a-h])?([1-8])?(x)?([a-h][1-8])(?:=?([NBRQ]))?$")
# Single-letter tokens after the last move: chess.com end-of-game markers.
END_MARKERS = {"R": "resign", "T": "timeout", "D": "draw"}


def normalize(san: str) -> str:
    s = san.replace(" ", "").replace("e.p.", "")
    s = s.rstrip("+#!?")
    return s.replace("0-0-0", "O-O-O").replace("0-0", "O-O")


def resolve(game: fc.Game, san: str) -> str:
    """The unique legal UCI move matching ``san``; raises ValueError otherwise."""
    s = normalize(san)
    legal = game.legal_moves()
    if s in ("O-O", "O-O-O"):
        king_from = "e1" if game.turn == 0 else "e8"
        to_file = "g" if s == "O-O" else "c"
        cands = [
            u for u in legal
            if u[:2] == king_from and u[2] == to_file and u[3] == king_from[1]
            and (game.piece_at(king_from) or "").upper() == "K"
        ]
    else:
        m = SAN_RE.match(s)
        if not m:
            raise ValueError(f"unparsable move {san!r}")
        piece, dfile, drank, _cap, dest, promo = m.groups()
        piece = piece or "P"
        promo = promo.lower() if promo else None
        cands = []
        for u in legal:
            frm, to = u[:2], u[2:4]
            if to != dest:
                continue
            if (game.piece_at(frm) or "").upper() != piece:
                continue
            if dfile and frm[0] != dfile or drank and frm[1] != drank:
                continue
            upromo = u[4:] or None
            if upromo != promo:
                continue
            cands.append(u)
    if len(cands) != 1:
        raise ValueError(f"{san!r}: {len(cands)} legal matches")
    return cands[0]


def rating_of(game_json: dict, side: str):
    name = (game_json.get(side) or "").lower()
    for p in game_json.get("players") or []:
        if (p.get("username") or "").lower() == name and isinstance(p.get("rating"), (int, float)):
            return int(p["rating"])
    return None


def convert(g: dict):
    """Returns (record, None) or (None, rejection reason)."""
    tokens = list(g.get("moves") or [])
    if not tokens:
        return None, "no moves"
    termination = "unknown"
    while tokens and len(tokens[-1]) == 1 and tokens[-1].isalpha():
        marker = tokens.pop()
        termination = END_MARKERS.get(marker, termination)
    if tokens and tokens[-1].endswith("#"):
        termination = "king_capture"
    result = {"1-0": "1-0", "0-1": "0-1", "½-½": "1/2-1/2", "1/2-1/2": "1/2-1/2"}.get(g.get("result"))
    if result is None:
        return None, "unknown result"
    if termination == "draw" and result != "1/2-1/2":
        return None, "draw marker on a decisive result"
    game = fc.Game(max_plies=10_000)
    uci = []
    for i, san in enumerate(tokens):
        if game.is_over():
            return None, "referee ended the game before the record did"
        try:
            u = resolve(game, san)
        except ValueError as e:
            return None, "unresolvable move" if "match" in str(e) else "unparsable move"
        game.push(u)
        uci.append(u)
    if termination == "king_capture":
        if not game.is_over() or game.result() != result:
            return None, "king capture not confirmed by the referee"
    elif game.is_over():
        # Ended by the referee (e.g. automatic draw) without a capture marker.
        if game.result() != result:
            return None, "referee result differs"
        termination = "draw" if result == "1/2-1/2" else "king_capture"
    return {
        "result": result,
        "termination": termination,
        "white_elo": rating_of(g, "white"),
        "black_elo": rating_of(g, "black"),
        "time_control": g.get("timeControl"),
        "plies": len(uci),
        "moves": uci,
    }, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("crawl", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/human/chesscom_fow.jsonl"))
    args = ap.parse_args(argv)

    data = json.loads(args.crawl.read_text())
    games = data["games"] if isinstance(data, dict) else data
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rejected = Counter()
    kept = Counter()
    n = 0
    with args.out.open("w") as f:
        for g in games:
            rec, why = convert(g)
            if rec is None:
                rejected[why] += 1
                continue
            rec = {"idx": n, **rec}
            f.write(json.dumps(rec) + "\n")
            n += 1
            kept[rec["termination"]] += 1
    summary = {
        "input_games": len(games),
        "kept": n,
        "kept_by_termination": dict(kept),
        "rejected": dict(rejected),
        "decisions": None,
        "note": "anonymous: no usernames, game ids or dates; chess.com data, keep local",
    }
    recs = [json.loads(line) for line in args.out.open()]
    summary["decisions"] = sum(r["plies"] for r in recs)
    elos = sorted(e for r in recs for e in (r["white_elo"], r["black_elo"]) if e)
    if elos:
        summary["elo_min_median_max"] = [elos[0], elos[len(elos) // 2], elos[-1]]
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
