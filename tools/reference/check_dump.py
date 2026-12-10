#!/usr/bin/env python3
"""Check a JSONL FoW game dump (produced by the Rust side) against the Python
reference implementation (fow_ref.py).

Usage: check_dump.py PATH.jsonl [--max-mismatches N] [--max-plies 400]
                     [--draw-order FiftyMove,Repetition,NoLegalMoves,MaxPlies]

Each game is replayed in the reference referee from the FEN of its first
record.  For every record we check:

  fen.*       the dumped FEN against the replayed position (placement, side to
              move, castling, ep field, halfmove clock; fullmove separately as
              fen.fullmove).  On a disagreement (other than fullmove) the
              reference resyncs to the dumped FEN so later per-position checks
              stay meaningful (the repetition history is kept).
  legal       the dumped legal-move list (as a set; duplicates reported)
  obs.<field>(mover|waiter)
              both observations, every field; "mover" = observer is the side
              to move, "waiter" = it is not.
  move.*      the played move is legal in the reference (else the game is
              abandoned) and is in the dumped legal list.
  outcome     the outcome right after the move.  If both sides agree it is a
              draw, disagree on the reason, and the dumped reason also holds in
              the reference, the mismatch is reported as
              outcome.draw_reason_ordering instead (not a rule bug).  After the
              first outcome disagreement in a game, outcome checks for the rest
              of that game are suspended (replay continues).
  record.*/game.*
              dump structure: ply sequence, stm field vs FEN, records after the
              dumped game end, game without a final outcome.

Comparison convention: "expected" = reference, "got" = dump.
Exit code: 0 if no mismatch, 1 if any mismatch, 2 on unreadable input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fow_ref as R  # noqa: E402

OBS_FIELDS = ("visible", "pieces", "own_castling", "castle_legal", "ep")


@dataclass
class Mismatch:
    category: str
    game: object
    ply: object
    fen: str | None
    detail: str
    expected: object = None
    got: object = None

    def format(self) -> str:
        lines = [f"[{self.category}] game={self.game} ply={self.ply}", f"  fen:      {self.fen}"]
        if self.detail:
            lines.append(f"  detail:   {self.detail}")
        if self.expected is not None or self.got is not None:
            lines.append(f"  expected: {self.expected}")
            lines.append(f"  got:      {self.got}")
        return "\n".join(lines)


@dataclass
class Report:
    records: int = 0
    games: int = 0
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def by_category(self) -> Counter:
        return Counter(m.category for m in self.mismatches)


def _split_fen(fen: str) -> list[str]:
    parts = fen.split()
    if len(parts) != 6:
        raise ValueError(f"FEN must have 6 fields: {fen!r}")
    return parts


def _castling_set(s: str) -> set[str]:
    return set() if s == "-" else set(s)


def compare_fen(ref_board: chess.Board, dumped_fen: str) -> list[tuple[str, str, object, object]]:
    """Field-by-field comparison; returns [(category, detail, expected, got)]."""
    exp = _split_fen(R.to_fen(ref_board))
    got = _split_fen(dumped_fen)
    out = []
    got_board = R.parse_fen(dumped_fen)  # raises ValueError if unparsable
    if got_board.piece_map() != ref_board.piece_map():
        diff = []
        for sq in chess.SQUARES:
            a, b = ref_board.piece_at(sq), got_board.piece_at(sq)
            if a != b:
                diff.append(f"{chess.square_name(sq)}: {a.symbol() if a else '.'} vs {b.symbol() if b else '.'}")
        out.append(("fen.placement", "; ".join(diff), exp[0], got[0]))
    if exp[1] != got[1]:
        out.append(("fen.stm", "", exp[1], got[1]))
    if _castling_set(exp[2]) != _castling_set(got[2]):
        out.append(("fen.castling", "", exp[2], got[2]))
    if exp[3] != got[3]:
        out.append(("fen.ep", "", exp[3], got[3]))
    if exp[4] != got[4]:
        out.append(("fen.halfmove", "", exp[4], got[4]))
    if exp[5] != got[5]:
        out.append(("fen.fullmove", "", exp[5], got[5]))
    return out


def _list_diff(expected: list, got: list) -> str | None:
    exp_s, got_s = set(expected), set(got)
    parts = []
    if got_s - exp_s:
        parts.append(f"extra in dump: {sorted(got_s - exp_s)}")
    if exp_s - got_s:
        parts.append(f"missing in dump: {sorted(exp_s - got_s)}")
    dups = sorted(k for k, v in Counter(got).items() if v > 1)
    if dups:
        parts.append(f"duplicates in dump: {dups}")
    return "; ".join(parts) if parts else None


def compare_obs(expected: dict, got: dict) -> list[tuple[str, str, object, object]]:
    out = []
    if not isinstance(got, dict):
        return [("visible", "observation missing or not an object", expected, got)]
    for f in OBS_FIELDS:
        if f not in got:
            out.append((f, "field missing in dump", expected[f], None))
            continue
        e, g = expected[f], got[f]
        if f == "visible":
            d = _list_diff(e, g if isinstance(g, list) else [])
            if d:
                out.append((f, d, e, g))
        elif f == "pieces":
            g = g if isinstance(g, dict) else {}
            if e != g:
                keys = sorted(set(e) | set(g))
                d = [f"{k}: {e.get(k, '.')} vs {g.get(k, '.')}" for k in keys if e.get(k) != g.get(k)]
                out.append((f, "; ".join(d), e, g))
        elif f in ("own_castling", "castle_legal"):
            if not isinstance(g, list) or list(e) != list(g):
                out.append((f, "[kingside, queenside]", e, g))
        else:  # ep
            if e != g:
                out.append((f, "", e, g))
    return out


def _outcome_str(o) -> str:
    return json.dumps(o, sort_keys=True)


def _norm_outcome(o):
    if o is None:
        return None
    if isinstance(o, dict) and set(o) == {"winner"} and o["winner"] in ("w", "b"):
        return {"winner": o["winner"]}
    if isinstance(o, dict) and set(o) == {"draw"} and o["draw"] in R.DRAW_REASONS:
        return {"draw": o["draw"]}
    return {"invalid": o}


REQUIRED_KEYS = ("game", "ply", "fen", "stm", "legal", "obs", "move", "outcome")


def check_records(records: list[dict], max_plies: int | None = 400,
                  draw_precedence=None) -> Report:
    rep = Report()
    games: "OrderedDict[object, list[dict]]" = OrderedDict()
    for rec in records:
        games.setdefault(rec.get("game"), []).append(rec)
    rep.games = len(games)

    def mm(cat, rec_or_gid, ply, fen, detail="", expected=None, got=None):
        rep.mismatches.append(Mismatch(cat, rec_or_gid, ply, fen, detail, expected, got))

    for gid, recs in games.items():
        recs = sorted(recs, key=lambda r: (r.get("ply") is None, r.get("ply", 0)))
        bad = [r for r in recs if any(k not in r for k in REQUIRED_KEYS)]
        if bad:
            for r in bad:
                mm("record.malformed", gid, r.get("ply"), r.get("fen"),
                   f"missing keys: {[k for k in REQUIRED_KEYS if k not in r]}")
            rep.records += len(recs)
            continue
        try:
            game = R.RefGame(recs[0]["fen"], max_plies=max_plies, draw_precedence=draw_precedence)
        except ValueError as e:
            mm("record.malformed", gid, recs[0]["ply"], recs[0]["fen"], f"unparsable start FEN: {e}")
            rep.records += len(recs)
            continue
        if game.outcome is not None:
            mm("game.over_at_start", gid, 0, recs[0]["fen"],
               "reference adjudicates the start position as already finished, but the dump has moves",
               game.outcome, None)
        outcome_checks = True
        dump_ended = False
        last_outcome_mismatch = None
        for idx, rec in enumerate(recs):
            rep.records += 1
            ply, fen = rec["ply"], rec["fen"]
            if ply != idx:
                mm("record.ply_sequence", gid, ply, fen, "ply numbers must be 0,1,2,... within a game", idx, ply)
            if dump_ended:
                mm("record.after_game_end", gid, ply, fen, "dump continues after its own non-null outcome")
            # --- FEN vs replay -------------------------------------------------
            try:
                fen_diffs = compare_fen(game.board, fen)
            except ValueError as e:
                mm("record.malformed", gid, ply, fen, f"bad FEN: {e}")
                break
            for cat, detail, e, g in fen_diffs:
                note = f"reference replay FEN: {game.fen()}"
                if cat == "fen.castling" and idx == 0:
                    note += ("; start FEN of the game: the reference drops castling rights whose king is "
                             "not on e1/e8 or whose rook is not on its corner square")
                mm(cat, gid, ply, fen, f"{detail}; {note}" if detail else note, e, g)
            if any(c != "fen.fullmove" for c, *_ in fen_diffs):
                game.resync(fen)
            elif fen_diffs:  # fullmove only: adopt the dumped counter so it is reported once
                game.board.fullmove_number = int(fen.split()[5])
            # stm field consistency
            stm_fen = fen.split()[1]
            if rec["stm"] != stm_fen:
                mm("record.stm_field", gid, ply, fen, "stm field disagrees with the FEN's side to move", stm_fen, rec["stm"])
            board = game.board
            stm = board.turn
            # --- legal moves ---------------------------------------------------
            ref_legal = game.legal_moves()
            got_legal = rec["legal"] if isinstance(rec["legal"], list) else []
            d = _list_diff(ref_legal, got_legal)
            if d:
                mm("legal", gid, ply, fen, d, ref_legal, got_legal)
            # --- observations --------------------------------------------------
            obs = rec["obs"] if isinstance(rec["obs"], dict) else {}
            for c in (chess.WHITE, chess.BLACK):
                cc = R.color_char(c)
                role = "mover" if c == stm else "waiter"
                exp_obs = R.observation(board, c)
                for f, detail, e, g in compare_obs(exp_obs, obs.get(cc)):
                    mm(f"obs.{f}({role})", gid, ply, fen, f"observer={cc}: {detail}", e, g)
            # --- move ----------------------------------------------------------
            move = rec["move"]
            if move not in got_legal:
                mm("move.not_in_dumped_legal", gid, ply, fen, f"move {move} is not in the dump's own legal list")
            if move not in ref_legal:
                mm("move.illegal", gid, ply, fen, f"move {move} is not FoW-legal in the reference; game abandoned",
                   ref_legal, move)
                break
            was_over = game.outcome is not None
            game.push(move, force=True)
            # --- outcome -------------------------------------------------------
            got_o = _norm_outcome(rec["outcome"])
            exp_o = game.outcome
            if outcome_checks and not was_over and got_o != exp_o:
                cat = "outcome"
                if (exp_o and got_o and "draw" in exp_o and "draw" in got_o
                        and got_o["draw"] in game.draw_reasons):
                    cat = "outcome.draw_reason_ordering"
                mm(cat, gid, ply, fen, f"after move {move}; draw conditions holding in reference: "
                   f"{game.draw_reasons}; reference precedence: {list(game.precedence)}",
                   _outcome_str(exp_o), _outcome_str(rec["outcome"]))
                outcome_checks = False
                last_outcome_mismatch = idx
            elif outcome_checks and was_over:
                outcome_checks = False  # reported as game.over_at_start
            if got_o is not None:
                dump_ended = True
        else:
            last = recs[-1]
            if (_norm_outcome(last["outcome"]) is None and max_plies is not None
                    and last_outcome_mismatch != len(recs) - 1):
                mm("game.unterminated", gid, last["ply"], last["fen"],
                   "last record of the game has outcome null although games are capped")
    return rep


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--max-mismatches", type=int, default=20, help="number of mismatches printed in full (default 20)")
    ap.add_argument("--max-plies", type=int, default=400, help="MaxPlies cap of the dumped games (0 = no cap)")
    ap.add_argument("--draw-order", default=None,
                    help="comma-separated draw precedence overriding fow_ref.DRAW_PRECEDENCE")
    a = ap.parse_args(argv)
    try:
        records = load_jsonl(a.path)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    prec = None
    if a.draw_order:
        prec = tuple(s.strip() for s in a.draw_order.split(","))
        if set(prec) != R.DRAW_REASONS:
            print(f"error: --draw-order must be a permutation of {sorted(R.DRAW_REASONS)}", file=sys.stderr)
            return 2
    rep = check_records(records, max_plies=a.max_plies or None, draw_precedence=prec)

    print(f"checked {rep.records} records in {rep.games} games from {a.path}")
    print(f"draw precedence: {list(prec or R.DRAW_PRECEDENCE)}; max plies: {a.max_plies or None}")
    if not rep.mismatches:
        print("OK: no mismatches")
        return 0
    print(f"MISMATCHES: {len(rep.mismatches)}")
    for cat, n in sorted(rep.by_category.items()):
        print(f"  {cat:40s} {n}")
    rule_cats = [c for c in rep.by_category if c != "outcome.draw_reason_ordering"]
    if not rule_cats:
        print("(only draw-reason ordering differences, no rule mismatches)")
    print()
    print(f"first {min(a.max_mismatches, len(rep.mismatches))} mismatches:")
    for m in rep.mismatches[: a.max_mismatches]:
        print(m.format())
    return 1


if __name__ == "__main__":
    sys.exit(main())
