"""Independent Python reference implementation of Fog-of-War chess rules.

Spec: DESIGN.md sections 1-3 (rules, visibility, observation).  This module is
deliberately written without looking at the Rust implementation; it exists to
cross-check it.

python-chess is used for board representation, FEN parsing/printing, making
moves and the plain piece/pawn movement patterns.  Everything where FoW differs
from standard chess is implemented here explicitly:

* castling (FoW: right held + squares strictly between king and rook empty;
  attacked squares do not matter),
* en passant (generated here, with an explicit validity check),
* king capture as the game end, the draw rules, repetition keys,
* visibility and observations.

Squares are python-chess square ints (a1=0, b1=1, ..., h8=63), the same
convention as DESIGN.md.  Moves are UCI strings; castling is the king's
two-square move (e1g1, e1c1, e8g8, e8c8).
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import chess

# ---------------------------------------------------------------------------
# DRAW-REASON PRECEDENCE  (adjust here if the Rust referee orders them
# differently).  If several draw conditions hold right after the same move,
# the first reason in this tuple is reported.  A king capture always takes
# precedence over every draw reason.
DRAW_PRECEDENCE: tuple[str, ...] = ("FiftyMove", "Repetition", "NoLegalMoves", "MaxPlies")
# ---------------------------------------------------------------------------

DRAW_REASONS = frozenset(("FiftyMove", "Repetition", "NoLegalMoves", "MaxPlies"))

KINGSIDE, QUEENSIDE = 0, 1

# (color, side) -> (king home, king destination, rook home, squares strictly
# between king and rook that must be empty)
CASTLING = {
    (chess.WHITE, KINGSIDE): (chess.E1, chess.G1, chess.H1, (chess.F1, chess.G1)),
    (chess.WHITE, QUEENSIDE): (chess.E1, chess.C1, chess.A1, (chess.B1, chess.C1, chess.D1)),
    (chess.BLACK, KINGSIDE): (chess.E8, chess.G8, chess.H8, (chess.F8, chess.G8)),
    (chess.BLACK, QUEENSIDE): (chess.E8, chess.C8, chess.A8, (chess.B8, chess.C8, chess.D8)),
}

STARTING_FEN = chess.STARTING_FEN
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def color_char(color: chess.Color) -> str:
    return "w" if color == chess.WHITE else "b"


def parse_color(c: str) -> chess.Color:
    if c == "w":
        return chess.WHITE
    if c == "b":
        return chess.BLACK
    raise ValueError(f"bad color {c!r}")


# ---------------------------------------------------------------------------
# FEN
# ---------------------------------------------------------------------------

def parse_fen(fen: str) -> chess.Board:
    """Board from FEN (standard, non-Chess960).  The ep field is kept raw."""
    return chess.Board(fen, chess960=False)


def to_fen(board: chess.Board) -> str:
    """FEN with the ep field written after every double push (raw ep square).

    Note: python-chess normalizes the castling field: a right whose king is not
    on e1/e8 or whose rook is not on its corner square is dropped.
    """
    return board.fen(en_passant="fen")


# ---------------------------------------------------------------------------
# Castling
# ---------------------------------------------------------------------------

def has_castling_right(board: chess.Board, color: chess.Color, side: int) -> bool:
    """Whether `color` still holds the [kingside, queenside] right.

    Uses python-chess's cleaned rights, i.e. a right is only held while the
    own king stands on e1/e8 and the own rook on the corner square.  In a game
    played from a consistent FEN this is exactly "king and rook never moved,
    rook not captured" (push() clears the right when the king moves, when
    anything moves from or to the rook's home square).
    """
    _, _, rook_home, _ = CASTLING[(color, side)]
    return bool(board.clean_castling_rights() & chess.BB_SQUARES[rook_home])


def castle_legal(board: chess.Board, color: chess.Color, side: int) -> bool:
    """FoW castling legality, independent of who is to move and of attacks."""
    king_home, _, rook_home, between = CASTLING[(color, side)]
    if not has_castling_right(board, color, side):
        return False
    # Redundant with the cleaned right, but explicit:
    if board.piece_at(king_home) != chess.Piece(chess.KING, color):
        return False
    if board.piece_at(rook_home) != chess.Piece(chess.ROOK, color):
        return False
    return all(board.piece_at(sq) is None for sq in between)


def castling_moves(board: chess.Board, color: chess.Color) -> list[chess.Move]:
    out = []
    for side in (KINGSIDE, QUEENSIDE):
        if castle_legal(board, color, side):
            king_home, king_to, _, _ = CASTLING[(color, side)]
            out.append(chess.Move(king_home, king_to))
    return out


# ---------------------------------------------------------------------------
# En passant
# ---------------------------------------------------------------------------

def ep_victim_square(board: chess.Board) -> int | None:
    """Square of the pawn that just double-pushed (the one capturable e.p.),
    or None if the raw ep square is absent or inconsistent.

    Consistency (stricter than python-chess, which does not look at the
    victim): the ep square is on rank 6 (white to move) / rank 3 (black to
    move), it is empty, and an enemy pawn stands directly beyond it.
    """
    ep = board.ep_square
    if ep is None:
        return None
    us = board.turn
    if us == chess.WHITE:
        if chess.square_rank(ep) != 5:
            return None
        victim = ep - 8
    else:
        if chess.square_rank(ep) != 2:
            return None
        victim = ep + 8
    if board.piece_at(ep) is not None:
        return None
    if board.piece_at(victim) != chess.Piece(chess.PAWN, not us):
        return None
    return victim


def ep_moves(board: chess.Board) -> list[chess.Move]:
    """En-passant captures available to the side to move (FoW-legal)."""
    victim = ep_victim_square(board)
    if victim is None:
        return []
    us = board.turn
    out = []
    for df in (-1, 1):
        f = chess.square_file(victim) + df
        if 0 <= f <= 7:
            sq = chess.square(f, chess.square_rank(victim))
            if board.piece_at(sq) == chess.Piece(chess.PAWN, us):
                out.append(chess.Move(sq, board.ep_square))
    return out


def has_ep_capture(board: chess.Board) -> bool:
    return bool(ep_moves(board))


# ---------------------------------------------------------------------------
# Move generation
# ---------------------------------------------------------------------------

def _piece_moves(board: chess.Board, color: chess.Color) -> list[chess.Move]:
    """Normal moves (no castling, no en passant) of `color` as if it were to
    move: python-chess pseudo-legal generation with castling rights and the
    ep square removed.  Includes captures of the enemy king."""
    b = board.copy(stack=False)
    b.turn = color
    b.ep_square = None
    b.castling_rights = chess.BB_EMPTY
    return list(b.generate_pseudo_legal_moves())


def moves_for_objs(board: chess.Board, color: chess.Color) -> list[chess.Move]:
    """FoW-legal moves of `color` as if `color` were to move.  En passant only
    if `color` actually is the side to move."""
    moves = _piece_moves(board, color) + castling_moves(board, color)
    if color == board.turn:
        moves += ep_moves(board)
    return moves


def moves_for(board: chess.Board, color: chess.Color) -> list[str]:
    return sorted(m.uci() for m in moves_for_objs(board, color))


def legal_moves(board: chess.Board) -> list[str]:
    """FoW-legal moves of the side to move, UCI, sorted."""
    return moves_for(board, board.turn)


def is_king_capture(board: chess.Board, move: chess.Move) -> bool:
    target = board.piece_at(move.to_square)
    return target is not None and target.piece_type == chess.KING and target.color != board.turn


# ---------------------------------------------------------------------------
# Visibility and observation (DESIGN.md sections 2 and 3)
# ---------------------------------------------------------------------------

def visible(board: chess.Board, color: chess.Color) -> set[int]:
    """visible(p, c) per DESIGN.md section 2:

    own squares  U  destinations of the legal moves `color` would have if it
    were to move (en passant only when it actually is to move)  U  [extra rule]
    the square of the enemy pawn capturable en passant, when `color` is to move
    and has an en-passant capture.
    """
    vis = set(chess.SquareSet(board.occupied_co[color]))
    for m in moves_for_objs(board, color):
        vis.add(m.to_square)
    if color == board.turn and ep_moves(board):
        vis.add(ep_victim_square(board))
    return vis


def observation(board: chess.Board, color: chess.Color) -> dict:
    vis = visible(board, color)
    pieces = {}
    for sq in vis:
        p = board.piece_at(sq)
        if p is not None:
            pieces[chess.square_name(sq)] = p.symbol()
    ep = None
    if color == board.turn and ep_moves(board):
        ep = chess.square_name(board.ep_square)
    return {
        "visible": sorted(chess.square_name(sq) for sq in vis),
        "pieces": dict(sorted(pieces.items())),
        "own_castling": [has_castling_right(board, color, KINGSIDE), has_castling_right(board, color, QUEENSIDE)],
        "castle_legal": [castle_legal(board, color, KINGSIDE), castle_legal(board, color, QUEENSIDE)],
        "ep": ep,
    }


class FogAccessError(Exception):
    """legal_moves_from_observation needed to know the contents of a square
    that is not visible (would falsify the DESIGN.md section 3 invariant)."""


_KNIGHT_D = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_KING_D = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_ROOK_D = ((1, 0), (0, 1), (-1, 0), (0, -1))
_BISHOP_D = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def legal_moves_from_observation(obs: dict, color: chess.Color, strict: bool = True) -> list[str]:
    """Legal moves of `color` computed from its observation only (assuming
    `color` is the side to move; for the non-mover it yields its as-if-to-move
    moves, since obs["ep"] is then None).

    Independent mini move generator: own pieces and visible enemy pieces come
    from obs["pieces"], emptiness from obs["visible"].  Non-pawn moves never
    need fog squares (strict=True raises FogAccessError if they would); pawn
    pushes require "visible and empty", pawn captures a visible enemy piece,
    castling uses castle_legal, en passant uses obs["ep"].
    """
    vis = {chess.parse_square(s) for s in obs["visible"]}
    pieces = {chess.parse_square(s): chess.Piece.from_symbol(c) for s, c in obs["pieces"].items()}

    def onboard(f, r):
        return 0 <= f <= 7 and 0 <= r <= 7

    def known(sq):
        """'own' / 'enemy' / None (empty) for a visible square; raises/returns
        'fog' for a hidden one."""
        if sq not in vis:
            if strict:
                raise FogAccessError(chess.square_name(sq))
            return "fog"
        p = pieces.get(sq)
        if p is None:
            return None
        return "own" if p.color == color else "enemy"

    out: list[str] = []

    def add(frm, to, promo_rank=None):
        if promo_rank is not None and chess.square_rank(to) == promo_rank:
            for pc in "qrbn":
                out.append(chess.square_name(frm) + chess.square_name(to) + pc)
        else:
            out.append(chess.square_name(frm) + chess.square_name(to))

    fwd = 1 if color == chess.WHITE else -1
    start_rank = 1 if color == chess.WHITE else 6
    promo_rank = 7 if color == chess.WHITE else 0
    ep_sq = chess.parse_square(obs["ep"]) if obs.get("ep") else None

    for sq, p in pieces.items():
        if p.color != color:
            continue
        f, r = chess.square_file(sq), chess.square_rank(sq)
        kind = p.piece_type
        if kind in (chess.KNIGHT, chess.KING):
            for df, dr in (_KNIGHT_D if kind == chess.KNIGHT else _KING_D):
                if onboard(f + df, r + dr):
                    t = chess.square(f + df, r + dr)
                    if t in pieces and pieces[t].color == color:
                        continue  # own piece (always known)
                    k = known(t)
                    if k in (None, "enemy"):
                        add(sq, t)
        elif kind in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            dirs = {chess.BISHOP: _BISHOP_D, chess.ROOK: _ROOK_D, chess.QUEEN: _ROOK_D + _BISHOP_D}[kind]
            for df, dr in dirs:
                ff, rr = f + df, r + dr
                while onboard(ff, rr):
                    t = chess.square(ff, rr)
                    k = known(t)
                    if k == "own" or k == "fog":
                        break
                    add(sq, t)
                    if k == "enemy":
                        break
                    ff, rr = ff + df, rr + dr
        elif kind == chess.PAWN:
            if onboard(f, r + fwd):
                one = chess.square(f, r + fwd)
                if one in vis and one not in pieces:
                    add(sq, one, promo_rank)
                    if r == start_rank and onboard(f, r + 2 * fwd):
                        two = chess.square(f, r + 2 * fwd)
                        if two in vis and two not in pieces:
                            add(sq, two)
            for df in (-1, 1):
                if onboard(f + df, r + fwd):
                    t = chess.square(f + df, r + fwd)
                    if t in pieces and pieces[t].color != color:
                        add(sq, t, promo_rank)
                    elif t == ep_sq:
                        add(sq, t)
    for side in (KINGSIDE, QUEENSIDE):
        if obs["castle_legal"][side]:
            king_home, king_to, _, _ = CASTLING[(color, side)]
            out.append(chess.square_name(king_home) + chess.square_name(king_to))
    return sorted(out)


# ---------------------------------------------------------------------------
# Repetition key
# ---------------------------------------------------------------------------

def castling_string(board: chess.Board) -> str:
    s = ""
    for color, k, q in ((chess.WHITE, "K", "Q"), (chess.BLACK, "k", "q")):
        if has_castling_right(board, color, KINGSIDE):
            s += k
        if has_castling_right(board, color, QUEENSIDE):
            s += q
    return s or "-"


def rep_key(board: chess.Board) -> tuple:
    """Full-position key for threefold repetition: placement, side to move,
    castling rights, and the ep square only if the side to move can actually
    capture en passant (FoW-legally)."""
    ep = board.ep_square if has_ep_capture(board) else None
    return (board.board_fen(), board.turn, castling_string(board), ep)


# ---------------------------------------------------------------------------
# Referee
# ---------------------------------------------------------------------------

class IllegalMove(ValueError):
    pass


class GameOver(RuntimeError):
    pass


def outcome_win(color: chess.Color) -> dict:
    return {"winner": color_char(color)}


def outcome_draw(reason: str) -> dict:
    assert reason in DRAW_REASONS, reason
    return {"draw": reason}


class RefGame:
    """Minimal FoW referee.

    * push(uci) validates FoW legality, makes the move, then adjudicates:
      king captured -> {"winner": mover}; otherwise the draw conditions that
      hold (`self.draw_reasons`, all of them) are ordered by the precedence
      tuple and the first is the outcome.
    * The plies counter counts plies played in this game (0 at the start FEN),
      max_plies (None = no cap) applies to it.
    * Repetition counts occurrences of rep_key() over the whole game,
      including the starting position.
    * The starting position is also adjudicated (FiftyMove if its halfmove
      clock is already >= 100, NoLegalMoves, MaxPlies if max_plies == 0).
    """

    def __init__(self, fen: str = STARTING_FEN, max_plies: int | None = None,
                 draw_precedence: Iterable[str] | None = None):
        self.start_fen = fen
        self.board = parse_fen(fen)
        self.max_plies = max_plies
        self.draw_precedence = tuple(draw_precedence) if draw_precedence is not None else None
        self.moves: list[str] = []
        self.ply = 0
        self.rep_counts: Counter = Counter()
        self.rep_counts[rep_key(self.board)] += 1
        self.outcome: dict | None = None
        self.draw_reasons: list[str] = []
        self._adjudicate(king_captured=False, mover=None)

    @property
    def precedence(self) -> tuple[str, ...]:
        return self.draw_precedence if self.draw_precedence is not None else DRAW_PRECEDENCE

    def legal_moves(self) -> list[str]:
        return legal_moves(self.board)

    def fen(self) -> str:
        return to_fen(self.board)

    def observation(self, color: chess.Color) -> dict:
        return observation(self.board, color)

    def draw_conditions(self) -> list[str]:
        """All draw conditions holding in the current position (unordered
        semantics; returned in precedence order)."""
        held = []
        if self.board.halfmove_clock >= 100:
            held.append("FiftyMove")
        if self.rep_counts[rep_key(self.board)] >= 3:
            held.append("Repetition")
        if not self.legal_moves():
            held.append("NoLegalMoves")
        if self.max_plies is not None and self.ply >= self.max_plies:
            held.append("MaxPlies")
        prec = self.precedence
        return sorted(held, key=lambda r: prec.index(r) if r in prec else len(prec))

    def _adjudicate(self, king_captured: bool, mover) -> None:
        if king_captured:
            self.outcome = outcome_win(mover)
            self.draw_reasons = []
            return
        self.draw_reasons = self.draw_conditions()
        self.outcome = outcome_draw(self.draw_reasons[0]) if self.draw_reasons else None

    def push(self, uci: str, force: bool = False) -> dict | None:
        """Play `uci`.  Raises GameOver if the game already ended (unless
        force=True, used by the dump checker to keep replaying after a
        disagreement), IllegalMove if not FoW-legal.  Returns the outcome."""
        if self.outcome is not None and not force:
            raise GameOver(f"game already over: {self.outcome}")
        if uci not in self.legal_moves():
            raise IllegalMove(f"{uci} is not legal in {self.fen()}")
        move = chess.Move.from_uci(uci)
        mover = self.board.turn
        king_captured = is_king_capture(self.board, move)
        self.board.push(move)
        self.moves.append(uci)
        self.ply += 1
        self.rep_counts[rep_key(self.board)] += 1
        self._adjudicate(king_captured, mover)
        return self.outcome

    def resync(self, fen: str) -> None:
        """Replace the current position by `fen` (checker use, after a FEN
        disagreement), keeping ply count and repetition history."""
        self.rep_counts[rep_key(self.board)] -= 1
        self.board = parse_fen(fen)
        self.rep_counts[rep_key(self.board)] += 1


# ---------------------------------------------------------------------------
# Perft
# ---------------------------------------------------------------------------

def perft(board: chess.Board, depth: int) -> int:
    """Leaves of the FoW move tree of the given depth.

    A position right after a king capture is a terminal leaf: it counts as one
    leaf and is not expanded, whatever the remaining depth.  A non-terminal
    position without legal moves contributes 0 (as in standard perft).  The
    50-move rule and repetition are ignored.
    """
    if depth == 0:
        return 1
    moves = moves_for_objs(board, board.turn)
    if depth == 1:
        return len(moves)
    total = 0
    for m in moves:
        if is_king_capture(board, m):
            total += 1
            continue
        child = board.copy(stack=False)
        child.push(m)
        total += perft(child, depth - 1)
    return total


def perft_divide(board: chess.Board, depth: int) -> dict[str, int]:
    out = {}
    for m in moves_for_objs(board, board.turn):
        if depth <= 1 or is_king_capture(board, m):
            out[m.uci()] = 1
        else:
            child = board.copy(stack=False)
            child.push(m)
            out[m.uci()] = perft(child, depth - 1)
    return dict(sorted(out.items()))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="FoW reference perft")
    ap.add_argument("depth", type=int)
    ap.add_argument("--fen", default=STARTING_FEN)
    ap.add_argument("--divide", action="store_true")
    a = ap.parse_args()
    bd = parse_fen(a.fen)
    if a.divide:
        d = perft_divide(bd, a.depth)
        for k, v in d.items():
            print(k, v)
        print("total", sum(d.values()))
    else:
        print(perft(bd, a.depth))
