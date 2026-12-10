"""Compact game storage and token-stream training data for the sequence model.

Storage: zero redundancy
------------------------
A games directory holds ``meta.json`` and ``games.npz``
(``np.savez_compressed``). Only what cannot be recomputed is stored:

* per game (G): ``plies`` uint16 (the game boundaries), ``game_index``
  int64 (source id: train/validation split and provenance), ``white`` /
  ``black`` uint8 (index into ``meta["specs"]``, the teachers);
* per decision (N = sum of plies; game-major, ply order — one decision per
  ply, by the side to move): ``action`` uint16 (the move played, as a 4672
  action in the **mover's** orientation), ``value`` float32 (the teacher's
  value estimate, NaN if none), ``random_move`` uint8 (opening
  randomisation), ``policy_count`` uint16;
* per teacher-policy entry (P = sum of ``policy_count``): ``policy_action``
  uint16, ``policy_prob`` float32 — the teacher's policy restricted to its
  non-zero entries (sparse). Sources without a teacher policy (human games)
  omit the three policy arrays: the target is the move played;
* only when the board does not decide every game (human games: resignations,
  timeouts, agreed draws), ``result`` int8 (White's view) and
  ``termination`` uint8 (:data:`TERMINATIONS`).

Everything else is derived on load by replaying the move lists in Rust
(:func:`fogchess.replay_games`): both players' token streams, the legal
actions of every decision (from the mover's observation alone), the
outcome, and the **hidden-board label** (the true board — a training target
of the belief head, never an input). ``meta.json`` keeps the ply cap
(needed to replay max-plies draws), the teacher specs, the provenance and,
as a checksum, the White/Black/draw counts the replay must reproduce.

Converters: :func:`convert_imitation` (``fogchess.nn`` imitation shards,
e.g. the Round 2 E5/E4 data: 55.6 MB → ~3 MB) and :func:`convert_human`
(the chess.com JSONL of ``docs/HUMAN_GAMES.md``). CLI::

    python -m fogchess.seq.data imitation /path/to/runs/data/e5e4_v2 runs/games/e5e4_v2
    python -m fogchess.seq.data human /path/to/chesscom_fow.jsonl runs/games/human

Training data
-------------
:func:`load_seq_data` loads games directories into a :class:`SeqData`:
token streams (one per player and game: stream ``2·g + colour``) and per
decision the stream, the index of its step token, the targets and labels.
:func:`collate` builds a batch of whole streams; one forward pass gives
every decision of every stream in the batch.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

import fogchess as fc

FORMAT = "fogchess-games"
FORMAT_VERSION = 1
META_FILE = "meta.json"
GAMES_FILE = "games.npz"
#: ``termination`` codes (human games).
TERMINATIONS = ("board", "resign", "timeout", "draw", "unknown")
PAD_TYPE = 4  # token type of padding rows (after every real token)

PathLike = Union[str, os.PathLike]


# --------------------------------------------------------------------------
# Writing / converting
# --------------------------------------------------------------------------


def write_games(directory: PathLike, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> int:
    """Writes ``games.npz`` + ``meta.json``; returns the npz size in bytes."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / GAMES_FILE, **arrays)
    meta = {"format": FORMAT, "format_version": FORMAT_VERSION, **meta}
    meta["bytes"] = os.path.getsize(d / GAMES_FILE)
    (d / META_FILE).write_text(json.dumps(meta, indent=2))
    return meta["bytes"]


def _results_summary(result: np.ndarray) -> Dict[str, int]:
    return {
        "white_wins": int((result > 0).sum()),
        "black_wins": int((result < 0).sum()),
        "draws": int((result == 0).sum()),
    }


def convert_imitation(src: PathLike, dst: PathLike, max_games: Optional[int] = None) -> Dict[str, Any]:
    """Converts ``fogchess.nn`` imitation shards (``meta.json`` +
    ``shard_*.npz``) to the compact format. Verifies by replay that the
    recorded moves reproduce every game's length, result and reason, and
    the recorded legal sets and hidden labels; raises ``ValueError``
    otherwise (then regenerate the data with the specs and seeds of the
    source ``meta.json``)."""
    from ..nn.data import read_meta

    src = Path(src)
    meta = read_meta(src)
    max_plies = int(meta["args"]["max_plies"])
    files = [src / s["file"] for s in meta["shards"]] or sorted(src.glob("shard_*.npz"))
    cols: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "plies", "game_index", "white", "black", "action", "value", "random_move",
        "policy_count", "policy_action", "policy_prob")}
    results: List[np.ndarray] = []
    n_games = 0
    for f in files:
        if max_games is not None and n_games >= max_games:
            break
        with np.load(f) as z:
            a = {k: z[k] for k in ("game", "ply", "action", "value", "random_move", "legal_offsets",
                                   "legal_actions", "legal_probs", "hidden_label", "hidden_mask",
                                   "game_index", "game_white", "game_black", "game_plies",
                                   "game_result", "game_reason")}
        gi = a["game_index"]
        keep = gi.size if max_games is None else min(gi.size, max_games - n_games)
        n_rec = int(a["game_plies"][:keep].astype(np.int64).sum())
        # Records are game-major in ply order: check, since the format relies on it.
        exp_game = np.repeat(gi[:keep], a["game_plies"][:keep])
        exp_ply = np.concatenate([np.arange(p) for p in a["game_plies"][:keep]]) if keep else np.zeros(0)
        if not (np.array_equal(a["game"][:n_rec], exp_game) and np.array_equal(a["ply"][:n_rec], exp_ply)):
            raise ValueError(f"{f}: records are not in game/ply order")
        offs = np.concatenate([[0], np.cumsum(a["game_plies"][:keep].astype(np.int64))])
        r = fc.replay_games(a["action"][:n_rec].astype(np.int64), offs, max_plies=max_plies)
        for k_rep, k_src in (("game_plies", "game_plies"), ("game_result", "game_result"), ("game_reason", "game_reason")):
            if not np.array_equal(r[k_rep], a[k_src][:keep]):
                raise ValueError(f"{f}: replay does not reproduce {k_src}; regenerate the data")
        lo = a["legal_offsets"]
        if not (np.array_equal(r["legal_offsets"], lo[: n_rec + 1]) and
                np.array_equal(r["legal_actions"], a["legal_actions"][: lo[n_rec]]) and
                np.array_equal(r["hidden_label"], a["hidden_label"][:n_rec]) and
                np.array_equal(r["hidden_mask"], a["hidden_mask"][:n_rec])):
            raise ValueError(f"{f}: replay does not reproduce the legal sets / labels")
        probs = a["legal_probs"][: lo[n_rec]]
        acts = a["legal_actions"][: lo[n_rec]]
        nz = probs > 0
        rows = np.repeat(np.arange(n_rec), np.diff(lo[: n_rec + 1]))
        cols["policy_count"].append(np.bincount(rows[nz], minlength=n_rec).astype(np.uint16))
        cols["policy_action"].append(acts[nz].astype(np.uint16))
        cols["policy_prob"].append(probs[nz].astype(np.float32))
        cols["plies"].append(a["game_plies"][:keep].astype(np.uint16))
        cols["game_index"].append(gi[:keep].astype(np.int64))
        cols["white"].append(a["game_white"][:keep].astype(np.uint8))
        cols["black"].append(a["game_black"][:keep].astype(np.uint8))
        cols["action"].append(a["action"][:n_rec].astype(np.uint16))
        cols["value"].append(a["value"][:n_rec].astype(np.float32))
        cols["random_move"].append(a["random_move"][:n_rec].astype(np.uint8))
        results.append(a["game_result"][:keep])
        n_games += keep
    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    res = np.concatenate(results)
    out_meta = {
        "source": {"kind": "imitation", "path": str(src), "format_version": meta.get("format_version"),
                   "args": meta.get("args")},
        "start": "startpos",
        "max_plies": max_plies,
        "specs": list(meta["specs"]),
        "agent_names": list(meta.get("agent_names", [])),
        "teacher_policy": True,
        "result_stored": False,
        "games": int(arrays["plies"].size),
        "decisions": int(arrays["action"].size),
        "results": _results_summary(res),
    }
    out_meta["bytes"] = write_games(dst, arrays, out_meta)
    return out_meta


def convert_human(src: PathLike, dst: PathLike) -> Dict[str, Any]:
    """Converts the chess.com JSONL (``docs/HUMAN_GAMES.md``: UCI moves,
    result, termination) to the compact format: no teacher policy (the
    target is the human move), no value estimate, the result and
    termination stored (games often end off the board). Every game is
    replayed (no ply cap); a king capture must end the game with the
    recorded result."""
    plies, gidx, actions, result, term = [], [], [], [], []
    with open(src) as f:
        for line in f:
            g = json.loads(line)
            game = fc.Game()
            acts = []
            for u in g["moves"]:
                mover = game.turn
                obs = game.observation(mover)
                acts.append(obs.move_to_action(u))
                game.push(u)
            res = {"1-0": 1, "0-1": -1}.get(g["result"], 0)
            t = g.get("termination", "unknown")
            t = "board" if t == "king_capture" else t
            if t == "board" and (game.outcome is None or game.outcome.score_for(0) != (res + 1) / 2):
                raise ValueError(f"game {g['idx']}: king capture does not reproduce the result")
            plies.append(len(acts))
            gidx.append(int(g["idx"]))
            actions.extend(acts)
            result.append(res)
            term.append(TERMINATIONS.index(t) if t in TERMINATIONS else TERMINATIONS.index("unknown"))
    arrays = {
        "plies": np.asarray(plies, np.uint16),
        "game_index": np.asarray(gidx, np.int64),
        "white": np.zeros(len(plies), np.uint8),
        "black": np.zeros(len(plies), np.uint8),
        "action": np.asarray(actions, np.uint16),
        "value": np.full(len(actions), np.nan, np.float32),
        "random_move": np.zeros(len(actions), np.uint8),
        "result": np.asarray(result, np.int8),
        "termination": np.asarray(term, np.uint8),
    }
    meta = {
        "source": {"kind": "human", "path": str(src)},
        "start": "startpos",
        "max_plies": None,
        "specs": ["human"],
        "agent_names": ["human (chess.com)"],
        "teacher_policy": False,
        "result_stored": True,
        "terminations": list(TERMINATIONS),
        "games": len(plies),
        "decisions": len(actions),
        "results": _results_summary(arrays["result"]),
    }
    meta["bytes"] = write_games(dst, arrays, meta)
    return meta


def read_games(directory: PathLike) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    d = Path(directory)
    meta = json.loads((d / META_FILE).read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{d}: not a {FORMAT} directory")
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{d}: unsupported format version {meta.get('format_version')}")
    with np.load(d / GAMES_FILE) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, meta


# --------------------------------------------------------------------------
# Loading: replay -> token streams + targets
# --------------------------------------------------------------------------


@dataclass
class SeqData:
    """Token streams and per-decision targets of one or more games
    directories (numpy, in memory). Stream ``s = 2·g + c`` is colour ``c``'s
    view of game ``g`` (``g`` = row in the per-game arrays)."""

    tokens: np.ndarray            # int16 (T, 8) token rows (fogchess.TOKEN_FIELD_NAMES)
    stream_offsets: np.ndarray    # int64 (S+1,)
    # per decision (N)
    decision_stream: np.ndarray   # int64
    decision_token: np.ndarray    # int32, step-token index inside its stream
    color: np.ndarray             # uint8
    ply: np.ndarray               # uint16
    game: np.ndarray              # int64, row of the game
    action: np.ndarray            # int64, move played
    legal_offsets: np.ndarray     # int64 (N+1,)
    legal_actions: np.ndarray     # int16
    policy_offsets: np.ndarray    # int64 (N+1,), teacher policy (sparse; one-hot of the move without one)
    policy_actions: np.ndarray    # int16
    policy_probs: np.ndarray      # float32
    value: np.ndarray             # float32 teacher value estimate (NaN if none)
    outcome: np.ndarray           # int8 result for the mover (+1/0/-1)
    value_weight: np.ndarray      # float32 weight of the value loss (0: timeouts)
    random_move: np.ndarray       # uint8
    hidden_label: np.ndarray      # uint8 (N, 64) TRUE board (label only)
    hidden_mask: np.ndarray       # uint64 (N,) not-visible squares
    # per game (G)
    game_index: np.ndarray        # int64 source game id (+ directory offset)
    game_source: np.ndarray       # uint8 index into `sources`
    game_result: np.ndarray       # int8 White's view
    sources: List[str] = field(default_factory=list)
    metas: List[Dict[str, Any]] = field(default_factory=list)
    # per stream, the decisions in ply order (filled by __post_init__)
    stream_decisions: List[np.ndarray] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        order = np.lexsort((self.ply, self.decision_stream))
        counts = np.bincount(self.decision_stream, minlength=self.num_streams)
        self.stream_decisions = np.split(order, np.cumsum(counts)[:-1])

    def __len__(self) -> int:
        return int(self.action.size)

    @property
    def num_streams(self) -> int:
        return int(self.stream_offsets.size - 1)

    @property
    def num_games(self) -> int:
        return int(self.game_index.size)

    def stream_lengths(self) -> np.ndarray:
        return np.diff(self.stream_offsets)

    def stream_tokens(self, s: int) -> np.ndarray:
        return self.tokens[self.stream_offsets[s]: self.stream_offsets[s + 1]]

    def split_by_game(self, val_frac: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Stream indices ``(train, val)``, every game wholly in one part.
        The held-out games are chosen exactly like
        ``fogchess.nn.data.FogData.split_by_game`` on the same game ids, so
        a converted imitation directory gets the ResNets' split."""
        games = np.unique(self.game_index)
        rng = np.random.default_rng(seed)
        n_val = int(round(val_frac * games.size))
        if val_frac > 0:
            n_val = max(1, min(n_val, games.size - 1))
        val_games = rng.choice(games, size=n_val, replace=False) if n_val else np.array([], games.dtype)
        is_val_game = np.isin(self.game_index, val_games)
        streams = np.arange(self.num_streams)
        is_val = is_val_game[streams // 2]
        return streams[~is_val], streams[is_val]

    def decisions_of(self, streams: np.ndarray) -> np.ndarray:
        return np.concatenate([self.stream_decisions[s] for s in streams]) if len(streams) else np.zeros(0, np.int64)


def load_seq_data(
    directories: Union[PathLike, Sequence[PathLike]],
    max_games: Optional[int] = None,
    timeout_value_weight: float = 0.0,
) -> SeqData:
    """Loads and replays games directories. ``max_games`` keeps the first
    games of each directory. Game ids of later directories are shifted past
    the earlier ones'. ``timeout_value_weight`` is the value-loss weight of
    games lost on time (human data)."""
    if isinstance(directories, (str, os.PathLike)):
        directories = [directories]
    parts = []
    id_base = 0
    sources: List[str] = []
    metas = []
    for si, d in enumerate(directories):
        a, meta = read_games(d)
        metas.append(meta)
        sources.append(str(d))
        if meta.get("start", "startpos") != "startpos":
            raise ValueError(f"{d}: only games from the standard start are supported")
        g_keep = a["plies"].size if max_games is None else min(int(max_games), a["plies"].size)
        plies = a["plies"][:g_keep].astype(np.int64)
        offs = np.concatenate([[0], np.cumsum(plies)])
        n = int(offs[-1])
        r = fc.replay_games(a["action"][:n].astype(np.int64), offs, max_plies=meta.get("max_plies"))
        if not np.array_equal(r["game_plies"], plies):
            raise ValueError(f"{d}: replay ended games early (bad move lists or ply cap)")
        if meta.get("result_stored"):
            result = a["result"][:g_keep].astype(np.int8)
            decided = r["game_reason"] > 0
            if not np.array_equal(result[decided], r["game_result"][decided]):
                raise ValueError(f"{d}: stored results disagree with the board")
            term = a["termination"][:g_keep]
        else:
            if (r["game_reason"] == 0).any():
                raise ValueError(f"{d}: unfinished games without a stored result")
            result = r["game_result"].astype(np.int8)
            term = np.zeros(g_keep, np.uint8)
            if max_games is None and _results_summary(result) != meta.get("results", _results_summary(result)):
                raise ValueError(f"{d}: replayed results differ from the meta.json checksum")
        if "policy_count" in a:
            pc = a["policy_count"][:n].astype(np.int64)
            p_end = int(pc.sum())
            p_off = np.concatenate([[0], np.cumsum(pc)])
            p_act = a["policy_action"][:p_end].astype(np.int16)
            p_prob = a["policy_prob"][:p_end].astype(np.float32)
        else:
            p_off = np.arange(n + 1, dtype=np.int64)
            p_act = a["action"][:n].astype(np.int16)
            p_prob = np.ones(n, np.float32)
        color = r["color"]
        g_res = result[r["game"]]
        outcome = np.where(color == 0, g_res, -g_res).astype(np.int8)
        vw = np.ones(n, np.float32)
        timeout = TERMINATIONS.index("timeout")
        vw[term[r["game"]] == timeout] = timeout_value_weight
        game_ids = a["game_index"][:g_keep].astype(np.int64)
        parts.append(dict(
            tokens=r["tokens"].astype(np.int16), stream_offsets=r["stream_offsets"],
            decision_stream=r["decision_stream"], decision_token=r["decision_token"], color=color,
            ply=r["ply"], game=r["game"], action=a["action"][:n].astype(np.int64),
            legal_offsets=r["legal_offsets"], legal_actions=r["legal_actions"],
            policy_offsets=p_off, policy_actions=p_act, policy_probs=p_prob,
            value=a["value"][:n].astype(np.float32), outcome=outcome, value_weight=vw,
            random_move=a["random_move"][:n].astype(np.uint8),
            hidden_label=r["hidden_label"].reshape(n, 64), hidden_mask=r["hidden_mask"],
            game_index=game_ids + id_base, game_source=np.full(g_keep, si, np.uint8), game_result=result,
        ))
        id_base += int(game_ids.max()) + 1 if g_keep else 0
    if not parts:
        raise ValueError("no games directories given")
    if np.abs(np.concatenate([p["tokens"][:, 1] for p in parts])).max(initial=0) > np.iinfo(np.int16).max:
        raise ValueError("ply too large for int16 token storage")
    return _merge(parts, sources, metas)


def _merge(parts: List[Dict[str, np.ndarray]], sources: List[str], metas: List[Dict[str, Any]]) -> SeqData:
    def cat(k):
        return np.concatenate([p[k] for p in parts])

    def cat_offsets(k):
        out, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            out.append(p[k][1:].astype(np.int64) + base)
            base += int(p[k][-1])
        return np.concatenate(out)

    stream_base = np.cumsum([0] + [p["stream_offsets"].size - 1 for p in parts[:-1]])
    game_base = np.cumsum([0] + [p["game_index"].size for p in parts[:-1]])
    return SeqData(
        tokens=cat("tokens"),
        stream_offsets=cat_offsets("stream_offsets"),
        decision_stream=np.concatenate([p["decision_stream"] + b for p, b in zip(parts, stream_base)]),
        decision_token=cat("decision_token"),
        color=cat("color"), ply=cat("ply"),
        game=np.concatenate([p["game"] + b for p, b in zip(parts, game_base)]),
        action=cat("action"),
        legal_offsets=cat_offsets("legal_offsets"), legal_actions=cat("legal_actions"),
        policy_offsets=cat_offsets("policy_offsets"), policy_actions=cat("policy_actions"),
        policy_probs=cat("policy_probs"),
        value=cat("value"), outcome=cat("outcome"), value_weight=cat("value_weight"),
        random_move=cat("random_move"), hidden_label=cat("hidden_label"), hidden_mask=cat("hidden_mask"),
        game_index=cat("game_index"), game_source=cat("game_source"), game_result=cat("game_result"),
        sources=sources, metas=metas,
    )


# --------------------------------------------------------------------------
# Batches
# --------------------------------------------------------------------------


def slot_indices(tokens: np.ndarray, decision_tokens: np.ndarray) -> np.ndarray:
    """For each decision (step-token index ``t`` in a stream of token rows),
    the index of the latest square token of each oriented square at or
    before ``t`` (``-1`` if none yet): int64 ``(D, 64)``. A pure index
    structure over the tokens (the model reads the trunk state there)."""
    t_len = tokens.shape[0]
    is_sq = tokens[:, 0] == 0
    pos = np.full((t_len, 64), -1, np.int64)
    idx = np.flatnonzero(is_sq)
    pos[idx, tokens[idx, 2].astype(np.int64)] = idx
    np.maximum.accumulate(pos, axis=0, out=pos)
    return pos[np.asarray(decision_tokens, np.int64)]


def prev_same_square(tokens: np.ndarray) -> np.ndarray:
    """For each token row of a stream, the index of the previous square
    token about the same oriented square (``-1`` for the first one and for
    step tokens): int64 ``(T,)``. An index structure over the tokens like
    :func:`slot_indices` (``SeqConfig.square_link``)."""
    prev = np.full(tokens.shape[0], -1, np.int64)
    idx = np.flatnonzero(tokens[:, 0] == 0)
    if idx.size:
        sq = tokens[idx, 2].astype(np.int64)
        order = np.lexsort((idx, sq))
        si, ss = idx[order], sq[order]
        same = np.concatenate([[False], ss[1:] == ss[:-1]])
        prev[si] = np.where(same, np.concatenate([[-1], si[:-1]]), -1)
    return prev


def unpack_mask64(m: np.ndarray) -> np.ndarray:
    """uint64 bitboards → bool ``(N, 64)`` (bit i → column i)."""
    b = np.ascontiguousarray(m, dtype="<u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(b, axis=1, bitorder="little").astype(bool)


def _ranges(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    lengths = (ends - starts).astype(np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    first = np.repeat(starts.astype(np.int64) - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
    return first + np.arange(total, dtype=np.int64)


def collate(data: SeqData, streams: Sequence[int], value_blend: float = 0.0,
            max_decisions: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
    """A batch of whole streams:

    * ``tokens`` int64 (B, T, 8), padded with rows of type ``PAD_TYPE``
      (after every real token, so causal attention never sees them);
    * ``prev`` int64 (B, T): :func:`prev_same_square` (-1 on padding);
    * ``lengths`` int64 (B,);
    * per decision (N_b, ordered by stream then ply): ``dec_b`` (row),
      ``dec_t`` (step-token index), ``slots`` int64 (N_b, 64)
      (:func:`slot_indices`), ``policy_target`` float32 / ``legal_mask``
      bool (N_b, 4672), ``action``, ``value_target`` (0 win / 1 draw /
      2 loss), ``value_weight``, ``value_soft`` (only with
      ``value_blend > 0``), ``belief_target`` int64 / ``belief_mask`` bool
      (N_b, 8, 8) (hidden squares only), ``decision`` (global ids).

    ``max_decisions``: keep at most that many decisions per stream (a
    random subset; the forward pass still covers the whole stream).
    """
    streams = np.asarray(streams, np.int64)
    b = streams.size
    lens = data.stream_lengths()[streams]
    t_max = int(lens.max())
    toks = np.zeros((b, t_max, fc.TOKEN_FIELDS), np.int64)
    toks[:, :, 0] = PAD_TYPE
    prev = np.full((b, t_max), -1, np.int64)
    dec_list, dec_b, slots = [], [], []
    for i, s in enumerate(streams):
        st = data.stream_tokens(int(s))
        toks[i, : st.shape[0]] = st
        prev[i, : st.shape[0]] = prev_same_square(st)
        # pad rows carry the last ply (harmless positions)
        toks[i, st.shape[0]:, 1] = st[-1, 1]
        d = data.stream_decisions[int(s)]
        if max_decisions is not None and d.size > max_decisions:
            d = np.sort((rng or np.random.default_rng()).choice(d, max_decisions, replace=False))
        dec_list.append(d)
        dec_b.append(np.full(d.size, i, np.int64))
        slots.append(slot_indices(st, data.decision_token[d]))
    dec = np.concatenate(dec_list)
    n = dec.size
    out = {
        "tokens": toks,
        "prev": prev,
        "lengths": lens.astype(np.int64),
        "dec_b": np.concatenate(dec_b),
        "dec_t": data.decision_token[dec].astype(np.int64),
        "slots": np.concatenate(slots),
        "decision": dec,
    }
    target = np.zeros((n, fc.NUM_ACTIONS), np.float32)
    mask = np.zeros((n, fc.NUM_ACTIONS), bool)
    ls, le = data.legal_offsets[dec], data.legal_offsets[dec + 1]
    pos = _ranges(ls, le)
    mask[np.repeat(np.arange(n), le - ls), data.legal_actions[pos].astype(np.int64)] = True
    ps, pe = data.policy_offsets[dec], data.policy_offsets[dec + 1]
    pos = _ranges(ps, pe)
    np.add.at(target, (np.repeat(np.arange(n), pe - ps), data.policy_actions[pos].astype(np.int64)),
              data.policy_probs[pos])
    out["policy_target"] = target
    out["legal_mask"] = mask
    out["action"] = data.action[dec].astype(np.int64)
    out["value_target"] = (1 - data.outcome[dec].astype(np.int64))
    out["value_weight"] = data.value_weight[dec].astype(np.float32)
    out["belief_target"] = data.hidden_label[dec].astype(np.int64).reshape(n, 8, 8)
    out["belief_mask"] = unpack_mask64(data.hidden_mask[dec]).reshape(n, 8, 8)
    if value_blend > 0:
        from ..nn.data import value_soft_target

        out["value_soft"] = value_soft_target(data.outcome[dec], data.value[dec], value_blend)
    return out


def length_batches(data: SeqData, streams: np.ndarray, token_budget: int, shuffle: bool = True,
                   seed: int = 0, max_streams: int = 64) -> Iterator[np.ndarray]:
    """Batches of streams of similar length with about ``token_budget``
    padded tokens each (``B · T_max``). Endless if ``shuffle``, else one
    pass in length order."""
    rng = np.random.default_rng(seed)
    streams = np.asarray(streams, np.int64)
    lens = data.stream_lengths()[streams]

    def make(order: np.ndarray) -> List[np.ndarray]:
        out, i = [], 0
        while i < order.size:
            t = int(lens[order[min(i + 1, order.size) - 1]])
            j = i + 1
            while j < order.size and (j - i + 1) * max(t, int(lens[order[j]])) <= token_budget and j - i < max_streams:
                t = max(t, int(lens[order[j]]))
                j += 1
            out.append(streams[order[i:j]])
            i = j
        return out

    if not shuffle:
        yield from make(np.argsort(lens, kind="stable"))
        return
    while True:
        # sort by length with random tie-breaking jitter, cut, shuffle the batches
        jitter = rng.random(lens.size) * 8.0
        batches = make(np.argsort(lens + jitter, kind="stable"))
        for k in rng.permutation(len(batches)):
            yield batches[k]


def to_torch(batch: Dict[str, np.ndarray], device: Any = "cpu") -> Dict[str, Any]:
    import torch

    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}


# --------------------------------------------------------------------------
# Statistics / CLI
# --------------------------------------------------------------------------


def token_statistics(data: SeqData) -> Dict[str, Any]:
    """Tokens per ply (per observation) and per game (both streams) and per
    stream: mean, p95, max."""
    lens = data.stream_lengths()
    steps = data.tokens[:, 0] != 0
    # tokens per observation: number of rows up to and including each step row
    step_idx = np.flatnonzero(steps)
    stream_of_step = np.searchsorted(data.stream_offsets, step_idx, side="right") - 1
    prev = np.concatenate([[-1], step_idx[:-1]])
    first_of_stream = np.concatenate([[True], stream_of_step[1:] != stream_of_step[:-1]])
    per_obs = step_idx - prev
    per_obs[first_of_stream] = step_idx[first_of_stream] - data.stream_offsets[stream_of_step[first_of_stream]] + 1
    start = data.tokens[step_idx, 0] == 1
    per_game = lens[0::2] + lens[1::2]

    def st(x):
        x = np.asarray(x, np.float64)
        return {"mean": float(x.mean()), "p95": float(np.percentile(x, 95)), "max": int(x.max())}

    return {
        "tokens": int(data.tokens.shape[0]),
        "streams": int(lens.size),
        "games": int(data.num_games),
        "per_ply": st(per_obs[~start]),
        "start_snapshot": st(per_obs[start]),
        "square_tokens_per_ply": st(per_obs[~start] - 1),
        "per_stream": st(lens),
        "per_game": st(per_game),
        "plies_per_game": st(np.bincount(data.game, minlength=data.num_games)),
    }


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m fogchess.seq.data", description="convert games / token statistics")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("imitation", help="fogchess.nn imitation shards -> compact games")
    a.add_argument("src")
    a.add_argument("dst")
    a.add_argument("--max-games", type=int, default=None)
    h = sub.add_parser("human", help="chess.com JSONL (docs/HUMAN_GAMES.md) -> compact games")
    h.add_argument("src")
    h.add_argument("dst")
    s = sub.add_parser("stats", help="token-count statistics of games directories")
    s.add_argument("dirs", nargs="+")
    args = p.parse_args(argv)
    if args.cmd == "imitation":
        print(json.dumps(convert_imitation(args.src, args.dst, args.max_games), indent=2))
    elif args.cmd == "human":
        print(json.dumps(convert_human(args.src, args.dst), indent=2))
    else:
        print(json.dumps(token_statistics(load_seq_data(args.dirs)), indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
