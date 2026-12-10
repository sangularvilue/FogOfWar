"""Imitation-data shards: writing, loading and batch collation.

On-disk format (a directory)
----------------------------
``meta.json`` plus ``shard_00000.npz``, ``shard_00001.npz``, … written with
``np.savez_compressed``. Each shard holds the arrays returned by
:func:`fogchess.generate_games` for a contiguous range of global game
indices (see that function for the exact fields): per decision ``planes``
uint8 (N, C, 8, 8), ``action`` int16, CSR ``legal_offsets`` int64 (N+1) /
``legal_actions`` int16 / ``legal_probs`` float32, ``outcome`` int8,
``hidden_label`` uint8 (N, 8, 8), ``hidden_mask`` uint64, ``ply`` uint16,
``game`` int64, ``color`` uint8, ``teacher`` uint8, ``value`` float32,
``random_move`` uint8; per game ``game_index``, ``game_white``,
``game_black``, ``game_result``, ``game_reason``, ``game_plies``.
``meta.json`` records the format and feature versions, the plane count and
names, the feature-belief cap (``belief_states``, v2), the teacher specs
(``teacher`` indexes ``specs``), the generation arguments, per-shard counts
and throughput.

The network's inputs are only ``planes``; ``hidden_label`` / ``hidden_mask``
are labels for the belief head (the true board — never an input).

Feature versions: v2 planes (41) start with the 32 v1 planes, so
``load_data(..., features_version=1)`` on v2 data keeps only the first 32
planes — a v1 network trained on exactly the same decisions.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .. import NUM_ACTIONS, feature_plane_names, num_feature_planes

FORMAT = "fogchess-imitation"
FORMAT_VERSION = 1
META_FILE = "meta.json"

#: Per-decision arrays of a shard.
RECORD_KEYS = (
    "planes",
    "action",
    "legal_offsets",
    "legal_actions",
    "legal_probs",
    "outcome",
    "hidden_label",
    "hidden_mask",
    "ply",
    "game",
    "color",
    "teacher",
    "value",
    "random_move",
)
#: Per-game arrays of a shard.
GAME_KEYS = ("game_index", "game_white", "game_black", "game_result", "game_reason", "game_plies")
ARRAY_KEYS = RECORD_KEYS + GAME_KEYS

PathLike = Union[str, os.PathLike]


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def shard_name(i: int) -> str:
    return f"shard_{i:05d}.npz"


def save_shard(path: PathLike, records: Dict[str, Any]) -> int:
    """Writes the array fields of a ``generate_games`` result; returns the
    file size in bytes."""
    arrays = {k: np.asarray(records[k]) for k in ARRAY_KEYS}
    np.savez_compressed(path, **arrays)
    return os.path.getsize(path)


def base_meta(records: Dict[str, Any], args: Dict[str, Any]) -> Dict[str, Any]:
    """``meta.json`` skeleton from a ``generate_games`` result."""
    version = int(records["features_version"])
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "features_version": version,
        "num_planes": int(records["num_planes"]),
        "plane_names": list(feature_plane_names(version)),
        "belief_states": records.get("belief_states"),
        "feature_id": records.get("feature_id", f"v{version}"),
        "specs": list(records["specs"]),
        "agent_names": list(records["agent_names"]),
        "args": args,
        "shards": [],
    }


def write_meta(directory: PathLike, meta: Dict[str, Any]) -> None:
    p = Path(directory) / META_FILE
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(p)


def read_meta(directory: PathLike) -> Dict[str, Any]:
    meta = json.loads((Path(directory) / META_FILE).read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{directory}: not a {FORMAT} directory")
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{directory}: unsupported format version {meta.get('format_version')}")
    return meta


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@dataclass
class FogData:
    """All records of one or more shard directories, in memory (numpy).

    ``game`` is re-numbered to a unique id across directories; ``teacher``
    indexes the merged ``specs`` list.
    """

    planes: np.ndarray
    action: np.ndarray
    legal_offsets: np.ndarray
    legal_actions: np.ndarray
    legal_probs: np.ndarray
    outcome: np.ndarray
    hidden_label: np.ndarray
    hidden_mask: np.ndarray
    ply: np.ndarray
    game: np.ndarray
    color: np.ndarray
    teacher: np.ndarray
    value: np.ndarray
    random_move: np.ndarray
    specs: List[str]
    num_planes: int
    features_version: int
    meta: List[Dict[str, Any]] = field(default_factory=list)
    #: v2: cap of the feature belief the planes were computed with (None for v1).
    belief_states: Optional[int] = None

    def feature_config(self) -> Dict[str, Any]:
        """``{"version", "num_planes", "belief_states"}`` — what a checkpoint
        records to rebuild the matching :class:`fogchess.FeatureEncoder`."""
        return {
            "version": int(self.features_version),
            "num_planes": int(self.num_planes),
            "belief_states": None if self.belief_states is None else int(self.belief_states),
        }

    def __len__(self) -> int:
        return int(self.action.shape[0])

    @property
    def num_games(self) -> int:
        return int(np.unique(self.game).size)

    def legal_counts(self) -> np.ndarray:
        return np.diff(self.legal_offsets)

    def split_by_game(self, val_frac: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Record indices ``(train, val)``; every game lies entirely in one
        part (a seeded random ``val_frac`` of the games is held out)."""
        games = np.unique(self.game)
        rng = np.random.default_rng(seed)
        n_val = int(round(val_frac * games.size))
        if val_frac > 0:
            n_val = max(1, min(n_val, games.size - 1))
        val_games = rng.choice(games, size=n_val, replace=False) if n_val else np.array([], games.dtype)
        is_val = np.isin(self.game, val_games)
        return np.flatnonzero(~is_val), np.flatnonzero(is_val)

    def bytes_per_record(self) -> float:
        n = max(len(self), 1)
        total = sum(
            getattr(self, k).nbytes for k in RECORD_KEYS if k not in ("legal_actions", "legal_probs")
        )
        total += self.legal_actions.nbytes + self.legal_probs.nbytes
        return total / n


def _shard_files(directory: Path, meta: Dict[str, Any]) -> List[Path]:
    files = [directory / s["file"] for s in meta.get("shards", [])]
    if not files:
        files = sorted(directory.glob("shard_*.npz"))
    return files


def load_data(
    directories: Union[PathLike, Sequence[PathLike]],
    max_records: Optional[int] = None,
    max_games: Optional[int] = None,
    features_version: Optional[int] = None,
) -> FogData:
    """Loads every shard of one or more directories into a :class:`FogData`.

    ``max_games`` keeps the first that many games (whole games, shard
    order); ``max_records`` then truncates to that many records.
    ``features_version=1`` on v2 data keeps the first 32 planes (exactly the
    v1 features); None keeps the data's version."""
    if isinstance(directories, (str, os.PathLike)):
        directories = [directories]
    specs: List[str] = []
    chunks: List[Dict[str, np.ndarray]] = []
    metas: List[Dict[str, Any]] = []
    num_planes = fver = None
    belief_states: Optional[int] = None
    keep: Optional[int] = None
    first_key = None
    n_games = n_records = 0
    game_base = 0
    for d in map(Path, directories):
        meta = read_meta(d)
        metas.append(meta)
        key = (meta["num_planes"], meta["features_version"], meta.get("belief_states"))
        if first_key is None:
            first_key = key
            num_planes, fver, belief_states = key
            if features_version is not None and int(features_version) != int(fver):
                if not (int(features_version) == 1 and int(fver) == 2):
                    raise ValueError(f"{d}: cannot derive feature version {features_version} from v{fver} data")
                keep = num_feature_planes(1)
                num_planes, fver, belief_states = keep, 1, None
        elif key != first_key:
            raise ValueError(f"{d}: feature planes {key} differ from the first directory's {first_key}")
        remap = np.array([_index_of(specs, s) for s in meta["specs"]], dtype=np.uint8)
        top = -1
        for f in _shard_files(d, meta):
            if (max_games is not None and n_games >= max_games) or (
                max_records is not None and n_records >= max_records
            ):
                break
            with np.load(f) as z:
                arr = {k: z[k] for k in RECORD_KEYS}
            if keep is not None:
                arr["planes"] = np.ascontiguousarray(arr["planes"][:, :keep])
            games = unique_in_order(arr["game"])
            if max_games is not None and n_games + games.size > max_games:
                games = games[: max_games - n_games]
                arr = _subset(arr, np.flatnonzero(np.isin(arr["game"], games)))
            if max_records is not None and n_records + arr["action"].size > max_records:
                arr = _subset(arr, np.arange(max_records - n_records))
            if arr["action"].size == 0:
                continue
            # Game ids are unique within a directory (disjoint shard ranges);
            # shift them past the previous directories' ids.
            top = max(top, int(arr["game"].max()))
            arr["game"] = arr["game"].astype(np.int64) + game_base
            arr["teacher"] = remap[arr["teacher"]]
            chunks.append(arr)
            n_games += unique_in_order(arr["game"]).size
            n_records += arr["action"].size
        game_base += top + 1
    if num_planes is None:
        raise ValueError("no data directories given")
    if not chunks:
        raise ValueError(f"no records found in {list(map(str, directories))}")
    merged = {k: np.concatenate([c[k] for c in chunks]) for k in RECORD_KEYS if k != "legal_offsets"}
    bases = np.cumsum([0] + [c["legal_offsets"][-1] for c in chunks[:-1]])
    merged["legal_offsets"] = np.concatenate(
        [[0]] + [c["legal_offsets"][1:] + b for c, b in zip(chunks, bases)]
    ).astype(np.int64)
    return FogData(
        **{k: merged[k] for k in RECORD_KEYS},
        specs=specs,
        num_planes=int(num_planes),
        features_version=int(fver),
        meta=metas,
        belief_states=None if belief_states is None else int(belief_states),
    )


def unique_in_order(a: np.ndarray) -> np.ndarray:
    """Unique values in order of first appearance."""
    _, first = np.unique(a, return_index=True)
    return a[np.sort(first)]


def _index_of(specs: List[str], s: str) -> int:
    if s not in specs:
        specs.append(s)
    return specs.index(s)


def _subset(arr: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Rows ``idx`` (sorted) of shard arrays, CSR included (offsets keep a
    leading 0)."""
    offs = arr["legal_offsets"]
    starts, ends = offs[idx], offs[idx + 1]
    pos = _ranges(starts, ends)
    out = {k: arr[k][idx] for k in RECORD_KEYS if k not in ("legal_offsets", "legal_actions", "legal_probs")}
    out["legal_actions"] = arr["legal_actions"][pos]
    out["legal_probs"] = arr["legal_probs"][pos]
    out["legal_offsets"] = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int64)
    return out


def _ranges(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Concatenation of ``arange(s, e)`` for each pair, vectorised."""
    lengths = (ends - starts).astype(np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    first = np.repeat(starts.astype(np.int64) - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
    return first + np.arange(total, dtype=np.int64)


# --------------------------------------------------------------------------
# Batches
# --------------------------------------------------------------------------


def unpack_mask(hidden_mask: np.ndarray) -> np.ndarray:
    """uint64 bitboards (bit ``rank*8+file``) → bool ``(N, 8, 8)``."""
    b = np.ascontiguousarray(hidden_mask, dtype="<u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(b, axis=1, bitorder="little").reshape(-1, 8, 8).astype(bool)


def value_soft_target(outcome: np.ndarray, teacher_value: np.ndarray, blend: float) -> np.ndarray:
    """Soft (win, draw, loss) targets ``(1 − blend) · onehot(outcome) +
    blend · (v, 0, 1 − v)`` with ``v`` the teacher's value estimate (its win
    probability for the mover, ``AgentInfo.value``); records without an
    estimate (NaN, e.g. heuristic teachers) keep the one-hot outcome."""
    cls = 1 - outcome.astype(np.int64)
    soft = np.eye(3, dtype=np.float32)[cls]
    v = np.asarray(teacher_value, dtype=np.float32)
    ok = np.isfinite(v)
    if blend > 0 and ok.any():
        vv = np.clip(v[ok], 0.0, 1.0)
        tv = np.stack([vv, np.zeros_like(vv), 1.0 - vv], axis=1)
        soft[ok] = (1.0 - blend) * soft[ok] + blend * tv
    return soft


def collate(data: FogData, idx: np.ndarray, value_blend: float = 0.0) -> Dict[str, np.ndarray]:
    """A batch as numpy arrays:

    * ``planes`` uint8 (B, C, 8, 8) — the only network input,
    * ``policy_target`` float32 (B, 4672) — teacher probabilities, dense,
    * ``legal_mask`` bool (B, 4672),
    * ``action`` int64 (B,) — the move actually played,
    * ``value_target`` int64 (B,) — 0 win / 1 draw / 2 loss for the mover,
    * ``value_soft`` float32 (B, 3) — only if ``value_blend > 0``: the
      outcome blended with the teacher's value estimate
      (:func:`value_soft_target`),
    * ``belief_target`` int64 (B, 8, 8) — 0 empty/own, 1–6 enemy P..K,
    * ``belief_mask`` bool (B, 8, 8) — squares not visible to the mover.
    """
    idx = np.asarray(idx, dtype=np.int64)
    b = idx.size
    starts, ends = data.legal_offsets[idx], data.legal_offsets[idx + 1]
    lengths = ends - starts
    pos = _ranges(starts, ends)
    rows = np.repeat(np.arange(b), lengths)
    cols = data.legal_actions[pos].astype(np.int64)
    target = np.zeros((b, NUM_ACTIONS), np.float32)
    mask = np.zeros((b, NUM_ACTIONS), bool)
    target[rows, cols] = data.legal_probs[pos]
    mask[rows, cols] = True
    out = {
        "planes": data.planes[idx],
        "policy_target": target,
        "legal_mask": mask,
        "action": data.action[idx].astype(np.int64),
        "value_target": (1 - data.outcome[idx].astype(np.int64)),
        "belief_target": data.hidden_label[idx].astype(np.int64),
        "belief_mask": unpack_mask(data.hidden_mask[idx]),
    }
    if value_blend > 0:
        out["value_soft"] = value_soft_target(data.outcome[idx], data.value[idx], value_blend)
    return out


def iterate_batches(
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = True,
) -> Iterator[np.ndarray]:
    """Endless (``shuffle``) or single-pass index batches."""
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices)
    while True:
        order = rng.permutation(indices) if shuffle else indices
        stop = len(order) - (batch_size - 1 if drop_last else 0)
        for i in range(0, max(stop, 0), batch_size):
            yield order[i : i + batch_size]
        if not shuffle:
            return
        if len(order) < batch_size and drop_last:
            raise ValueError(f"fewer records ({len(order)}) than batch_size ({batch_size})")


def to_torch(batch: Dict[str, np.ndarray], device: Any = "cpu") -> Dict[str, Any]:
    """Moves a :func:`collate` batch to ``device`` as torch tensors."""
    import torch

    out = {}
    for k, v in batch.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = t.to(device, non_blocking=True)
    return out


def _dataset_base():
    try:
        import torch.utils.data as tud

        return tud.Dataset
    except ImportError:  # pragma: no cover - torch missing
        return object


class FogDataset(_dataset_base()):  # type: ignore[misc]
    """``torch.utils.data.Dataset`` over a :class:`FogData` (optionally a
    subset of record indices). Items are record indices; use
    :meth:`collate_fn` (vectorised; one call per batch) with a
    ``DataLoader``::

        ds = FogDataset(data, train_idx)
        dl = DataLoader(ds, batch_size=256, shuffle=True, collate_fn=ds.collate_fn)
    """

    def __init__(self, data: FogData, indices: Optional[np.ndarray] = None):
        self.data = data
        self.indices = np.arange(len(data)) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> int:
        return int(self.indices[i])

    def collate_fn(self, items: List[int]) -> Dict[str, Any]:
        import torch

        return {k: torch.from_numpy(v) for k, v in collate(self.data, np.asarray(items)).items()}


__all__ = [
    "ARRAY_KEYS",
    "FORMAT",
    "FORMAT_VERSION",
    "FogData",
    "FogDataset",
    "GAME_KEYS",
    "RECORD_KEYS",
    "base_meta",
    "collate",
    "iterate_batches",
    "load_data",
    "read_meta",
    "save_shard",
    "shard_name",
    "to_torch",
    "unpack_mask",
    "value_soft_target",
    "write_meta",
]
