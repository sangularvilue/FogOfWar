"""What the GUI can play against: every Rust engine of the bindings'
registry, and every trained network checkpoint it can find.

* Engines come from :func:`fogchess.engine_info` / :func:`fogchess.engine_names`
  at run time — the list is never hard-coded, so engines added to the
  bindings' registry (``crates/fow-py/src/agents.rs``) appear automatically.
* Networks (``fogchess.nn.NNAgent`` for ResNets, ``fogchess.seq.SeqAgent``
  for sequence models; ``fogchess.nn.agent.load_agent`` picks) are offered
  only if PyTorch is installed. Checkpoints are discovered in the models directory
  (``*.pt`` and ``*/*.pt``) and, when running from a source checkout, in
  ``runs/train/*/best.pt``; ``summary.json`` next to a checkpoint (written
  by ``fogchess.nn.train``) provides the description.

Every opponent built here implements the ``Opponent`` protocol and gets
only its own ``Observation`` objects from :class:`~fogchess.play.session.GameSession`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fogchess as fc

from . import paths

log = logging.getLogger("fogchess.play")

# Engine spec parameters typed by the user: "key=value,key=value".
_PARAMS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_.+\-]+(,[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_.+\-]+)*$")
_HELP_LINE_RE = re.compile(r"^\s{2}(\S+)\s+\[([^\]]*)\]\s*(.*)$")
_PARAM_LINE_RE = re.compile(r"^\s{6}(\w+)\s*=\s*(\S+)\s+(.*)$")


class OpponentError(ValueError):
    """The requested opponent cannot be built (bad spec, missing model, ...)."""


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------


def _parse_engine_help(text: str) -> Dict[str, Dict[str, Any]]:
    """Fallback parser of ``engine_help()`` for builds without
    ``engine_info()``: ``{name: {"id", "summary", "params"}}``."""
    out: Dict[str, Dict[str, Any]] = {}
    cur: Optional[Dict[str, Any]] = None
    for line in text.splitlines():
        m = _HELP_LINE_RE.match(line)
        if m and not line.startswith("      "):
            cur = {"id": m.group(2), "summary": m.group(3).strip(), "params": []}
            out[m.group(1)] = cur
            continue
        p = _PARAM_LINE_RE.match(line)
        if p and cur is not None:
            cur["params"].append({"key": p.group(1), "default": p.group(2), "help": p.group(3).strip()})
    return out


def engine_catalog() -> List[Dict[str, Any]]:
    """``[{"name", "id", "summary", "params"}]`` for every engine the
    bindings can build (honest agents only), in registry order."""
    names = list(fc.engine_names())
    info: Dict[str, Dict[str, Any]] = {}
    if hasattr(fc, "engine_info"):
        try:
            info = {e["name"]: dict(e) for e in fc.engine_info()}
        except Exception:  # pragma: no cover - defensive
            log.exception("engine_info() failed")
    if any(n not in info for n in names):
        parsed = _parse_engine_help(fc.engine_help())
        for n in names:
            if n not in info and n in parsed:
                info[n] = {"name": n, **parsed[n]}
    out = []
    for n in names:
        e = info.get(n, {})
        out.append(
            {
                "name": n,
                "id": e.get("id", ""),
                "summary": e.get("summary", ""),
                "params": list(e.get("params", [])),
            }
        )
    return out


def engine_spec(name: str, params: str = "") -> str:
    """``name`` plus optional ``key=value,...`` parameters as an Engine spec."""
    params = (params or "").strip().replace(" ", "")
    if not params:
        return name
    if not _PARAMS_RE.match(params):
        raise OpponentError(f"engine parameters must look like key=value,key=value (got {params!r})")
    return f"{name}:{params}"


def _opt_int(v: Any, what: str, lo: int, hi: int) -> Optional[int]:
    if v is None or v == "":
        return None
    try:
        x = int(v)
    except (TypeError, ValueError):
        raise OpponentError(f"{what} must be a whole number") from None
    if not lo <= x <= hi:
        raise OpponentError(f"{what} must be between {lo} and {hi}")
    return x


# --------------------------------------------------------------------------
# Neural networks
# --------------------------------------------------------------------------


def torch_available() -> bool:
    """Whether PyTorch can be imported (checked without importing it)."""
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


@dataclass
class ModelEntry:
    id: str
    name: str
    path: Path
    source: str
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "path": str(self.path),
            "source": self.source,
            "summary": self.summary,
            "details": self.details,
        }


def _fmt_params(n: Any) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return ""
    if n >= 1e6:
        return f"{n / 1e6:.2f}M params"
    if n >= 1e3:
        return f"{n / 1e3:.0f}k params"
    return f"{int(n)} params"


def describe_checkpoint(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Short description from ``summary.json`` next to the checkpoint (if
    any); never loads the checkpoint itself."""
    details: Dict[str, Any] = {"size_mb": round(path.stat().st_size / 1e6, 1)}
    parts: List[str] = []
    for meta_name in ("model.json", "summary.json", "log.jsonl"):
        meta = path.parent / meta_name
        if not meta.is_file():
            continue
        if meta_name == "log.jsonl" and (path.parent / "summary.json").is_file():
            continue
        try:
            if meta_name == "log.jsonl":
                # An unfinished training run: its first line is the config header.
                with open(meta) as f:
                    data = {"header": json.loads(f.readline())}
            else:
                data = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if meta_name == "model.json":
            # Optional, hand-written: {"name": ..., "description": ...}.
            if isinstance(data.get("description"), str):
                details["description"] = data["description"]
            if isinstance(data.get("name"), str):
                details["name"] = data["name"]
            continue
        header = data.get("header") or {}
        summary = data.get("summary") or {}
        mc = header.get("model_config", {}) or {}
        if mc.get("blocks") and mc.get("channels"):
            parts.append(f"{mc['blocks']}×{mc['channels']} ResNet")
            details["blocks"], details["channels"] = mc["blocks"], mc["channels"]
        elif mc.get("model_type") == "seq-transformer":
            parts.append(f"{mc.get('layers')}×{mc.get('d_model')} transformer on raw observation tokens")
            details["model_type"] = mc["model_type"]
            details["token_format_version"] = mc.get("token_format_version")
        p = _fmt_params(header.get("params") or summary.get("params"))
        if p:
            parts.append(p)
            details["params"] = header.get("params") or summary.get("params")
        specs = header.get("specs")
        if specs:
            parts.append("imitates " + ", ".join(map(str, specs)))
            details["teachers"] = list(map(str, specs))
        fv = (header.get("features") or {}).get("version", mc.get("features_version"))
        if isinstance(fv, int):
            # The network builds the matching encoder itself (NNAgent); v2
            # inputs include belief marginals.
            parts.append(f"features v{fv}")
            details["features_version"] = fv
        elif isinstance(details.get("token_format_version"), int):
            # Sequence model: SeqAgent tokenizes its own observations.
            parts.append(f"token format v{details['token_format_version']}")
        final = summary.get("final") or {}
        if isinstance(final.get("policy_top1"), (int, float)):
            details["policy_top1"] = round(float(final["policy_top1"]), 3)
        if isinstance(header.get("games"), int):
            details["games"] = header["games"]
    if not parts:
        parts.append(f"checkpoint, {details['size_mb']} MB")
    return " · ".join(parts), details


def _file_key(path: Path) -> str:
    """Content identity (size + SHA-1) to merge copies of one checkpoint."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{path.stat().st_size}:{h.hexdigest()}"


def _checkpoints_in(models_dir: Path) -> List[Path]:
    if not models_dir.is_dir():
        return []
    found = sorted(models_dir.glob("*.pt")) + sorted(models_dir.glob("*/*.pt"))
    out = []
    for p in found:
        # A training run directory holds best.pt and last.pt: offer best only.
        if p.name == "last.pt" and (p.parent / "best.pt").exists():
            continue
        out.append(p)
    return out


def discover_models(models_dirs: Sequence[Path], repo_root: Optional[Path]) -> List[ModelEntry]:
    """Every checkpoint in ``models_dirs`` (in order), then the checkout's
    ``models/*/best.pt`` (networks shipped in the repo) and
    ``runs/train/*/best.pt``; copies of the same file are listed once."""
    candidates: List[Tuple[Path, str]] = []
    for d in models_dirs:
        candidates += [(p, "models") for p in _checkpoints_in(Path(d))]
    if repo_root is not None:
        candidates += [(p, "checkout") for p in sorted((repo_root / "models").glob("*/best.pt"))]
        candidates += [(p, "checkout") for p in sorted((repo_root / "runs" / "train").glob("*/best.pt"))]
    seen: Dict[str, bool] = {}
    out: List[ModelEntry] = []
    for path, source in candidates:
        try:
            key = _file_key(path)
            summary, details = describe_checkpoint(path)
        except OSError:
            continue
        if key in seen:
            continue
        seen[key] = True
        name = path.parent.name if path.stem in ("best", "last", "model") else path.stem
        name = details.pop("name", name)
        if details.get("description"):
            summary = f"{details['description']} · {summary}"
        mid = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]
        out.append(ModelEntry(mid, name, path, source, summary, details))
    return out


def pick_device(preferred: Optional[str] = None) -> str:
    """``FOGCHESS_DEVICE`` / ``preferred`` if set, else CUDA, then Apple MPS, then CPU."""
    import torch

    want = os.environ.get("FOGCHESS_DEVICE") or preferred or "auto"
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _make_agent(pair: Any, **kw: Any) -> Any:
    """``NNAgent`` or ``SeqAgent`` for a loaded ``(model, checkpoint)`` pair."""
    from fogchess.nn.agent import load_agent

    return load_agent(pair, **kw)


def _warm_up(agent: Any) -> None:
    """One forward pass on a throw-away agent (start observation) so that a
    device problem shows up now, not in the middle of a game."""
    agent.reset(fc.WHITE)
    agent.evaluate(fc.Game().observation(fc.WHITE))


class _ModelCache:
    """Loaded ``(model, checkpoint)`` pairs, shared by games (NNAgent takes
    the pair; each game gets its own agent / feature encoder)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: Dict[Tuple[str, str], Any] = {}

    def get(self, path: Path, device: str) -> Any:
        from fogchess.nn.agent import load_checkpoint

        key = (str(path), device)
        with self._lock:
            if key not in self._models:
                log.info("loading network %s on %s", path, device)
                self._models[key] = load_checkpoint(path, device)
            return self._models[key]


# --------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------


class Catalog:
    """The opponents on offer and how to build them.

    ``extra`` maps ids to ``factory(seed) -> (opponent, label)`` for custom
    opponents (used by the tests; shown in no menu)."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        scan_repo: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.models_dir = Path(models_dir) if models_dir else paths.models_dir()
        self.repo_root = repo_root if repo_root is not None else (paths.find_repo_root() if scan_repo else None)
        self.extra = dict(extra or {})
        self._cache = _ModelCache()
        self._models: List[ModelEntry] = []
        self._torch_error: Optional[str] = None

    def models(self, refresh: bool = True) -> List[ModelEntry]:
        if refresh or not self._models:
            self._models = discover_models([self.models_dir], self.repo_root) if torch_available() else []
        return self._models

    def to_json(self) -> Dict[str, Any]:
        has_torch = torch_available()
        return {
            "engines": engine_catalog(),
            "networks": [m.to_json() for m in self.models()] if has_torch else [],
            "torch": has_torch,
            "torch_error": self._torch_error,
            "models_dir": str(self.models_dir),
        }

    def build(self, choice: Dict[str, Any], seed: int) -> Tuple[Any, Dict[str, Any]]:
        """``(opponent, description)`` for a menu choice:

        * ``{"kind": "engine", "name": ..., "params": "k=v,...", "nodes": .., "depth": .., "time_ms": ..}``
        * ``{"kind": "nn", "id": <model id>, "temperature": 0.0}``
        """
        kind = choice.get("kind")
        if kind == "engine":
            return self._build_engine(choice, seed)
        if kind == "nn":
            return self._build_nn(choice, seed)
        if kind in self.extra:
            opp, label = self.extra[kind](seed)
            return opp, {"kind": "custom", "label": label, "name": label}
        raise OpponentError(f"unknown opponent kind {kind!r}")

    def _build_engine(self, choice: Dict[str, Any], seed: int) -> Tuple[Any, Dict[str, Any]]:
        name = str(choice.get("name", ""))
        if name not in fc.engine_names():
            raise OpponentError(f"unknown engine {name!r} (known: {', '.join(fc.engine_names())})")
        spec = engine_spec(name, str(choice.get("params") or ""))
        nodes = _opt_int(choice.get("nodes"), "nodes", 1, 10**12)
        depth = _opt_int(choice.get("depth"), "depth", 1, 64)
        time_ms = _opt_int(choice.get("time_ms"), "time per move (ms)", 1, 3_600_000)
        try:
            eng = fc.Engine(spec, seed=seed, nodes=nodes, depth=depth, time_ms=time_ms)
        except ValueError as e:
            raise OpponentError(str(e)) from None
        limits = {k: v for k, v in (("nodes", nodes), ("depth", depth), ("time_ms", time_ms)) if v is not None}
        label = name if spec == name else spec
        return eng, {"kind": "engine", "name": name, "label": label, "full_name": eng.name, "limits": limits}

    def _build_nn(self, choice: Dict[str, Any], seed: int) -> Tuple[Any, Dict[str, Any]]:
        if not torch_available():
            raise OpponentError("PyTorch is not installed, so networks are not available")
        mid = str(choice.get("id", ""))
        entry = next((m for m in self.models(refresh=False) if m.id == mid), None)
        if entry is None:
            entry = next((m for m in self.models(refresh=True) if m.id == mid), None)
        if entry is None:
            raise OpponentError("that network is no longer available (rescan the models folder)")
        try:
            temperature = float(choice.get("temperature") or 0.0)
        except (TypeError, ValueError):
            raise OpponentError("temperature must be a number") from None
        if not 0.0 <= temperature <= 10.0:
            raise OpponentError("temperature must be between 0 and 10")
        try:
            device = pick_device()
            try:
                pair = self._cache.get(entry.path, device)
                _warm_up(_make_agent(pair, device=device))
            except Exception:
                if device == "cpu":
                    raise
                # E.g. an op missing on MPS in this torch version.
                log.exception("the network does not run on %s; using the CPU", device)
                device = "cpu"
                pair = self._cache.get(entry.path, device)
            agent = _make_agent(pair, device=device, temperature=temperature, seed=seed, name=entry.name)
        except OpponentError:
            raise
        except Exception as e:
            self._torch_error = f"{type(e).__name__}: {e}"
            log.exception("could not load %s", entry.path)
            raise OpponentError(f"could not load the network: {type(e).__name__}: {e}") from None
        label = entry.name if temperature == 0 else f"{entry.name} (T={temperature:g})"
        return agent, {
            "kind": "nn",
            "name": entry.name,
            "label": label,
            "summary": entry.summary,
            "device": device,
            "temperature": temperature,
        }
