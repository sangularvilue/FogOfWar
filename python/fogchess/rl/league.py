"""A minimal league: registry engines plus frozen snapshots of the learner,
sampled by prioritised fictitious self-play (PFSP).

Members are named by their :class:`fogchess.VecEnv` opponent names: engine
specs (``"bayes:states=30000"``) are played inside the env, snapshots
(``"external:<label>"``) through its external slots with the snapshot's
frozen policy. Each member has a base weight; its sampling weight is

    base · max(floor, (1 − s) ** power)        (PFSP "hard")

where ``s`` is the learner's recent score against it (wins + draws / 2 over
the last ``window`` games, with a ``prior_games`` pseudo-count at 0.5 for
new members): opponents the learner already beats are drawn rarely (but at
least with weight ``floor``), hard ones often. Snapshot weights are scaled so that all
active snapshots together get ``snapshot_share`` of the base mass; only the
``max_snapshots`` most recent snapshots (plus pinned ones, e.g. the
imitation init) are active — retired snapshots keep their policy until no
env plays them any more.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


@dataclass
class Member:
    name: str
    base: float
    kind: str  # "engine" | "snapshot"
    policy: Any = None
    pinned: bool = False
    active: bool = True
    created_iter: int = 0
    results: Deque[float] = field(default_factory=deque)
    games: int = 0
    score_sum: float = 0.0


class League:
    def __init__(
        self,
        engines: Dict[str, float],
        snapshot_share: float = 0.3,
        max_snapshots: int = 4,
        power: float = 1.0,
        floor: float = 0.05,
        window: int = 200,
        prior_games: float = 4.0,
    ):
        if not engines and snapshot_share <= 0:
            raise ValueError("the league needs engines or snapshots")
        self.snapshot_share = float(snapshot_share)
        self.max_snapshots = int(max_snapshots)
        self.power = float(power)
        self.floor = float(floor)
        self.window = int(window)
        self.prior_games = float(prior_games)
        self.members: Dict[str, Member] = {}
        for spec, w in engines.items():
            if spec.startswith("external"):
                raise ValueError(f"engine spec expected, got {spec!r}")
            self.members[spec] = Member(spec, float(w), "engine")

    # -- membership ---------------------------------------------------------

    def add_snapshot(self, label: str, policy: Any, iteration: int = 0, pinned: bool = False) -> str:
        """Adds a frozen policy as ``external:<label>``; retires the oldest
        unpinned snapshot beyond ``max_snapshots``. Returns the member name."""
        name = f"external:{label}"
        if name in self.members:
            raise ValueError(f"{name} already in the league")
        self.members[name] = Member(name, 1.0, "snapshot", policy, pinned, True, iteration)
        active = [m for m in self.members.values() if m.kind == "snapshot" and m.active and not m.pinned]
        for m in active[: max(len(active) - self.max_snapshots, 0)]:
            m.active = False
        return name

    def snapshots(self, active_only: bool = True) -> List[Member]:
        return [m for m in self.members.values() if m.kind == "snapshot" and (m.active or not active_only)]

    def policy_of(self, name: str) -> Any:
        return self.members[name].policy

    # -- results ------------------------------------------------------------

    def record(self, name: str, result: int) -> None:
        """A finished game vs ``name``; ``result`` from the learner's view (+1/0/−1)."""
        m = self.members.get(name)
        if m is None:
            return
        s = (result + 1) / 2.0
        m.results.append(s)
        if len(m.results) > self.window:
            m.results.popleft()
        m.games += 1
        m.score_sum += s

    def score(self, name: str) -> float:
        """Recent score of the learner vs ``name`` (shrunk to 0.5 for few games)."""
        m = self.members[name]
        return (sum(m.results) + 0.5 * self.prior_games) / (len(m.results) + self.prior_games)

    # -- sampling -----------------------------------------------------------

    def pfsp(self, score: float) -> float:
        return max(self.floor, (1.0 - score) ** self.power)

    def weights(self) -> Dict[str, float]:
        """Sampling weights of the active members (sum 1)."""
        eng = [m for m in self.members.values() if m.kind == "engine" and m.base > 0]
        snaps = self.snapshots()
        eng_mass = sum(m.base for m in eng)
        w: Dict[str, float] = {}
        for m in eng:
            w[m.name] = m.base * self.pfsp(self.score(m.name))
        if snaps:
            share = self.snapshot_share if eng else 1.0
            # Snapshots together carry `share` of the base mass.
            per = (share / (1 - share) * eng_mass if eng and share < 1 else 1.0) / len(snaps)
            for m in snaps:
                w[m.name] = per * self.pfsp(self.score(m.name))
        total = sum(w.values())
        if total <= 0:
            raise ValueError("league weights sum to zero")
        return {k: v / total for k, v in w.items()}

    def mix(self) -> List[Tuple[str, float]]:
        """``[(opponent name, weight)]`` for :meth:`fogchess.VecEnv.set_opponents`."""
        return sorted(self.weights().items())

    def table(self) -> List[Dict[str, Any]]:
        """Per member: name, kind, active, games, recent score, weight."""
        w = self.weights()
        return [
            {
                "name": m.name,
                "kind": m.kind,
                "active": m.active,
                "games": m.games,
                "score": round(self.score(m.name), 4),
                "score_all": round(m.score_sum / m.games, 4) if m.games else None,
                "weight": round(w.get(m.name, 0.0), 4),
            }
            for m in self.members.values()
        ]


def parse_weighted(items: Sequence[str]) -> Dict[str, float]:
    """``["bayes:states=30000@2", "guardian"]`` → ``{spec: weight}``: an
    optional ``@w`` suffix sets the weight (default 1)."""
    out: Dict[str, float] = {}
    for it in items:
        spec, w = it, 1.0
        if "@" in it:
            spec, ws = it.rsplit("@", 1)
            w = float(ws)
        out[spec] = out.get(spec, 0.0) + w
    return out


__all__ = ["League", "Member", "parse_weighted"]
