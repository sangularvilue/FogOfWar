"""Evaluate an ``NNAgent`` against ``fogchess.Engine`` opponents.

Example::

    python -m fogchess.nn.evaluate --checkpoint runs/train/small/best.pt \\
        --opponents random greedy guardian --games 200

Games are colour-balanced (the agent is White in even games, Black in odd
ones) and played with :func:`fogchess.play_game`, so every player sees only
its own observations. Reports W/D/L, score ± 95% CI (normal approximation
over per-game scores) and Elo difference, overall and by colour.
``--baseline SPEC`` additionally plays the engine ``SPEC`` (e.g. a teacher)
against the same opponents with the same seeds for reference.

``--jobs N`` plays the games in N worker processes (one torch thread and one
rayon thread each). Every game is a function of its index and ``--seed``
only, so the results are identical to ``--jobs 1``. The checkpoint may be of
either feature version (``NNAgent`` builds the matching encoder) or a
sequence model (``fogchess.seq``; played by ``SeqAgent``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fogchess as fc


def score_summary(scores: List[float]) -> Dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    mean = float(s.mean()) if n else float("nan")
    sd = float(s.std(ddof=1)) if n > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(n) if n else float("nan")
    return {
        "games": n,
        "wins": int((s == 1).sum()),
        "draws": int((s == 0.5).sum()),
        "losses": int((s == 0).sum()),
        "score": mean,
        "ci95": ci,
        "elo": elo(mean),
    }


def elo(score: float) -> float:
    if not (0 < score < 1):
        return float("inf") if score >= 1 else float("-inf")
    return -400.0 * math.log10(1.0 / score - 1.0)


class _Timed:
    """Forwards the ``Opponent`` protocol and measures the time spent in
    ``observe`` + ``act`` (the agent's thinking time)."""

    def __init__(self, inner: Any):
        self.inner = fc.as_opponent(inner)
        self.seconds = 0.0
        self.moves = 0

    def reset(self, color: int, seed: Optional[int] = None) -> None:
        self.inner.reset(color, seed)

    def observe(self, obs: fc.Observation) -> None:
        t = time.perf_counter()
        self.inner.observe(obs)
        self.seconds += time.perf_counter() - t

    def act(self, obs: fc.Observation) -> int:
        t = time.perf_counter()
        a = self.inner.act(obs)
        self.seconds += time.perf_counter() - t
        self.moves += 1
        return a


def play_games(
    agent: Any, opp: Any, indices: Sequence[int], seed: int, max_plies: int
) -> List[Dict[str, Any]]:
    """Games ``indices`` of a match: game ``i`` has the agent as White iff
    ``i`` is even, and seed ``seed * 1_000_003 + i // 2`` (colour-swapped
    pairs share a seed)."""
    agent, opp = _Timed(agent), _Timed(opp)
    out = []
    for i in indices:
        color = fc.WHITE if i % 2 == 0 else fc.BLACK
        white, black = (agent, opp) if color == fc.WHITE else (opp, agent)
        s0, m0, os0, om0 = agent.seconds, agent.moves, opp.seconds, opp.moves
        g = fc.play_game(white, black, max_plies=max_plies, seed=seed * 1_000_003 + i // 2)
        o = g.outcome
        out.append(
            {
                "index": int(i),
                "color": color,
                "score": o.score_for(color),
                "plies": g.ply,
                "reason": o.reason,
                "agent_seconds": agent.seconds - s0,
                "agent_moves": agent.moves - m0,
                "opponent_seconds": opp.seconds - os0,
                "opponent_moves": opp.moves - om0,
            }
        )
    return out


def summarize_games(games: List[Dict[str, Any]]) -> Dict[str, Any]:
    games = sorted(games, key=lambda g: g["index"])
    scores = [g["score"] for g in games]
    res = score_summary(scores)
    res["as_white"] = score_summary([g["score"] for g in games if g["color"] == fc.WHITE])
    res["as_black"] = score_summary([g["score"] for g in games if g["color"] == fc.BLACK])
    res["mean_plies"] = float(np.mean([g["plies"] for g in games])) if games else 0.0
    reasons: Dict[str, int] = {}
    for g in games:
        reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
    res["reasons"] = reasons
    am = sum(g["agent_moves"] for g in games)
    om = sum(g["opponent_moves"] for g in games)
    res["agent_ms_per_move"] = 1e3 * sum(g["agent_seconds"] for g in games) / max(am, 1)
    res["opponent_ms_per_move"] = 1e3 * sum(g["opponent_seconds"] for g in games) / max(om, 1)
    return res


def play_match(
    make_agent: Callable[[], Any],
    opponent_spec: str,
    games: int,
    seed: int,
    max_plies: int,
) -> Dict[str, Any]:
    """``games`` colour-balanced games of ``make_agent()`` vs ``Engine(opponent_spec)``."""
    agent = make_agent()
    opp = fc.Engine(opponent_spec, seed=seed)
    return summarize_games(play_games(agent, opp, range(games), seed, max_plies))


# -- parallel matches (worker processes) ------------------------------------

_WORKER_MODELS: Dict[Tuple[str, str], Any] = {}


def _worker_init(torch_threads: int) -> None:
    # Before any belief work: one rayon thread per worker process.
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(max(int(torch_threads), 1))
    except ImportError:  # engines only
        pass


def _build_player(desc: Dict[str, Any]) -> Any:
    """A player from a picklable description: ``{"kind": "nn", "checkpoint",
    "temperature", "device", "seed"}`` or ``{"kind": "engine", "spec", "seed"}``."""
    if desc["kind"] == "engine":
        return fc.Engine(desc["spec"], seed=desc.get("seed", 0))
    from .agent import load_agent, load_checkpoint

    key = (str(desc["checkpoint"]), str(desc.get("device", "cpu")))
    if key not in _WORKER_MODELS:
        _WORKER_MODELS[key] = load_checkpoint(desc["checkpoint"], desc.get("device", "cpu"))
    return load_agent(
        _WORKER_MODELS[key], desc.get("device", "cpu"), desc.get("temperature", 0.0), seed=desc.get("seed")
    )


def _worker_games(task: Tuple[Dict[str, Any], str, List[int], int, int]) -> List[Dict[str, Any]]:
    desc, opponent_spec, indices, seed, max_plies = task
    return play_games(_build_player(desc), fc.Engine(opponent_spec, seed=seed), indices, seed, max_plies)


def play_match_parallel(
    desc: Dict[str, Any],
    opponent_spec: str,
    games: int,
    seed: int,
    max_plies: int,
    jobs: int,
    torch_threads: int = 1,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, Any]:
    """:func:`play_match` for a player description (see :func:`_build_player`)
    in ``jobs`` processes; same games, same results."""
    chunks = max(jobs * 4, 1)
    tasks = [(desc, opponent_spec, list(range(k, games, chunks)), seed, max_plies) for k in range(min(chunks, games))]
    own = pool is None
    if own:
        pool = make_pool(jobs, torch_threads)
    try:
        results = [g for part in pool.map(_worker_games, tasks) for g in part]
    finally:
        if own:
            pool.shutdown()
    return summarize_games(results)


def make_pool(jobs: int, torch_threads: int = 1) -> ProcessPoolExecutor:
    import multiprocessing as mp

    return ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"), initializer=_worker_init, initargs=(torch_threads,))


def fmt(name: str, opp: str, r: Dict[str, Any]) -> str:
    return (
        f"{name:>24} vs {opp:<10} {r['wins']:>4}W {r['draws']:>3}D {r['losses']:>4}L  "
        f"score {r['score']:.3f} ± {r['ci95']:.3f}  (Elo {r['elo']:+.0f})  "
        f"white {r['as_white']['score']:.3f}  black {r['as_black']['score']:.3f}  "
        f"plies {r['mean_plies']:.0f}  {r.get('agent_ms_per_move', float('nan')):.1f} ms/move"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fogchess.nn.evaluate", description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--opponents", nargs="+", default=["random", "greedy", "guardian"])
    p.add_argument("--games", type=int, default=200, help="games per opponent (rounded up to even)")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = argmax over legal actions")
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1, help="torch threads (batch-1 inference; per job)")
    p.add_argument("--jobs", type=int, default=1, help="worker processes (games are split between them)")
    p.add_argument("--baseline", nargs="*", default=[], help="engine specs to evaluate the same way, for reference")
    p.add_argument("--out", default=None, help="write results as JSON here")
    return p


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    from .agent import checkpoint_info, load_agent, load_checkpoint

    if args.threads:
        torch.set_num_threads(args.threads)
    games = args.games + (args.games % 2)
    model = load_checkpoint(args.checkpoint, args.device)

    name = f"nn(T={args.temperature:g})"
    results: Dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "features": checkpoint_info(model[1]),
        "temperature": args.temperature,
        "games": games,
        "seed": args.seed,
        "nn": {},
        "baselines": {},
    }
    pool = make_pool(args.jobs, args.threads or 1) if args.jobs > 1 else None
    nn_desc = {"kind": "nn", "checkpoint": str(args.checkpoint), "temperature": args.temperature,
               "device": args.device, "seed": args.seed}

    def save() -> None:
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(results, indent=2))

    def match(desc: Dict[str, Any], make: Callable[[], Any], opp: str) -> Dict[str, Any]:
        t = time.time()
        if pool is not None:
            r = play_match_parallel(desc, opp, games, args.seed, args.max_plies, args.jobs, pool=pool)
        else:
            r = play_match(make, opp, games, args.seed, args.max_plies)
        r["seconds"] = time.time() - t
        return r

    try:
        for opp in args.opponents:
            r = match(nn_desc, lambda: load_agent(model, args.device, args.temperature, seed=args.seed), opp)
            results["nn"][opp] = r
            save()  # partial results survive an interrupted run
            print(fmt(name, opp, r) + f"  [{r['seconds']:.0f}s]", flush=True)
        for spec in args.baseline:
            results["baselines"][spec] = {}
            for opp in args.opponents:
                desc = {"kind": "engine", "spec": spec, "seed": args.seed + 7}
                r = match(desc, lambda: fc.Engine(spec, seed=args.seed + 7), opp)
                results["baselines"][spec][opp] = r
                save()
                print(fmt(spec, opp, r) + f"  [{r['seconds']:.0f}s]", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    save()
    return results


def main(argv: Optional[List[str]] = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
