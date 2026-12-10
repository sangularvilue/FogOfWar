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
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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
    scores: List[float] = []
    by_color: Dict[int, List[float]] = {fc.WHITE: [], fc.BLACK: []}
    plies = []
    reasons: Dict[str, int] = {}
    for i in range(games):
        color = fc.WHITE if i % 2 == 0 else fc.BLACK
        white, black = (agent, opp) if color == fc.WHITE else (opp, agent)
        g = fc.play_game(white, black, max_plies=max_plies, seed=seed * 1_000_003 + i // 2)
        o = g.outcome
        sc = o.score_for(color)
        scores.append(sc)
        by_color[color].append(sc)
        plies.append(g.ply)
        reasons[o.reason] = reasons.get(o.reason, 0) + 1
    res = score_summary(scores)
    res["as_white"] = score_summary(by_color[fc.WHITE])
    res["as_black"] = score_summary(by_color[fc.BLACK])
    res["mean_plies"] = float(np.mean(plies)) if plies else 0.0
    res["reasons"] = reasons
    return res


def fmt(name: str, opp: str, r: Dict[str, Any]) -> str:
    return (
        f"{name:>24} vs {opp:<10} {r['wins']:>4}W {r['draws']:>3}D {r['losses']:>4}L  "
        f"score {r['score']:.3f} ± {r['ci95']:.3f}  (Elo {r['elo']:+.0f})  "
        f"white {r['as_white']['score']:.3f}  black {r['as_black']['score']:.3f}  "
        f"plies {r['mean_plies']:.0f}"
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
    p.add_argument("--threads", type=int, default=1, help="torch threads (batch-1 inference)")
    p.add_argument("--baseline", nargs="*", default=[], help="engine specs to evaluate the same way, for reference")
    p.add_argument("--out", default=None, help="write results as JSON here")
    return p


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    from .agent import NNAgent, load_checkpoint

    if args.threads:
        torch.set_num_threads(args.threads)
    games = args.games + (args.games % 2)
    model = load_checkpoint(args.checkpoint, args.device)
    name = f"nn(T={args.temperature:g})"
    results: Dict[str, Any] = {"checkpoint": str(args.checkpoint), "temperature": args.temperature, "games": games, "nn": {}, "baselines": {}}
    for opp in args.opponents:
        t = time.time()
        r = play_match(lambda: NNAgent(model, args.device, args.temperature, seed=args.seed), opp, games, args.seed, args.max_plies)
        r["seconds"] = time.time() - t
        results["nn"][opp] = r
        print(fmt(name, opp, r) + f"  [{r['seconds']:.0f}s]", flush=True)
    for spec in args.baseline:
        results["baselines"][spec] = {}
        for opp in args.opponents:
            r = play_match(lambda: fc.Engine(spec, seed=args.seed + 7), opp, games, args.seed, args.max_plies)
            results["baselines"][spec][opp] = r
            print(fmt(spec, opp, r), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
