"""Head-to-head match of two trained networks (arg-max play, T = 0).

Either checkpoint may be a ResNet (``fogchess.nn``) or a sequence model
(``fogchess.seq``); ``fogchess.nn.agent.load_agent`` picks the agent.

Colour-balanced: game ``i`` has network A as White iff ``i`` is even, and
colour-swapped pairs share a seed. Two deterministic networks would replay
the same two games, so each side plays its first ``--random-moves`` moves
uniformly at random (seeded by the game seed and the colour). Each side sees
only its own observations (``fogchess.play_game``).

    python scripts/nn_head_to_head.py A.pt B.pt --games 200 --out runs/eval/a_vs_b.json
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np


class RandomOpening:
    """Plays its first ``k`` moves uniformly at random, then the inner agent's."""

    def __init__(self, inner, k: int):
        self.inner, self.k = inner, k
        self.rng = np.random.default_rng(0)
        self.moves = 0

    def reset(self, color, seed=None):
        self.inner.reset(color, seed)
        self.rng = np.random.default_rng([0 if seed is None else seed, color])
        self.moves = 0

    def observe(self, obs):
        self.inner.observe(obs)

    def act(self, obs):
        a = self.inner.act(obs)  # keeps the inner agent's state in step
        self.moves += 1
        if self.moves <= self.k:
            legal = obs.legal_actions()
            a = int(legal[self.rng.integers(len(legal))])
        return a


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("a", help="checkpoint of network A (scores are A's)")
    p.add_argument("b", help="checkpoint of network B")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--random-moves", type=int, default=2, help="random opening moves per side")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    import torch

    torch.set_num_threads(1)
    from fogchess.nn import load_agent
    from fogchess.nn.evaluate import fmt, play_games, summarize_games

    a = RandomOpening(load_agent(args.a, "cpu", 0.0), args.random_moves)
    b = RandomOpening(load_agent(args.b, "cpu", 0.0), args.random_moves)
    t = time.time()
    games = args.games + args.games % 2
    r = summarize_games(play_games(a, b, range(games), args.seed, args.max_plies))
    r["seconds"] = time.time() - t
    r.update(a=args.a, b=args.b, random_moves=args.random_moves, seed=args.seed)
    print(fmt("A", "B", r) + f"  [{r['seconds']:.0f}s]")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(r, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
