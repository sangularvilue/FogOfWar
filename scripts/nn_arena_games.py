"""Play a trained network (arg-max, T = 0) against an engine and write the
games in the layout of ``fow-arena match --out`` (only the fields that
``crates/fow-agents/examples/prior_lab.rs`` reads: ``a``, ``b``,
``games[].white`` and ``games[].moves``). The network is side "A" and is
labelled ``nn-ppo``.

Colour-balanced: game ``i`` has the network as White iff ``i`` is even, and
colour-swapped pairs share a seed (as in ``fogchess.nn.evaluate``). Each side
sees only its own observations (``fogchess.play_game``).

    python scripts/nn_arena_games.py models/ppo-e5e4-v2-6x64/best.pt search 60 9101 nn_vs_e5.json
"""

import json
import os
import sys
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import torch  # noqa: E402

torch.set_num_threads(1)

import fogchess as fc  # noqa: E402
from fogchess.nn.agent import NNAgent, load_checkpoint  # noqa: E402


def main() -> None:
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    ckpt, spec, games, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    model = load_checkpoint(ckpt, "cpu")
    agent = NNAgent(model, "cpu", 0.0, seed=seed)
    opp = fc.Engine(spec, seed=seed)
    recs = []
    t0 = time.time()
    score = 0.0
    for i in range(games):
        color = fc.WHITE if i % 2 == 0 else fc.BLACK
        white, black = (agent, opp) if color == fc.WHITE else (opp, agent)
        g = fc.play_game(white, black, max_plies=400, seed=seed * 1_000_003 + i // 2)
        s = g.outcome.score_for(color)
        score += s
        recs.append({"white": "A" if color == fc.WHITE else "B", "moves": list(g.moves())})
        print(f"game {i}: plies {g.ply} score_nn {s} ({time.time() - t0:.0f} s)", flush=True)
    with open(out, "w") as f:
        json.dump({"a": "nn-ppo", "b": spec, "games": recs}, f)
    print(f"nn score {score / games:.3f} over {games} games")


if __name__ == "__main__":
    main()
