"""Inference cost per move of a sequence-model agent (incremental KV-cache
path) vs re-running the full stream, batch 1.

    python scripts/seq_move_cost.py [CHECKPOINT] [--device cpu|mps] [--games 4] [--opponent guardian]

Without a checkpoint a randomly initialised default-size model is timed
(the cost does not depend on the weights). Reports ms per move for
``observe`` (tokenize + extend the cache, every observation) plus ``act``
(decision read-out), and for comparison one full forward pass over the
whole prefix at each decision.
"""

import argparse
import os
import sys
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--device", default="cpu")
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--opponent", default="guardian", help="engine spec of the opponent")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)

    import numpy as np
    import torch

    import fogchess as fc
    from fogchess.seq.agent import SeqAgent
    from fogchess.seq.data import prev_same_square, slot_indices
    from fogchess.seq.model import SeqConfig, SeqNet

    torch.set_num_threads(args.threads)
    if args.checkpoint:
        agent = SeqAgent(args.checkpoint, device=args.device)
    else:
        m = SeqNet(SeqConfig())
        agent = SeqAgent((m, {"format": "fogchess-seq", "model_type": m.config.model_type,
                              "token_format_version": fc.TOKEN_FORMAT_VERSION}), device=args.device)
    model = agent.model
    inc, full, moves, plies = 0.0, 0.0, 0, 0
    for g in range(args.games):
        game = fc.Game(max_plies=200)
        opp = fc.Engine(args.opponent, seed=g)
        color = g % 2
        agent.reset(color, g)
        opp.reset(1 - color, g)
        rows = []
        tok = fc.Tokenizer(color)
        while True:
            o = game.observation(color)
            t = time.perf_counter()
            agent.observe(o)
            inc += time.perf_counter() - t
            rows.append(tok.observe(o))
            opp.observe(game.observation(1 - color))
            if game.is_over():
                break
            if game.turn == color:
                t = time.perf_counter()
                a = agent.act(o)
                if args.device == "mps":
                    torch.mps.synchronize()
                inc += time.perf_counter() - t
                moves += 1
                # Full forward over the whole prefix, for comparison.
                toks = np.concatenate(rows)
                t = time.perf_counter()
                with torch.no_grad():
                    b = {"tokens": torch.from_numpy(toks[None].astype(np.int64)).to(args.device),
                         "dec_b": torch.zeros(1, dtype=torch.long, device=args.device),
                         "dec_t": torch.tensor([len(toks) - 1], device=args.device),
                         "slots": torch.from_numpy(slot_indices(toks, [len(toks) - 1])).to(args.device),
                         "prev": torch.from_numpy(prev_same_square(toks)[None]).to(args.device)}
                    model(b)
                full += time.perf_counter() - t
            else:
                a = opp.act(game.observation(1 - color))
            game.push_action(a)
            plies += 1
    print(f"{moves} moves in {args.games} games ({plies} plies, device {args.device}, {args.threads} thread(s)): "
          f"incremental {1e3 * inc / moves:.2f} ms/move (observe + act), full re-run {1e3 * full / moves:.2f} ms/move, "
          f"final stream {agent.state.length} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
