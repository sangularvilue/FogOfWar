"""Top-1 agreement of trained networks with the human move on held-out
human games (by game; the split of ``fogchess.seq.train`` with the same
``--val-frac`` / ``--seed``, so a network pretrained on the other human
games is measured on games it never saw).

    python scripts/human_move_agreement.py runs/games/human A.pt [B.pt ...] --out runs/eval/human_top1.json

Checkpoints may be ResNets (``fogchess.nn``: fed ``FeatureEncoder`` planes
of each player's own observation stream) or sequence models
(``fogchess.seq``: one forward pass per stream). Every decision of both
players counts; the arg-max legal action of the network is compared with
the move played. Also reports the agreement when only decisions after
the opening (ply >= 10) count.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np


def resnet_predictions(model, ckpt, data, games, device="cpu"):
    import torch

    import fogchess as fc
    from fogchess.nn.agent import make_encoder

    preds = {}
    for g in games:
        decs = np.flatnonzero(data.game == g)
        acts = data.action[decs]
        game = fc.Game()
        enc = [make_encoder(ckpt), make_encoder(ckpt)]
        for c in (0, 1):
            enc[c].reset(c)
            enc[c].observe(game.observation(c))
        planes, legal = [], []
        for a in acts:
            mover = game.turn
            o = game.observation(mover)
            planes.append(enc[mover].planes_u8())
            legal.append(o.legal_actions())
            game.push(o.action_to_move(int(a)))
            for c in (0, 1):
                enc[c].observe(game.observation(c))
        with torch.no_grad():
            logits = model(torch.from_numpy(np.stack(planes)).to(device))["policy"].float().cpu().numpy()
        for d, lg, la in zip(decs, logits, legal):
            la = np.asarray(la)
            preds[int(d)] = int(la[np.argmax(lg[la])])
    return preds


def seq_predictions(model, data, streams, device="cpu"):
    import torch

    from fogchess.seq.data import collate, length_batches, to_torch

    preds = {}
    for bs in length_batches(data, streams, 16384, shuffle=False):
        b = to_torch(collate(data, bs), device)
        with torch.no_grad():
            lg = model(b)["policy"].float().masked_fill(~b["legal_mask"], -1e9)
        for d, a in zip(b["decision"].cpu().numpy(), lg.argmax(1).cpu().numpy()):
            preds[int(d)] = int(a)
    return preds


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("games", help="compact human games directory (python -m fogchess.seq.data human ...)")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    import torch

    torch.set_num_threads(1)
    from fogchess.nn.agent import is_seq_checkpoint, load_checkpoint
    from fogchess.seq.data import load_seq_data

    data = load_seq_data(args.games)
    _, val_streams = data.split_by_game(args.val_frac, seed=args.seed)
    val_games = np.unique(val_streams // 2)
    decs = data.decisions_of(val_streams)
    out = {"games": int(val_games.size), "decisions": int(decs.size), "val_frac": args.val_frac,
           "seed": args.seed, "results": {}}
    for ck in args.checkpoints:
        t = time.time()
        model, ckpt = load_checkpoint(ck)
        if is_seq_checkpoint(ckpt):
            preds = seq_predictions(model, data, val_streams)
        else:
            preds = resnet_predictions(model, ckpt, data, val_games)
        hit = np.array([preds[int(d)] == int(data.action[d]) for d in decs])
        late = data.ply[decs] >= 10
        n = hit.size
        r = {
            "top1": float(hit.mean()),
            "ci95": float(1.96 * hit.std(ddof=1) / np.sqrt(n)),
            "top1_ply10plus": float(hit[late].mean()),
            "seconds": time.time() - t,
        }
        out["results"][ck] = r
        print(f"{ck}: human-move top-1 {r['top1']:.3f} ± {r['ci95']:.3f} ({n} decisions, {val_games.size} games; "
              f"ply >= 10: {r['top1_ply10plus']:.3f}) [{r['seconds']:.0f}s]", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
