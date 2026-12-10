"""Generate imitation-learning shards with :func:`fogchess.generate_games`.

Example::

    python -m fogchess.nn.gen_data --out runs/data/gg3k --games 3000 \\
        --teachers guardian greedy --opening-random-plies 8 --opening-random-prob 0.5

    # strong teachers (E5 with a cheaper config, E4), v2 features
    python -m fogchess.nn.gen_data --out runs/data/e5e4 --games 2000 --threads 3 \\
        --teachers search:worlds=16,kcworlds=256,states=30000 bayes:states=30000 \\
        --features 2 --belief-states 20000 --opening-random-plies 8 --opening-random-prob 0.5

writes ``shard_00000.npz``, … (``--shard-games`` games each) and
``meta.json`` (see :mod:`fogchess.nn.data` for the format). Generation is
deterministic per ``(seed, game index)`` — independent of ``--threads`` — and
an interrupted run can be continued with ``--resume`` (existing shards
are kept). Needs numpy only (no torch).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

import fogchess as fc

from .data import META_FILE, RECORD_KEYS, base_meta, read_meta, save_shard, shard_name, write_meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fogchess.nn.gen_data", description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--teachers", nargs="+", default=None, help="specs for both colours (default: guardian greedy)")
    p.add_argument("--white", nargs="+", default=None, help="specs White is drawn from (overrides --teachers)")
    p.add_argument("--black", nargs="+", default=None, help="specs Black is drawn from (overrides --teachers)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--opening-random-plies", type=int, default=0)
    p.add_argument("--opening-random-prob", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0, help="1 = sample the teacher policy, 0 = argmax")
    p.add_argument("--nodes", type=int, default=None, help="node limit for searching teachers")
    p.add_argument("--depth", type=int, default=None, help="depth limit for searching teachers")
    p.add_argument("--features", type=int, default=None, choices=[1, 2],
                   help="feature-set version of the recorded planes (default: the latest, 2)")
    p.add_argument("--belief-states", type=int, default=None,
                   help="v2: cap of the feature belief (default fogchess.DEFAULT_BELIEF_STATES)")
    p.add_argument("--shard-games", type=int, default=500)
    p.add_argument("--resume", action="store_true", help="keep existing shards of a run with the same arguments")
    p.add_argument("--quiet", action="store_true")
    return p


def generate(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    teachers = args.teachers or ["guardian", "greedy"]
    white = args.white or teachers
    black = args.black or teachers
    gen_args = {
        "white_specs": white,
        "black_specs": black,
        "games": args.games,
        "seed": args.seed,
        "max_plies": args.max_plies,
        "opening_random_plies": args.opening_random_plies,
        "opening_random_prob": args.opening_random_prob,
        "temperature": args.temperature,
        "nodes": args.nodes,
        "depth": args.depth,
        "shard_games": args.shard_games,
        "features_version": args.features if args.features is not None else fc.FEATURES_VERSION,
        "belief_states": (args.belief_states or fc.DEFAULT_BELIEF_STATES)
        if (args.features or fc.FEATURES_VERSION) >= 2 else None,
    }
    meta = None
    if (out / META_FILE).exists():
        old = read_meta(out)
        if not args.resume:
            raise SystemExit(f"{out} already holds data (use --resume or another --out)")
        if old["args"] != gen_args:
            raise SystemExit(f"{out}: --resume with different arguments:\n  {old['args']}\n  {gen_args}")
        meta = old
    done = {s["index"]: s for s in (meta or {}).get("shards", [])}
    n_shards = -(-args.games // args.shard_games)
    t_start = time.time()
    total_dec = 0
    total_gen_s = 0.0
    for i in range(n_shards):
        if i in done and (out / done[i]["file"]).exists():
            continue
        g0 = i * args.shard_games
        n = min(args.shard_games, args.games - g0)
        rec = fc.generate_games(
            white,
            black,
            n,
            seed=args.seed,
            threads=args.threads,
            max_plies=args.max_plies,
            opening_random_plies=args.opening_random_plies,
            opening_random_prob=args.opening_random_prob,
            temperature=args.temperature,
            game_offset=g0,
            nodes=args.nodes,
            depth=args.depth,
            features_version=gen_args["features_version"],
            belief_states=gen_args["belief_states"],
        )
        if meta is None:
            meta = base_meta(rec, gen_args)
        fname = shard_name(i)
        size = save_shard(out / fname, rec)
        dec = int(rec["action"].shape[0])
        total_dec += dec
        total_gen_s += float(rec["seconds"])
        reasons = np.bincount(rec["game_reason"], minlength=7)
        meta["shards"].append(
            {
                "index": i,
                "file": fname,
                "game_offset": g0,
                "games": n,
                "records": dec,
                "bytes": size,
                "raw_bytes": int(sum(np.asarray(rec[k]).nbytes for k in RECORD_KEYS)),
                "seconds": float(rec["seconds"]),
                "threads": int(rec["threads"]),
                "white_wins": int(reasons[1]),
                "black_wins": int(reasons[2]),
                "draws": int(reasons[3:].sum()),
            }
        )
        meta["shards"].sort(key=lambda s: s["index"])
        write_meta(out, meta)
        if not args.quiet:
            print(
                f"shard {i + 1}/{n_shards}: {n} games, {dec} decisions, "
                f"{dec / max(rec['seconds'], 1e-9):,.0f} decisions/s, {size / 1e6:.1f} MB "
                f"({size / max(dec, 1):.0f} B/record on disk), {rec['seconds']:.0f}s",
                flush=True,
            )
    assert meta is not None
    shards = meta["shards"]
    recs = sum(s["records"] for s in shards)
    meta["summary"] = {
        "games": sum(s["games"] for s in shards),
        "records": recs,
        "bytes": sum(s["bytes"] for s in shards),
        "white_wins": sum(s["white_wins"] for s in shards),
        "black_wins": sum(s["black_wins"] for s in shards),
        "draws": sum(s["draws"] for s in shards),
        "mean_plies": recs / max(sum(s["games"] for s in shards), 1),
        "num_planes": meta["num_planes"],
        "seconds": sum(s["seconds"] for s in shards),
        "raw_bytes_per_record": sum(s.get("raw_bytes", 0) for s in shards) / max(recs, 1),
        "disk_bytes_per_record": sum(s["bytes"] for s in shards) / max(recs, 1),
    }
    if total_dec:
        meta["summary"]["decisions_per_second"] = total_dec / max(total_gen_s, 1e-9)
    write_meta(out, meta)
    if not args.quiet:
        s = meta["summary"]
        print(
            f"done: {s['games']} games, {s['records']} decisions, "
            f"W/B/D = {s['white_wins']}/{s['black_wins']}/{s['draws']}, "
            f"{s['bytes'] / 1e6:.1f} MB in {out} ({time.time() - t_start:.1f}s)"
        )
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    generate(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
