"""Train :class:`~fogchess.seq.model.SeqNet` on compact games directories.

Example (CPU / Apple-silicon MPS / CUDA picked automatically)::

    python -m fogchess.seq.train --games runs/games/e5e4_v2 --out runs/seq/e5e4 --steps 4000

A batch is a set of whole token streams (one player's view of one game)
of similar length, about ``--tokens`` padded tokens in total; one forward
pass gives every decision of every stream. Losses (mean over the batch's
decisions): soft-target cross-entropy of the teacher policy over the legal
actions; W/D/L cross-entropy vs the result (``--value-blend λ`` mixes in
the teacher's value estimate; per-decision value weights drop timeouts of
human games); ``--belief-weight`` × cross-entropy of the belief head vs the
true board on the squares the player cannot see (``--no-belief`` removes
the head). Train/validation split by game, identical to
``fogchess.nn.train`` on the same game ids (``--val-frac``, ``--seed``).

Checkpoints (``best.pt`` by validation loss, ``last.pt``) record the format
(``fogchess-seq``), the model type, the token-format version, the model
config, the arguments and the metrics; :class:`fogchess.seq.SeqAgent` and
``fogchess.nn.agent.load_agent`` load them. ``--init CKPT`` starts from a
checkpoint's weights (fine-tuning, e.g. after pretraining on human games).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

import fogchess as fc

from ..nn.train import Prefetcher, make_amp, masked_log_softmax, param_groups, select_device
from .data import SeqData, collate, length_batches, load_seq_data, to_torch
from .model import FIRST_ARCHITECTURE, SeqConfig, SeqNet, count_parameters

CHECKPOINT_FORMAT = "fogchess-seq"
CHECKPOINT_VERSION = 1


def compute_losses(out, batch, belief_weight: float = 0.5, value_weight: float = 1.0) -> Dict[str, torch.Tensor]:
    mask = batch["legal_mask"]
    logp = masked_log_softmax(out["policy"], mask)
    policy = -(batch["policy_target"] * logp.masked_fill(~mask, 0.0)).sum(1).mean()
    vlogp = torch.log_softmax(out["value"].float(), dim=1)
    if "value_soft" in batch:
        vl = -(batch["value_soft"] * vlogp).sum(1)
    else:
        vl = F.nll_loss(vlogp, batch["value_target"], reduction="none")
    w = batch["value_weight"]
    value = (vl * w).sum() / w.sum().clamp_min(1e-6)
    loss = policy + value_weight * value
    res = {"policy": policy, "value": value}
    if "belief" in out:
        bce = F.cross_entropy(out["belief"].float(), batch["belief_target"], reduction="none")
        bm = batch["belief_mask"].float()
        belief = (bce * bm).sum() / bm.sum().clamp_min(1.0)
        loss = loss + belief_weight * belief
        res["belief"] = belief
    res["loss"] = loss
    return res


@torch.no_grad()
def batch_stats(out, batch) -> Dict[str, float]:
    """Sums of the evaluation statistics (as ``fogchess.nn.train``)."""
    mask = batch["legal_mask"]
    logits = out["policy"].float().masked_fill(~mask, -1e9)
    target = batch["policy_target"]
    top = logits.argmax(1)
    t_at = target.gather(1, top[:, None])[:, 0]
    agree = (t_at >= target.max(1).values - 1e-6).float()
    ent = -(target * torch.log(target.clamp_min(1e-12))).sum(1)
    vw = batch["value_weight"] > 0
    s = {
        "n": float(mask.shape[0]),
        "policy_top1": agree.sum().item(),
        "played_top1": (top == batch["action"]).float().sum().item(),
        "teacher_entropy": ent.sum().item(),
        "value_n": vw.float().sum().item(),
        "value_acc": ((out["value"].argmax(1) == batch["value_target"]) & vw).float().sum().item(),
    }
    if "belief" in out:
        bpred = out["belief"].argmax(1)
        btgt = batch["belief_target"]
        hidden = batch["belief_mask"]
        occ = hidden & (btgt > 0)
        s.update(
            hidden_squares=hidden.sum().item(),
            belief_correct=((bpred == btgt) & hidden).sum().item(),
            belief_empty_baseline=((btgt == 0) & hidden).sum().item(),
            hidden_occupied=occ.sum().item(),
            belief_occupied_correct=((bpred == btgt) & occ).sum().item(),
        )
    return s


def finish_stats(sums: Dict[str, float]) -> Dict[str, float]:
    n = max(sums.get("n", 0.0), 1.0)
    m = {
        "policy_top1": sums["policy_top1"] / n,
        "played_top1": sums["played_top1"] / n,
        "value_acc": sums["value_acc"] / max(sums.get("value_n", 0.0), 1.0),
        "teacher_entropy": sums["teacher_entropy"] / n,
        "decisions": int(n),
    }
    if "hidden_squares" in sums:
        h = max(sums["hidden_squares"], 1.0)
        m.update(
            belief_acc_hidden=sums["belief_correct"] / h,
            belief_baseline_empty=sums["belief_empty_baseline"] / h,
            belief_recall_occupied=sums["belief_occupied_correct"] / max(sums["hidden_occupied"], 1.0),
        )
    for k in ("loss", "policy", "value", "belief"):
        if k in sums:
            m[k] = sums[k] / n
    if "policy" in m:
        m["policy_kl"] = m["policy"] - m["teacher_entropy"]
    return m


@torch.no_grad()
def evaluate(model: SeqNet, data: SeqData, streams: np.ndarray, device, token_budget: int = 16384,
             belief_weight: float = 0.5, value_weight: float = 1.0, value_blend: float = 0.0, amp=None) -> Dict[str, float]:
    was = model.training
    model.eval()
    sums: Dict[str, float] = {}
    for bs in length_batches(data, streams, token_budget, shuffle=False):
        b = to_torch(collate(data, bs, value_blend), device)
        if amp is not None and amp.enabled:
            with amp.context(device):
                out = model(b)
        else:
            out = model(b)
        nb = b["dec_b"].shape[0]
        st = batch_stats(out, b)
        for k, v in compute_losses(out, b, belief_weight, value_weight).items():
            st[k] = v.item() * nb
        for k, v in st.items():
            sums[k] = sums.get(k, 0.0) + v
    model.train(was)
    return finish_stats(sums)


def save_checkpoint(path: Path, model: SeqNet, extra: Dict[str, Any]) -> None:
    cfg = model.config
    ckpt = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model_type": cfg.model_type,
        "token_format_version": cfg.token_format_version,
        "model_config": cfg.to_dict(),
        "state_dict": {k: v.detach().to("cpu") for k, v in model.state_dict().items()},
        **extra,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fogchess.seq.train", description=__doc__.split("\n")[0])
    p.add_argument("--games", nargs="+", required=True, help="compact games directories (fogchess.seq.data)")
    p.add_argument("--out", required=True)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--decoder-layers", type=int, default=2, help="slot (board) layers of the decoder")
    p.add_argument("--decoder-cross", action=argparse.BooleanOptionalAction, default=False,
                   help="decoder slots also cross-attend to the token stream")
    p.add_argument("--no-belief", action="store_true", help="no auxiliary belief head")
    p.add_argument("--square-link", action=argparse.BooleanOptionalAction, default=True,
                   help="trunk blocks also read the previous token about the same square (SeqConfig.square_link)")
    p.add_argument("--pair-policy", action=argparse.BooleanOptionalAction, default=True,
                   help="policy logits add a from-slot x to-slot attention score (SeqConfig.pair_policy)")
    p.add_argument("--first-architecture", action="store_true",
                   help="the README's first architecture: --decoder-layers 1 --decoder-cross --no-square-link "
                        "--no-pair-policy")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tokens", type=int, default=8192, help="padded tokens per batch (B * T_max)")
    p.add_argument("--max-decisions", type=int, default=None, help="decisions per stream per step (random subset)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-frac", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--epochs", type=float, default=None, help="alternative to --steps (passes over the train streams)")
    p.add_argument("--minutes", type=float, default=None, help="time budget (hard stop)")
    p.add_argument("--belief-weight", type=float, default=0.5)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--value-blend", type=float, default=0.0)
    p.add_argument("--timeout-value-weight", type=float, default=0.0, help="value-loss weight of games lost on time")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--max-games", type=int, default=None, help="first N games of each directory")
    p.add_argument("--train-games", type=int, default=None,
                   help="use only N of the training games (data scaling; the validation games are unchanged)")
    p.add_argument("--eval-every", type=int, default=0, help="steps between evaluations (0 = ~8 per run)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--init", default=None, help="start from this checkpoint's weights (fine-tuning)")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="off", choices=["auto", "on", "off", "bf16", "fp16"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quiet", action="store_true")
    return p


def train(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    log_f = open(out_dir / "log.jsonl", "a")

    def log(rec, line=None):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if line and not args.quiet:
            print(line, flush=True)

    t_load = time.time()
    data = load_seq_data(args.games, max_games=args.max_games, timeout_value_weight=args.timeout_value_weight)
    train_s, val_s = data.split_by_game(args.val_frac, seed=args.seed)
    if args.train_games:
        rng = np.random.default_rng(args.seed + 7)
        games = np.unique(train_s // 2)
        keep = np.sort(rng.choice(games, min(args.train_games, games.size), replace=False))
        train_s = train_s[np.isin(train_s // 2, keep)]
    n_train_dec = int(sum(data.stream_decisions[s].size for s in train_s))
    device = select_device(args.device)
    amp = make_amp(device, args.amp)
    if args.init:
        from .agent import load_seq_checkpoint

        model, init_ckpt = load_seq_checkpoint(args.init, device)
        cfg = model.config
        model.train()
    else:
        cfg = SeqConfig(
            d_model=args.d_model, layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio,
            decoder_layers=args.decoder_layers, decoder_cross=args.decoder_cross,
            belief_head=not args.no_belief, dropout=args.dropout, square_link=args.square_link,
            pair_policy=args.pair_policy,
        )
        if args.first_architecture:
            cfg = SeqConfig(**{**cfg.to_dict(), **FIRST_ARCHITECTURE})
        model = SeqNet(cfg).to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.98))
    lens = data.stream_lengths()[train_s]
    steps_per_epoch = max(1, int(round(lens.sum() * 1.08 / args.tokens)))  # ~8% padding
    total = args.steps or (int(args.epochs * steps_per_epoch) if args.epochs else None)
    time_mode = total is None
    if time_mode and not args.minutes:
        total, time_mode = steps_per_epoch, False
    clock = {"start": None, "deadline": None}

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        if time_mode:
            now = time.time()
            clock["start"] = clock["start"] or now
            frac = min((now - clock["start"]) / max(clock["deadline"] - clock["start"], 1e-9), 1.0)
        else:
            frac = min((step - args.warmup) / max(total - args.warmup, 1), 1.0)
        return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * frac))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    header = {
        "type": "config",
        "device": str(device),
        "amp": amp.describe(),
        "params": n_params,
        "model_type": cfg.model_type,
        "token_format_version": cfg.token_format_version,
        "model_config": cfg.to_dict(),
        "records": len(data),
        "games": data.num_games,
        "train_streams": int(train_s.size),
        "train_games": int(np.unique(train_s // 2).size),
        "train_records": n_train_dec,
        "val_streams": int(val_s.size),
        "val_records": int(sum(data.stream_decisions[s].size for s in val_s)),
        "specs": sorted({s for m in data.metas for s in m.get("specs", [])}),
        "sources": data.sources,
        "steps_per_epoch": steps_per_epoch,
        "args": vars(args),
        "load_seconds": time.time() - t_load,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    log(header, f"[seq] {len(data):,} decisions / {data.num_games:,} games ({header['train_games']} train games, "
                f"{n_train_dec:,} train decisions, {header['val_records']:,} val) | model d{cfg.d_model} x{cfg.layers} "
                f"+ dec {cfg.decoder_layers}{'' if cfg.decoder_cross else ' (no cross)'} belief={cfg.belief_head} "
                f"{'square-link ' if cfg.square_link else ''}{'pair-policy ' if cfg.pair_policy else ''}"
                f"{n_params / 1e6:.2f}M params | device {device} | ~{steps_per_epoch} steps/epoch")

    batches = length_batches(data, train_s, args.tokens, shuffle=True, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    pre = Prefetcher(batches, lambda s: collate(data, s, args.value_blend, args.max_decisions, rng))
    model.train()
    best = math.inf
    step = 0
    t0 = time.time()
    deadline = t0 + args.minutes * 60 if args.minutes else None
    clock["deadline"] = deadline
    eval_every = args.eval_every or (max(total // 8, 50) if total else 0)
    eval_interval = (deadline - t0) / 8 if (time_mode and not args.eval_every) else None
    next_eval = t0 + eval_interval if eval_interval else None
    eval_seconds = 0.0
    history: List[Dict[str, Any]] = []
    window: Dict[str, float] = {}
    t_win = time.time()
    decisions_seen = 0

    def run_eval():
        nonlocal best, eval_seconds
        te = time.time()
        m = evaluate(model, data, val_s, device, belief_weight=args.belief_weight, value_weight=args.value_weight,
                     value_blend=args.value_blend, amp=amp)
        eval_seconds += time.time() - te
        m.update(step=step, elapsed=time.time() - t0, type="val")
        history.append(m)
        bel = (f" | belief acc (hidden) {m['belief_acc_hidden']:.3f} vs empty {m['belief_baseline_empty']:.3f}, "
               f"piece recall {m['belief_recall_occupied']:.3f}") if "belief_acc_hidden" in m else ""
        log(m, f"[val] step {step}: loss {m['loss']:.3f} (policy {m['policy']:.3f}, KL {m['policy_kl']:.3f}, "
               f"value {m['value']:.3f}) | top1 vs teacher {m['policy_top1']:.3f}, played {m['played_top1']:.3f} "
               f"| value acc {m['value_acc']:.3f}{bel}")
        extra = {"step": step, "metrics": m, "args": vars(args), "train_records": n_train_dec,
                 "specs": header["specs"], "sources": data.sources}
        save_checkpoint(out_dir / "last.pt", model, extra)
        if m["loss"] < best:
            best = m["loss"]
            save_checkpoint(out_dir / "best.pt", model, extra)
        return m

    try:
        while True:
            if total is not None and not time_mode and step >= total:
                break
            if deadline is not None and time.time() >= deadline:
                break
            b = to_torch(next(pre), device)
            if amp.enabled:
                with amp.context(device):
                    out = model(b)
            else:
                out = model(b)
            losses = compute_losses(out, b, args.belief_weight, args.value_weight)
            opt.zero_grad(set_to_none=True)
            if amp.scaler is not None:
                amp.scaler.scale(losses["loss"]).backward()
                amp.scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                amp.scaler.step(opt)
                amp.scaler.update()
            else:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            step += 1
            nb = int(b["dec_b"].shape[0])
            decisions_seen += nb
            for k, v in losses.items():
                window[k] = window.get(k, 0.0) + v.item()
            window["n"] = window.get("n", 0.0) + 1
            window["dec"] = window.get("dec", 0.0) + nb
            if step % args.log_every == 0:
                dt = time.time() - t_win
                n = window.pop("n")
                dec = window.pop("dec")
                rec = {k: v / n for k, v in window.items()}
                rec.update(type="train", step=step, lr=sched.get_last_lr()[0], decisions_per_second=dec / max(dt, 1e-9),
                           decisions_per_step=dec / n, elapsed=time.time() - t0)
                left = f"({(deadline - time.time()) / 60:.1f} min left)" if deadline else f"/{total}"
                log(rec, f"step {step}{left} lr {rec['lr']:.2e} loss {rec['loss']:.3f} (p {rec['policy']:.3f} "
                         f"v {rec['value']:.3f}" + (f" b {rec['belief']:.3f}" if "belief" in rec else "")
                         + f") {rec['decisions_per_second']:,.0f} decisions/s, {rec['decisions_per_step']:.0f}/step")
                window = {}
                t_win = time.time()
            if eval_every and step % eval_every == 0 and (total is None or step < total):
                run_eval()
            elif next_eval is not None and time.time() >= next_eval and time.time() < deadline - 5:
                run_eval()
                while next_eval <= time.time():
                    next_eval += eval_interval
    finally:
        pre.close()
    final = run_eval()
    train_seconds = time.time() - t0 - eval_seconds
    summary = {
        "type": "summary",
        "steps": step,
        "decisions": decisions_seen,
        "epochs": decisions_seen / max(n_train_dec, 1),
        "train_seconds": train_seconds,
        "decisions_per_second": decisions_seen / max(train_seconds, 1e-9),
        "params": n_params,
        "best_val_loss": best,
        "final": final,
        "device": str(device),
    }
    log(summary, f"[seq] done: {step} steps, {summary['epochs']:.2f} epochs, "
                 f"{summary['decisions_per_second']:,.0f} decisions/s, best val loss {best:.3f} -> {out_dir / 'best.pt'}")
    (out_dir / "summary.json").write_text(json.dumps({"header": header, "summary": summary, "history": history}, indent=2))
    log_f.close()
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    train(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
