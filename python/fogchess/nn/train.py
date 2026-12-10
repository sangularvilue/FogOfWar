"""Train :class:`~fogchess.nn.model.FogNet` on imitation shards.

Example (CPU / Apple-silicon MPS / CUDA are picked automatically)::

    python -m fogchess.nn.train --data runs/data/gg3k --out runs/train/small \\
        --blocks 6 --channels 64 --minutes 12

Losses (per batch mean):

* policy: soft-target cross-entropy between the teacher's policy and the
  softmax of the network's logits **restricted to the legal actions**;
* value: cross-entropy of the (win, draw, loss) head vs the final result
  from the mover's point of view — or, with ``--value-blend λ``, vs
  ``(1 − λ)·onehot(result) + λ·(v, 0, 1 − v)`` where ``v`` is the teacher's
  own value estimate (``AgentInfo.value`` of E4/E5; records without one keep
  the result);
* belief: cross-entropy of the 7-way per-square head vs the true board,
  **only on squares the mover cannot see** (weight ``--belief-weight``).

Logged metrics: loss components (and policy KL to the teacher), policy top-1
agreement (the net's best legal move is one of the teacher's best moves),
agreement with the move actually played, value accuracy, belief accuracy on
hidden squares vs the "predict empty" baseline, and recall of hidden enemy
pieces. Train/val are split by game. Checkpoints (``last.pt``, ``best.pt`` by
validation loss) contain the model config, the feature set (version, plane
count, belief cap: ``NNAgent`` rebuilds the matching encoder from it) and the
arguments.

Feature sets: ``--features 1`` on v2 data trains on the first 32 planes
(exactly v1), so v1 and v2 networks can be compared on the same decisions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .. import FEATURE_VERSIONS
from .data import FogData, collate, iterate_batches, load_data, to_torch
from .model import FogNet, ModelConfig, count_parameters

CHECKPOINT_FORMAT = "fogchess-nn"
CHECKPOINT_VERSION = 1


# --------------------------------------------------------------------------
# Device / mixed precision
# --------------------------------------------------------------------------


def select_device(name: str = "auto") -> torch.device:
    """``auto``: CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Amp:
    enabled: bool = False
    dtype: Optional[torch.dtype] = None
    scaler: Any = None

    def context(self, device: torch.device):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=self.dtype)

    def describe(self) -> str:
        if not self.enabled:
            return "off (float32)"
        return f"{str(self.dtype).replace('torch.', '')}{' + GradScaler' if self.scaler else ''}"


def make_amp(device: torch.device, mode: str = "auto") -> Amp:
    """Mixed precision where it helps and works. ``auto``: CUDA bf16 (fp16 +
    GradScaler on older GPUs), MPS fp16 (+ GradScaler if available), off on
    CPU; ``on``: the same but CPU uses bf16; ``bf16`` / ``fp16`` force a
    type; ``off``. Probed with a tiny forward/backward; falls back to fp32."""
    if mode == "off" or (mode == "auto" and device.type == "cpu"):
        return Amp()
    if mode in ("bf16", "fp16"):
        dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    elif device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16
    scaler = None
    if dtype == torch.float16:
        try:
            scaler = torch.amp.GradScaler(device.type)
        except Exception:  # pragma: no cover - backend without scaler support
            scaler = None
            if device.type != "cuda":
                dtype = torch.bfloat16
    amp = Amp(True, dtype, scaler)
    try:  # probe
        conv = torch.nn.Conv2d(4, 4, 3, padding=1).to(device)
        with amp.context(device):
            y = conv(torch.randn(2, 4, 8, 8, device=device)).float().sum()
        y.backward()
    except Exception as e:  # pragma: no cover - depends on the backend
        print(f"[train] mixed precision {dtype} unavailable on {device} ({e}); using float32", file=sys.stderr)
        return Amp()
    return amp


# --------------------------------------------------------------------------
# Losses / metrics
# --------------------------------------------------------------------------


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log-softmax over the legal actions (float32); illegal entries get a
    huge negative log-probability."""
    return torch.log_softmax(logits.float().masked_fill(~mask, -1e9), dim=1)


def compute_losses(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    belief_weight: float = 0.5,
    value_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Returns ``{"loss", "policy", "value", "belief"}`` (scalar tensors)."""
    mask = batch["legal_mask"]
    logp = masked_log_softmax(out["policy"], mask)
    target = batch["policy_target"]
    policy = -(target * logp.masked_fill(~mask, 0.0)).sum(1).mean()
    if "value_soft" in batch:
        value = -(batch["value_soft"] * torch.log_softmax(out["value"].float(), dim=1)).sum(1).mean()
    else:
        value = F.cross_entropy(out["value"].float(), batch["value_target"])
    bce = F.cross_entropy(out["belief"].float(), batch["belief_target"], reduction="none")
    bmask = batch["belief_mask"].float()
    belief = (bce * bmask).sum() / bmask.sum().clamp_min(1.0)
    loss = policy + value_weight * value + belief_weight * belief
    return {"loss": loss, "policy": policy, "value": value, "belief": belief}


@torch.no_grad()
def batch_stats(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Sums (not means) of the evaluation statistics of one batch."""
    mask = batch["legal_mask"]
    logits = out["policy"].float().masked_fill(~mask, -1e9)
    target = batch["policy_target"]
    top = logits.argmax(1)
    t_at = target.gather(1, top[:, None])[:, 0]
    agree = (t_at >= target.max(1).values - 1e-6).float()
    played = (top == batch["action"]).float()
    ent = -(target * torch.log(target.clamp_min(1e-12))).sum(1)
    vpred = out["value"].argmax(1)
    bpred = out["belief"].argmax(1)
    btgt = batch["belief_target"]
    hidden = batch["belief_mask"]
    occupied = hidden & (btgt > 0)
    return {
        "n": float(mask.shape[0]),
        "policy_top1": agree.sum().item(),
        "played_top1": played.sum().item(),
        "teacher_entropy": ent.sum().item(),
        "value_acc": (vpred == batch["value_target"]).float().sum().item(),
        "hidden_squares": hidden.sum().item(),
        "belief_correct": ((bpred == btgt) & hidden).sum().item(),
        "belief_empty_baseline": ((btgt == 0) & hidden).sum().item(),
        "hidden_occupied": occupied.sum().item(),
        "belief_occupied_correct": ((bpred == btgt) & occupied).sum().item(),
    }


def finish_stats(sums: Dict[str, float]) -> Dict[str, float]:
    n = max(sums.get("n", 0.0), 1.0)
    h = max(sums.get("hidden_squares", 0.0), 1.0)
    occ = max(sums.get("hidden_occupied", 0.0), 1.0)
    m = {
        "policy_top1": sums["policy_top1"] / n,
        "played_top1": sums["played_top1"] / n,
        "value_acc": sums["value_acc"] / n,
        "belief_acc_hidden": sums["belief_correct"] / h,
        "belief_baseline_empty": sums["belief_empty_baseline"] / h,
        "belief_recall_occupied": sums["belief_occupied_correct"] / occ,
        "teacher_entropy": sums["teacher_entropy"] / n,
    }
    for k in ("loss", "policy", "value", "belief"):
        if k in sums:
            m[k] = sums[k] / n
    if "policy" in m:
        m["policy_kl"] = m["policy"] - m["teacher_entropy"]
    return m


@torch.no_grad()
def evaluate(
    model: FogNet,
    data: FogData,
    idx: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    amp: Optional[Amp] = None,
    belief_weight: float = 0.5,
    value_weight: float = 1.0,
    value_blend: float = 0.0,
) -> Dict[str, float]:
    """Mean losses and metrics over records ``idx``."""
    was_training = model.training
    model.eval()
    amp = amp or Amp()
    sums: Dict[str, float] = {}
    for bidx in iterate_batches(idx, batch_size, shuffle=False, drop_last=False):
        b = to_torch(collate(data, bidx, value_blend), device)
        with amp.context(device):
            out = model(b["planes"])
        losses = compute_losses(out, b, belief_weight, value_weight)
        st = batch_stats(out, b)
        for k, v in losses.items():
            st[k] = v.item() * len(bidx)
        for k, v in st.items():
            sums[k] = sums.get(k, 0.0) + v
    model.train(was_training)
    return finish_stats(sums)


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def save_checkpoint(path: Path, model: FogNet, extra: Dict[str, Any]) -> None:
    state = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    cfg = model.config
    ckpt = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model_config": cfg.to_dict(),
        "features_version": cfg.features_version,
        "num_planes": cfg.in_planes,
        # Everything NNAgent needs to rebuild the training-time encoder.
        "features": {
            "version": cfg.features_version,
            "num_planes": cfg.in_planes,
            "belief_states": cfg.belief_states,
        },
        "state_dict": state,
        **extra,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------


class Prefetcher:
    """Runs ``make()`` items (batch collation) in a background thread."""

    def __init__(self, it: Iterator[Any], fn: Callable[[Any], Any], depth: int = 3):
        self.q: "queue.Queue[Any]" = queue.Queue(maxsize=depth)
        self._stop = threading.Event()

        def run():
            try:
                for x in it:
                    if self._stop.is_set():
                        return
                    self.q.put(fn(x))
            except BaseException as e:  # pragma: no cover - surfaced in __next__
                self.q.put(e)

        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()

    def __next__(self):
        x = self.q.get()
        if isinstance(x, BaseException):
            raise x
        return x

    def close(self):
        self._stop.set()
        with contextlib.suppress(queue.Empty):
            while True:
                self.q.get_nowait()


def param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fogchess.nn.train", description=__doc__.split("\n")[0])
    p.add_argument("--data", nargs="+", required=True, help="shard directories")
    p.add_argument("--out", required=True, help="output directory (checkpoints, log.jsonl)")
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--channels", type=int, default=96)
    p.add_argument("--se-ratio", type=int, default=4, help="squeeze-excitation ratio (0 = off)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--min-lr-frac", type=float, default=0.02, help="final LR as a fraction of --lr")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200, help="linear warm-up steps")
    p.add_argument("--steps", type=int, default=None, help="total optimiser steps (cosine schedule length)")
    p.add_argument("--epochs", type=float, default=None, help="alternative to --steps")
    p.add_argument("--minutes", type=float, default=None,
                   help="time budget (hard stop); alone, the cosine schedule runs on wall-clock time")
    p.add_argument("--belief-weight", type=float, default=0.5)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--value-blend", type=float, default=0.0,
                   help="value target = (1-λ)·result + λ·teacher value estimate (0 = result only)")
    p.add_argument("--features", type=int, default=None, choices=list(FEATURE_VERSIONS),
                   help="feature set to train on (default: the data's; 1 on v2 data = first 32 planes)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-frac", type=float, default=0.05, help="fraction of games held out")
    p.add_argument("--val-max", type=int, default=20000, help="max validation records per evaluation")
    p.add_argument("--eval-every", type=int, default=0, help="steps between evaluations (0 = ~8 per run)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-games", type=int, default=None, help="use only the first N games of the data")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps | cuda:1 ...")
    p.add_argument("--amp", default="auto", choices=["auto", "on", "off", "bf16", "fp16"])
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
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

    def log(rec: Dict[str, Any], line: Optional[str] = None) -> None:
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if line and not args.quiet:
            print(line, flush=True)

    t_load = time.time()
    if not 0.0 <= args.value_blend <= 1.0:
        raise SystemExit("--value-blend must be in [0, 1]")
    data = load_data(args.data, max_games=args.max_games, features_version=args.features)
    if data.features_version not in FEATURE_VERSIONS:
        raise SystemExit(
            f"data has feature version {data.features_version}; this fogchess build computes {list(FEATURE_VERSIONS)}"
        )
    train_idx, val_idx = data.split_by_game(args.val_frac, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    if args.val_max and val_idx.size > args.val_max:
        val_idx = np.sort(rng.choice(val_idx, args.val_max, replace=False))
    device = select_device(args.device)
    amp = make_amp(device, args.amp)
    cfg = ModelConfig(
        in_planes=data.num_planes,
        channels=args.channels,
        blocks=args.blocks,
        se_ratio=args.se_ratio,
        features_version=data.features_version,
        belief_states=data.belief_states,
    )
    model = FogNet(cfg).to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.99))

    total = {"steps": None}
    if args.steps:
        total["steps"] = int(args.steps)
    elif args.epochs:
        total["steps"] = max(1, int(args.epochs * train_idx.size / args.batch_size))
    elif not args.minutes:
        total["steps"] = max(1, int(train_idx.size / args.batch_size))  # one epoch

    # With only --minutes the cosine runs on wall-clock time: the LR reaches
    # its minimum exactly at the deadline whatever the throughput.
    time_mode = total["steps"] is None
    clock: Dict[str, Optional[float]] = {"deadline": None, "decay_start": None}

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        if time_mode:
            now = time.time()
            if clock["decay_start"] is None:
                clock["decay_start"] = now
            span = max((clock["deadline"] or now) - clock["decay_start"], 1e-9)
            frac = min((now - clock["decay_start"]) / span, 1.0)
        else:
            frac = min(max(step - args.warmup, 0) / max(total["steps"] - args.warmup, 1), 1.0)
        return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * frac))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    header = {
        "type": "config",
        "device": str(device),
        "amp": amp.describe(),
        "params": n_params,
        "model_config": cfg.to_dict(),
        "records": len(data),
        "games": data.num_games,
        "train_records": int(train_idx.size),
        "val_records": int(val_idx.size),
        "specs": data.specs,
        "features": data.feature_config(),
        "args": vars(args),
        "load_seconds": time.time() - t_load,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    log(
        header,
        f"[train] {len(data):,} records / {data.num_games:,} games ({train_idx.size:,} train, {val_idx.size:,} val) "
        f"| features v{data.features_version} ({data.num_planes} planes) "
        f"| model {args.blocks}x{args.channels} {n_params / 1e6:.2f}M params | device {device} | amp {amp.describe()}",
    )

    batches = iterate_batches(train_idx, args.batch_size, shuffle=True, seed=args.seed)
    pre = Prefetcher(batches, lambda idx: collate(data, idx, args.value_blend))
    model.train()
    best = math.inf
    step = 0
    t0 = time.time()
    t_calib = None
    window: Dict[str, float] = {}
    t_win = time.time()
    eval_every = args.eval_every
    if eval_every <= 0 and total["steps"] is not None:
        eval_every = max(total["steps"] // 8, 50)
    history: List[Dict[str, Any]] = []
    deadline = t0 + args.minutes * 60 if args.minutes else None
    clock["deadline"] = deadline
    # Time mode without --eval-every: ~8 evaluations spread over the budget.
    eval_interval = (deadline - t0) / 8 if (time_mode and eval_every <= 0) else None
    next_eval_time = t0 + eval_interval if eval_interval else None
    eval_seconds = 0.0

    def run_eval() -> Dict[str, Any]:
        nonlocal best, eval_seconds
        te = time.time()
        m = evaluate(model, data, val_idx, device, 512, amp, args.belief_weight, args.value_weight, args.value_blend)
        eval_seconds += time.time() - te
        m.update(step=step, elapsed=time.time() - t0, type="val")
        history.append(m)
        log(
            m,
            f"[val] step {step}: loss {m['loss']:.3f} (policy {m['policy']:.3f}, KL {m['policy_kl']:.3f}, "
            f"value {m['value']:.3f}, belief {m['belief']:.3f}) | top1 vs teacher {m['policy_top1']:.3f}, "
            f"played {m['played_top1']:.3f} | value acc {m['value_acc']:.3f} | belief acc (hidden) "
            f"{m['belief_acc_hidden']:.3f} vs empty {m['belief_baseline_empty']:.3f}, piece recall "
            f"{m['belief_recall_occupied']:.3f}",
        )
        extra = {
            "step": step,
            "metrics": m,
            "args": vars(args),
            "specs": data.specs,
            "train_records": int(train_idx.size),
        }
        save_checkpoint(out_dir / "last.pt", model, extra)
        if m["loss"] < best:
            best = m["loss"]
            save_checkpoint(out_dir / "best.pt", model, extra)
        return m

    try:
        while True:
            if total["steps"] is not None and step >= total["steps"]:
                break
            if deadline is not None and time.time() >= deadline:
                break
            b = to_torch(next(pre), device)
            with amp.context(device):
                out = model(b["planes"])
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
            for k, v in losses.items():
                window[k] = window.get(k, 0.0) + v.item()
            window["n"] = window.get("n", 0.0) + 1

            # Time budget: report the expected number of steps (informative).
            if time_mode and step == 20:
                t_calib = time.time()
            if time_mode and step == 70 and t_calib is not None:
                rate = 50 / (time.time() - t_calib)
                expected = step + int(rate * (deadline - time.time()))
                log(
                    {"type": "calibration", "steps_per_second": rate, "expected_steps": expected},
                    f"[train] {rate:.1f} steps/s ({rate * args.batch_size:,.0f} samples/s) -> ~{expected} steps "
                    f"in the time budget (cosine schedule on wall-clock time)",
                )

            if step % args.log_every == 0:
                dt = time.time() - t_win
                n = window.pop("n")
                rec = {k: v / n for k, v in window.items()}
                rec.update(
                    type="train",
                    step=step,
                    lr=sched.get_last_lr()[0],
                    samples_per_second=n * args.batch_size / max(dt, 1e-9),
                    elapsed=time.time() - t0,
                )
                log(
                    rec,
                    (f"step {step} ({(deadline - time.time()) / 60:.1f} min left)" if time_mode else f"step {step}/{total['steps']}")
                    + f" lr {rec['lr']:.2e} loss {rec['loss']:.3f} "
                    f"(p {rec['policy']:.3f} v {rec['value']:.3f} b {rec['belief']:.3f}) "
                    f"{rec['samples_per_second']:,.0f} samples/s",
                )
                window = {}
                t_win = time.time()
            if eval_every > 0 and step % eval_every == 0 and (total["steps"] is None or step < total["steps"]):
                run_eval()
            elif next_eval_time is not None and time.time() >= next_eval_time and time.time() < deadline - 5:
                run_eval()
                while next_eval_time <= time.time():  # skip slots the evaluation used up
                    next_eval_time += eval_interval
    finally:
        pre.close()
    final = run_eval()
    train_seconds = time.time() - t0 - eval_seconds
    summary = {
        "type": "summary",
        "steps": step,
        "samples": step * args.batch_size,
        "epochs": step * args.batch_size / max(train_idx.size, 1),
        "train_seconds": train_seconds,
        "samples_per_second": step * args.batch_size / max(train_seconds, 1e-9),
        "params": n_params,
        "best_val_loss": best,
        "final": final,
        "device": str(device),
    }
    log(
        summary,
        f"[train] done: {step} steps, {summary['epochs']:.2f} epochs, {summary['samples_per_second']:,.0f} samples/s, "
        f"best val loss {best:.3f} -> {out_dir / 'best.pt'}",
    )
    (out_dir / "summary.json").write_text(json.dumps({"header": header, "summary": summary, "history": history}, indent=2))
    log_f.close()
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    train(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
