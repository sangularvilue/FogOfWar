"""PPO fine-tuning of a policy network on :class:`fogchess.VecEnv`, with a
KL penalty towards the frozen imitation policy and a minimal PFSP league.

Example (CPU here, Apple-silicon MPS or CUDA picked automatically)::

    python -m fogchess.rl.ppo --init models/e5e4-imitation-v2-6x64/best.pt \\
        --out runs/rl/ppo1 --minutes 150 --envs 64 --rollout 32 \\
        --engines "bayes:states=30000@3" "guardian@1" --league-init --threads 2

Algorithm (one iteration):

1. **Rollout**: ``--envs`` games × ``--rollout`` learner steps. The learner
   samples its masked softmax (T = 1); the frozen reference (the init
   network) is evaluated on the same planes for the KL term. External
   opponents (league snapshots) sample their own policies from their own
   planes. Rewards are +1/0/−1 at the end of a game (no shaping), γ = 1.
2. **GAE(λ)** on the scalar value ``P(win) − P(loss)`` of the W/D/L head; a
   ``max_plies`` draw is a terminal draw (the referee ends the game there).
3. **Update** (``--epochs`` × minibatches, advantages normalised per
   batch): clipped surrogate + ``--vf-coef`` × soft-W/D/L cross-entropy to
   the λ-return (``(max(R,0), 1−|R|, max(−R,0))``) − ``--ent-coef`` ×
   entropy + β × KL(π ‖ π_init) over the legal actions + ``--belief-coef``
   × belief cross-entropy on hidden squares (labels from
   ``VecEnv.belief_targets()``, the env's separate label channel — never an
   input). β anneals linearly from ``--kl-coef`` to ``--kl-coef-final``
   over the run. BatchNorm stays frozen (eval statistics). The first
   ``--value-warmup`` iterations train only the value and belief heads
   (trunk and policy fixed) so the critic adapts to the learner's games
   before the policy moves.
4. **League**: every ``--snapshot-every`` iterations the learner is frozen
   into a snapshot (``external:snapN``); opponents are drawn per game from
   registry engines + active snapshots with PFSP weights
   (:mod:`fogchess.rl.league`).

Outputs in ``--out``: ``log.jsonl`` (one record per iteration), ``last.pt``
/ ``best.pt`` (checkpoints in the supervised format: ``NNAgent``,
``fogchess.nn.evaluate`` and the GUI load them unchanged; ``best.pt`` is
the final network), ``snapshots/snap_<iter>.pt``, ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

import fogchess as fc

from ..nn.train import save_checkpoint, select_device
from ..nn.model import count_parameters
from .league import League, parse_weighted
from .policy import FogNetPolicy, load_policy, masked_log_softmax, wdl_target


# --------------------------------------------------------------------------
# Sampling / env driving
# --------------------------------------------------------------------------


def sample_actions(logp: torch.Tensor, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
    """One action per row of masked log-probabilities (CPU tensor).
    ``temperature <= 0``: arg-max."""
    lp = logp.detach().cpu().numpy().astype(np.float64)
    if temperature <= 0:
        return lp.argmax(1)
    z = lp / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    cdf = np.cumsum(p, axis=1)
    u = rng.random(len(p))[:, None] * cdf[:, -1:]
    a = (cdf < u).sum(1)
    a = np.minimum(a, p.shape[1] - 1)
    bad = p[np.arange(len(p)), a] <= 0  # numerical edge: fall back to arg-max
    a[bad] = lp[bad].argmax(1)
    return a


@torch.no_grad()
def act(policy: Any, obs: Dict[str, Any], device: Any, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
    """Actions of a frozen policy for a results dict / external request."""
    batch = policy.batch_from(obs, device)
    mask = torch.from_numpy(obs["action_mask"]).to(device)
    logp = masked_log_softmax(policy.policy_value(batch)["logits"], mask)
    return sample_actions(logp.cpu(), rng, temperature)


def select_rows(obs: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    """Rows ``idx`` of a tensor-input request (planes + masks)."""
    if "raw" in obs:
        raise NotImplementedError("row selection of raw streams (sequence models) is not implemented")
    return {"planes": obs["planes"][idx], "action_mask": obs["action_mask"][idx]}


def drive_externals(env: fc.VecEnv, out: Optional[Dict[str, Any]], policy_for, device, rng, temperature=1.0):
    """Answers external opponents until every env waits for the learner;
    ``policy_for(opponent_id)`` gives the frozen policy of an external id.
    Returns ``(results dict, external moves made)``."""
    moves = 0
    while out is None:
        req = env.external_requests()
        opp = req["opponent"]
        acts = np.empty(len(opp), np.int64)
        for oid in np.unique(opp):
            idx = np.flatnonzero(opp == oid)
            acts[idx] = act(policy_for(int(oid)), select_rows(req, idx), device, rng, temperature)
        moves += len(opp)
        out = env.step_external(req["env"], acts)
    return out, moves


# --------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fogchess.rl.ppo", description=__doc__.split("\n")[0])
    p.add_argument("--init", required=True, help="checkpoint to start from (and KL reference)")
    p.add_argument("--out", required=True)
    p.add_argument("--minutes", type=float, default=None, help="wall-clock budget (stops after the running iteration)")
    p.add_argument("--iterations", type=int, default=None, help="iteration budget")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--rollout", type=int, default=32, help="learner steps per env per iteration")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lr-final-frac", type=float, default=0.3, help="linear LR decay to this fraction")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--kl-coef", type=float, default=0.1, help="initial β of KL(π ‖ π_init)")
    p.add_argument("--kl-coef-final", type=float, default=0.02, help="β at the end of the run (linear)")
    p.add_argument("--belief-coef", type=float, default=0.25)
    p.add_argument("--target-kl", type=float, default=0.03, help="stop the epoch loop when approx KL(old‖new) exceeds this")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--value-warmup", type=int, default=5, help="first iterations: value + belief heads only")
    p.add_argument("--warmup-lr", type=float, default=2e-4, help="learning rate of the value warm-up")
    p.add_argument("--engines", nargs="*", default=["bayes:states=30000@3", "guardian@1"],
                   help="engine opponents with base weights (spec@weight)")
    p.add_argument("--league-init", action="store_true", help="the init network is a pinned league snapshot")
    p.add_argument("--snapshot-every", type=int, default=10, help="iterations between learner snapshots (0 = none)")
    p.add_argument("--snapshot-share", type=float, default=0.3, help="share of games vs snapshots")
    p.add_argument("--max-snapshots", type=int, default=4, help="active (unpinned) snapshots")
    p.add_argument("--snapshot-temperature", type=float, default=1.0)
    p.add_argument("--pfsp-power", type=float, default=1.0)
    p.add_argument("--pfsp-floor", type=float, default=0.05)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--threads", type=int, default=2, help="VecEnv rayon threads")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--quiet", action="store_true")
    return p


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = Path(args.out)
        (self.out / "snapshots").mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        if args.torch_threads:
            torch.set_num_threads(args.torch_threads)
        self.rng = np.random.default_rng(args.seed)
        self.device = select_device(args.device)
        self.policy: FogNetPolicy = load_policy(args.init, self.device)
        self.ref = self.policy.frozen_copy()
        self.policy.train()
        self.features = self.policy.features
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=args.lr, eps=1e-5)
        warm = getattr(self.policy, "warmup_parameters", None)
        keep = {id(p) for p in (warm() if warm else self.policy.parameters())}
        self.frozen_in_warmup = [p for p in self.policy.parameters() if id(p) not in keep]
        self.league = League(
            parse_weighted(args.engines),
            snapshot_share=args.snapshot_share,
            max_snapshots=args.max_snapshots,
            power=args.pfsp_power,
            floor=args.pfsp_floor,
        )
        if args.league_init:
            self.league.add_snapshot("init", self.ref, 0, pinned=True)
        self.env = fc.VecEnv(
            args.envs,
            self.league.mix(),
            seed=args.seed,
            threads=args.threads,
            max_plies=args.max_plies,
            features_version=self.features["version"],
            belief_states=self.features["belief_states"],
        )
        self.log_f = open(self.out / "log.jsonl", "a")
        self.iteration = 0
        self.samples = 0
        self.t0 = time.time()
        self.history: List[Dict[str, Any]] = []
        self.opp_totals: Dict[str, List[int]] = {}

    # -- helpers --------------------------------------------------------------

    def log(self, rec: Dict[str, Any], line: Optional[str] = None) -> None:
        self.log_f.write(json.dumps(rec) + "\n")
        self.log_f.flush()
        if line and not self.args.quiet:
            print(line, flush=True)

    def progress(self) -> float:
        a = self.args
        f = 0.0
        if a.minutes:
            f = max(f, (time.time() - self.t0) / (a.minutes * 60))
        if a.iterations:
            f = max(f, self.iteration / a.iterations)
        return min(f, 1.0)

    def done(self) -> bool:
        a = self.args
        if a.iterations is not None and self.iteration >= a.iterations:
            return True
        return bool(a.minutes) and time.time() - self.t0 >= a.minutes * 60

    def policy_for(self, oid: int):
        return self.league.policy_of(self.env.opponent_names[oid])

    def checkpoint(self, path: Path, metrics: Dict[str, Any]) -> None:
        extra = {
            "step": self.iteration,
            "metrics": metrics,
            "args": vars(self.args),
            "rl": {
                "algorithm": "ppo",
                "init": str(self.args.init),
                "iteration": self.iteration,
                "samples": self.samples,
                "league": self.league.table(),
            },
        }
        save_checkpoint(path, self.policy.net, extra)

    # -- rollout --------------------------------------------------------------

    @torch.no_grad()
    def rollout(self, out: Dict[str, Any]) -> Dict[str, Any]:
        a, env, dev = self.args, self.env, self.device
        T, N = a.rollout, a.envs
        C = out["planes"].shape[1]
        buf = {
            "planes": np.empty((T, N, C, 8, 8), np.uint8),
            "mask": np.empty((T, N, fc.NUM_ACTIONS), bool),
            "ref_logp": np.empty((T, N, fc.NUM_ACTIONS), np.float32),
            "action": np.empty((T, N), np.int64),
            "logp": np.empty((T, N), np.float32),
            "value": np.empty((T, N), np.float32),
            "reward": np.empty((T, N), np.float32),
            "done": np.empty((T, N), np.float32),
            "label": np.empty((T, N, 8, 8), np.uint8),
            "hidden": np.empty((T, N, 8, 8), bool),
        }
        t_nn = t_env = 0.0
        ext_moves = 0
        episodes: List[Dict[str, Any]] = []
        names = env.opponent_names
        for t in range(T):
            t1 = time.time()
            batch = self.policy.batch_from(out, dev)
            mask = torch.from_numpy(out["action_mask"]).to(dev)
            pv = self.policy.policy_value(batch)
            logp_all = masked_log_softmax(pv["logits"], mask).cpu()
            ref_logp = masked_log_softmax(self.ref.policy_value(batch)["logits"], mask).cpu()
            actions = sample_actions(logp_all, self.rng)
            buf["planes"][t] = out["planes"]
            buf["mask"][t] = out["action_mask"]
            buf["ref_logp"][t] = ref_logp.numpy()
            buf["action"][t] = actions
            buf["logp"][t] = logp_all.numpy()[np.arange(N), actions]
            buf["value"][t] = pv["value"].float().cpu().numpy()
            lab, hid = env.belief_targets()  # LABELS for the belief loss only
            buf["label"][t] = lab
            buf["hidden"][t] = hid
            t2 = time.time()
            out = env.step(actions)
            out, m = drive_externals(env, out, self.policy_for, dev, self.rng, a.snapshot_temperature)
            ext_moves += m
            t3 = time.time()
            t_nn += t2 - t1
            t_env += t3 - t2
            buf["reward"][t] = out["reward"]
            buf["done"][t] = (out["terminated"] | out["truncated"]).astype(np.float32)
            ep = out["episodes"]
            names = env.opponent_names
            for k in range(len(ep["env"])):
                name = names[int(ep["opponent"][k])]
                res = int(ep["result"][k])
                self.league.record(name, res)
                tot = self.opp_totals.setdefault(name, [0, 0, 0])
                tot[1 - res] += 1  # [wins, draws, losses]
                episodes.append({"opponent": name, "result": res, "color": int(ep["color"][k]),
                                 "plies": int(ep["plies"][k]), "reason": int(ep["reason"][k])})
        batch = self.policy.batch_from(out, dev)
        last_value = self.policy.policy_value(batch)["value"].float().cpu().numpy()
        # GAE(λ); a done transition has no successor value.
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - buf["done"][t]
            nextv = last_value if t == T - 1 else buf["value"][t + 1]
            delta = buf["reward"][t] + a.gamma * nextv * nonterm - buf["value"][t]
            last = delta + a.gamma * a.gae_lambda * nonterm * last
            adv[t] = last
        buf["adv"] = adv
        buf["ret"] = np.clip(adv + buf["value"], -1.0, 1.0)
        return {"buf": buf, "out": out, "episodes": episodes, "t_nn": t_nn, "t_env": t_env, "ext_moves": ext_moves}

    # -- update ---------------------------------------------------------------

    def update(self, buf: Dict[str, np.ndarray]) -> Dict[str, float]:
        a, dev = self.args, self.device
        flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in buf.items()}
        n = flat["action"].shape[0]
        adv = flat["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        frac = self.progress()
        beta = a.kl_coef + (a.kl_coef_final - a.kl_coef) * frac
        warm = self.iteration < a.value_warmup
        lr = a.warmup_lr if warm else a.lr * (1.0 - (1.0 - a.lr_final_frac) * frac)
        for g in self.opt.param_groups:
            g["lr"] = lr
        sums: Dict[str, float] = {}
        count = 0
        stopped = False
        self.policy.train()
        for epoch in range(a.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, a.minibatch):
                idx = perm[s : s + a.minibatch]
                batch = self.policy.batch_from({"planes": flat["planes"][idx]}, dev)
                mask = torch.from_numpy(flat["mask"][idx]).to(dev)
                act_t = torch.from_numpy(flat["action"][idx]).to(dev)
                old = torch.from_numpy(flat["logp"][idx]).to(dev)
                ref = torch.from_numpy(flat["ref_logp"][idx]).to(dev)
                adv_t = torch.from_numpy(adv[idx]).to(dev)
                ret = torch.from_numpy(flat["ret"][idx]).to(dev)
                out = self.policy.policy_value(batch)
                logp_all = masked_log_softmax(out["logits"], mask)
                logp = logp_all.gather(1, act_t[:, None])[:, 0]
                ratio = torch.exp(logp - old)
                pg = -torch.min(ratio * adv_t, ratio.clamp(1 - a.clip, 1 + a.clip) * adv_t).mean()
                p = torch.exp(logp_all)
                ent = -(p * logp_all).sum(1).mean()
                kl_ref = (p * (logp_all - ref)).sum(1).mean()
                if "value_logits" in out:
                    vloss = -(wdl_target(ret) * torch.log_softmax(out["value_logits"].float(), 1)).sum(1).mean()
                else:
                    vloss = F.mse_loss(out["value"].float(), ret)
                bel = torch.zeros((), device=dev)
                if a.belief_coef > 0 and "belief" in out:
                    lab = torch.from_numpy(flat["label"][idx]).to(dev).long()
                    hid = torch.from_numpy(flat["hidden"][idx]).to(dev).float()
                    ce = F.cross_entropy(out["belief"].float(), lab, reduction="none")
                    bel = (ce * hid).sum() / hid.sum().clamp_min(1.0)
                if warm:
                    loss = a.vf_coef * vloss + a.belief_coef * bel
                else:
                    loss = pg + a.vf_coef * vloss - a.ent_coef * ent + beta * kl_ref + a.belief_coef * bel
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if warm:
                    for p in self.frozen_in_warmup:
                        p.grad = None  # Adam skips them: the policy stays put
                gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), a.grad_clip)
                self.opt.step()
                with torch.no_grad():
                    approx_kl = (old - logp).mean().item()
                    clipfrac = ((ratio - 1).abs() > a.clip).float().mean().item()
                for k, v in (("loss", loss.item()), ("pg", pg.item()), ("value", vloss.item()), ("entropy", ent.item()),
                             ("kl_ref", kl_ref.item()), ("belief", bel.item()), ("approx_kl", approx_kl),
                             ("clipfrac", clipfrac), ("grad_norm", float(gn))):
                    sums[k] = sums.get(k, 0.0) + v
                count += 1
                if not warm and a.target_kl and approx_kl > a.target_kl:
                    stopped = True
                    break
            if stopped:
                break
        m = {k: v / max(count, 1) for k, v in sums.items()}
        m.update(beta=beta, lr=lr, minibatches=count, early_stop=stopped, warmup=warm)
        # Explained variance of the value on this batch (before the update).
        v, r = flat["value"], flat["ret"]
        m["explained_var"] = float(1 - np.var(r - v) / max(np.var(r), 1e-8))
        return m

    # -- main loop ------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        a = self.args
        n_params = count_parameters(self.policy)
        header = {
            "type": "config",
            "algorithm": "ppo",
            "device": str(self.device),
            "params": n_params,
            "model_config": self.policy.config.to_dict(),
            "features": self.features,
            "init": str(a.init),
            "engines": parse_weighted(a.engines),
            "args": vars(a),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "env_threads": self.env.threads,
        }
        self.log(header, f"[ppo] init {a.init} | {n_params / 1e6:.2f}M params | features v{self.features['version']} "
                         f"| device {self.device} | {a.envs} envs x {a.rollout} steps | league {self.league.mix()}")
        out = self.env.reset()
        out, _ = drive_externals(self.env, out, self.policy_for, self.device, self.rng, a.snapshot_temperature)
        metrics: Dict[str, Any] = {}
        while not self.done():
            it_t0 = time.time()
            r = self.rollout(out)
            out = r["out"]
            t_up = time.time()
            m = self.update(r["buf"])
            t_end = time.time()
            self.iteration += 1
            n = a.envs * a.rollout
            self.samples += n
            eps = r["episodes"]
            by_opp: Dict[str, List[int]] = {}
            for e in eps:
                by_opp.setdefault(e["opponent"], [0, 0, 0])[1 - e["result"]] += 1
            score = {k: (v[0] + 0.5 * v[1]) / max(sum(v), 1) for k, v in by_opp.items()}
            metrics = {
                "type": "iter",
                "iteration": self.iteration,
                "samples": self.samples,
                "elapsed": time.time() - self.t0,
                "seconds": t_end - it_t0,
                "rollout_seconds": t_up - it_t0,
                "nn_seconds": r["t_nn"],
                "env_seconds": r["t_env"],
                "update_seconds": t_end - t_up,
                "samples_per_second": n / (t_end - it_t0),
                "rollout_steps_per_second": n / max(t_up - it_t0, 1e-9),
                "external_moves": r["ext_moves"],
                "episodes": len(eps),
                "mean_plies": float(np.mean([e["plies"] for e in eps])) if eps else None,
                "results": by_opp,
                "score": score,
                "return_mean": float(r["buf"]["ret"].mean()),
                **m,
                "league": self.league.table(),
            }
            self.history.append({k: v for k, v in metrics.items() if k != "league"})
            sc = " ".join(f"{k.split(':')[0] if not k.startswith('external') else k[9:]}={v:.2f}({sum(by_opp[k])})"
                          for k, v in sorted(score.items()))
            self.log(metrics, f"[it {self.iteration}] {n / (t_end - it_t0):.0f} samples/s (env {r['t_env']:.0f}s nn {r['t_nn']:.0f}s "
                              f"upd {t_end - t_up:.0f}s) | pg {m['pg']:.4f} v {m['value']:.3f} ent {m['entropy']:.3f} "
                              f"kl_ref {m['kl_ref']:.4f} akl {m['approx_kl']:.4f} ev {m['explained_var']:.2f} "
                              f"β {m['beta']:.3f} | {sc}")
            if a.snapshot_every and self.iteration % a.snapshot_every == 0:
                label = f"snap{self.iteration}"
                self.league.add_snapshot(label, self.policy.frozen_copy(), self.iteration)
                self.checkpoint(self.out / "snapshots" / f"{label}.pt", metrics)
            self.env.set_opponents(self.league.mix())
            if self.iteration % a.save_every == 0:
                self.checkpoint(self.out / "last.pt", metrics)
        self.checkpoint(self.out / "last.pt", metrics)
        self.checkpoint(self.out / "best.pt", metrics)
        summary = {
            "type": "summary",
            "iterations": self.iteration,
            "samples": self.samples,
            "seconds": time.time() - self.t0,
            "samples_per_second": self.samples / max(time.time() - self.t0, 1e-9),
            "params": n_params,
            "opponent_totals": self.opp_totals,
            "league": self.league.table(),
            "env_counters": self.env.counters(),
            "final": {k: v for k, v in metrics.items() if k != "league"},
        }
        self.log(summary, f"[ppo] done: {self.iteration} iterations, {self.samples:,} samples in "
                          f"{summary['seconds'] / 60:.1f} min -> {self.out / 'best.pt'}")
        (self.out / "summary.json").write_text(json.dumps({"header": header, "summary": summary, "history": self.history}, indent=1))
        self.log_f.close()
        return summary


def train(args: argparse.Namespace) -> Dict[str, Any]:
    if args.minutes is None and args.iterations is None:
        raise SystemExit("give --minutes and/or --iterations")
    return Trainer(args).run()


def main(argv: Optional[List[str]] = None) -> int:
    train(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
