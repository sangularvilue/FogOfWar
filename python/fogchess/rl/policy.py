"""The model interface of the PPO trainer and its FogNet implementation.

A policy model consumes one kind of :class:`fogchess.VecEnv` input
(``encoding``: ``"planes"`` today; ``"raw"`` observation streams for a
future sequence model) and implements

* ``batch_from(obs, device) -> dict`` — the network batch from an env
  results dict / external request (only the seat's own inputs; never the
  belief targets);
* ``policy_value(batch) -> dict`` with ``"logits"`` ``(B, 4672)`` (masked by
  the trainer), ``"value"`` ``(B,)`` in ``[-1, 1]`` (expected reward for the
  mover) and optionally ``"value_logits"`` ``(B, 3)`` (win/draw/loss; the
  value loss then is a soft-target cross-entropy) and ``"belief"``
  ``(B, 7, 8, 8)`` (auxiliary belief head);
* ``rows(batch, idx)`` — a sub-batch (minibatches of the stored rollout);
* optionally ``warmup_parameters()`` — what the value warm-up trains
  (default: everything).

The trainer stores ``batch_from`` outputs per step as numpy arrays and
re-batches them for the update. Stateless models (all memory lives in the
Rust feature encoder, as for :class:`FogNetPolicy`) need nothing else. A
recurrent / KV-cache sequence model would additionally keep a per-env state
during the rollout (``initial_state(n)``, ``reset_state(state, done)``,
passed to ``policy_value``) and store what it needs to recompute the
rollout's outputs in the update; the trainer's hooks for that are
``FogNetPolicy.stateful = False`` and the ``state`` argument (unused here).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from ..nn.model import FogNet, ModelConfig

#: Large negative logit for illegal actions (finite: keeps 0 * logp = 0).
NEG = -1e9


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """float32 log-softmax over the legal actions (MPS-safe: no float64)."""
    return torch.log_softmax(logits.float().masked_fill(~mask, NEG), dim=1)


def value_from_wdl(value_logits: torch.Tensor) -> torch.Tensor:
    """Scalar value P(win) − P(loss) in [-1, 1] from W/D/L logits."""
    p = torch.softmax(value_logits.float(), dim=1)
    return p[:, 0] - p[:, 2]


def wdl_target(ret: torch.Tensor) -> torch.Tensor:
    """Soft (win, draw, loss) target with expectation ``ret`` in [-1, 1]:
    ``(max(r, 0), 1 − |r|, max(−r, 0))``."""
    r = ret.float().clamp(-1.0, 1.0)
    return torch.stack([r.clamp_min(0.0), 1.0 - r.abs(), (-r).clamp_min(0.0)], dim=1)


class FogNetPolicy(nn.Module):
    """:class:`~fogchess.nn.model.FogNet` behind the trainer's interface:
    feature planes in, masked policy logits, scalar value ``P(win) −
    P(loss)`` from the W/D/L head, belief head as an auxiliary output.

    BatchNorm layers stay in eval mode (running statistics of the imitation
    network) during PPO, so the rollout policy and the optimised policy are
    the same function (ratio exactly 1 before the first update)."""

    encoding = "planes"
    stateful = False

    def __init__(self, net: FogNet, ckpt: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.net = net
        self.ckpt_meta = {k: v for k, v in (ckpt or {}).items() if k != "state_dict"}

    @property
    def config(self) -> ModelConfig:
        return self.net.config

    @property
    def features(self) -> Dict[str, Any]:
        c = self.net.config
        return {"version": c.features_version, "num_planes": c.in_planes, "belief_states": c.belief_states}

    def train(self, mode: bool = True) -> "FogNetPolicy":
        # Gradients flow in train(); BatchNorm keeps its running statistics.
        super().train(mode)
        self.net.eval()
        return self

    def batch_from(self, obs: Dict[str, Any], device: Any) -> Dict[str, torch.Tensor]:
        planes = obs["planes"]
        if planes.shape[1] != self.net.config.in_planes:
            if planes.shape[1] > self.net.config.in_planes:
                planes = planes[:, : self.net.config.in_planes]  # v1 network on v2 planes
            else:
                raise ValueError(f"env gives {planes.shape[1]} planes, network wants {self.net.config.in_planes}")
        return {"planes": torch.from_numpy(np.ascontiguousarray(planes)).to(device)}

    def warmup_parameters(self):
        """Parameters trained during the value warm-up: the value and belief
        heads (the shared trunk, hence the policy, stays fixed)."""
        return [p for n, p in self.net.named_parameters() if n.startswith(("value_", "belief_head"))]

    @staticmethod
    def rows(batch: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in batch.items()}

    def policy_value(self, batch: Dict[str, torch.Tensor], state: Any = None) -> Dict[str, torch.Tensor]:
        out = self.net(batch["planes"])
        return {
            "logits": out["policy"],
            "value_logits": out["value"],
            "value": value_from_wdl(out["value"]),
            "belief": out["belief"],
        }

    def frozen_copy(self) -> "FogNetPolicy":
        """A detached copy (league snapshot / KL reference): eval mode, no grads."""
        c = copy.deepcopy(self)
        c.eval()
        for p in c.parameters():
            p.requires_grad_(False)
        return c


def load_policy(path: str, device: Any = "cpu") -> FogNetPolicy:
    """A :class:`FogNetPolicy` from a supervised or PPO checkpoint."""
    from ..nn.agent import load_checkpoint

    net, ckpt = load_checkpoint(path, "cpu")
    pol = FogNetPolicy(net, ckpt)
    return pol.to(device)
