"""``SeqAgent``: a trained :class:`~fogchess.seq.model.SeqNet` behind the
``Opponent`` protocol (``reset(color, seed)``, ``observe(obs)``,
``act(obs) -> action``; ``policy`` / ``evaluate`` / ``value`` /
``last_info`` as :class:`fogchess.nn.NNAgent`).

The only input is the agent's own :class:`fogchess.Observation` stream: each
new observation goes through a :class:`fogchess.Tokenizer` (the Rust code
that also tokenizes the training games) and only its new tokens go through
the network, which keeps a KV cache (:meth:`SeqNet.extend`), so a move costs
one small incremental step plus the decision read-out. Passing anything
but an ``Observation`` raises ``TypeError``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

import fogchess as fc

from .model import MODEL_TYPE, VALUE_CLASSES, SeqConfig, SeqNet

CHECKPOINT_FORMAT = "fogchess-seq"


def is_seq_checkpoint(ckpt: Dict[str, Any]) -> bool:
    return isinstance(ckpt, dict) and ckpt.get("format") == CHECKPOINT_FORMAT


def check_seq_checkpoint(ckpt: Dict[str, Any]) -> None:
    """Raises ``ValueError`` unless this build can run the checkpoint."""
    if not is_seq_checkpoint(ckpt):
        raise ValueError("not a fogchess-seq checkpoint")
    mt = ckpt.get("model_type", ckpt.get("model_config", {}).get("model_type"))
    if mt != MODEL_TYPE:
        raise ValueError(f"unknown sequence model type {mt!r} (this build: {MODEL_TYPE!r})")
    tv = int(ckpt.get("token_format_version", -1))
    if tv != fc.TOKEN_FORMAT_VERSION:
        raise ValueError(f"trained on token format v{tv}; this build tokenizes v{fc.TOKEN_FORMAT_VERSION}")


def model_from_checkpoint(ckpt: Dict[str, Any], device: Any = "cpu") -> SeqNet:
    """The network of a loaded checkpoint dict, in eval mode on ``device``."""
    check_seq_checkpoint(ckpt)
    model = SeqNet(SeqConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def load_seq_checkpoint(path: Union[str, os.PathLike], device: Any = "cpu") -> Tuple[SeqNet, Dict[str, Any]]:
    """``(model in eval mode, checkpoint dict)`` of a ``fogchess.seq.train`` checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    try:
        return model_from_checkpoint(ckpt, device), ckpt
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def _check_obs(obs: Any, who: str) -> fc.Observation:
    if not isinstance(obs, fc.Observation):
        raise TypeError(
            f"{who} accepts only fogchess.Observation objects, got {type(obs).__name__} "
            "(agents must never receive the referee Game)"
        )
    return obs


class SeqAgent:
    """Plays with a trained sequence network.

    * ``checkpoint``: path of a ``fogchess.seq.train`` checkpoint, or
      ``(model, ckpt)`` from :func:`load_seq_checkpoint` (shared model).
    * ``temperature``: 0 plays the arg-max legal action; ``T > 0`` samples
      ``softmax(logits / T)`` over the legal actions with the seeded RNG.
    """

    def __init__(
        self,
        checkpoint: Union[str, os.PathLike, Tuple[SeqNet, Dict[str, Any]]],
        device: Any = "cpu",
        temperature: float = 0.0,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ):
        if isinstance(checkpoint, tuple):
            self.model, self.ckpt = checkpoint
            check_seq_checkpoint(self.ckpt)
            self.model.to(device).eval()
        else:
            self.model, self.ckpt = load_seq_checkpoint(checkpoint, device)
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.seed = seed
        self.tokenizer = fc.Tokenizer()
        self.state = self.model.init_state()
        self.color: Optional[int] = None
        self._rng = np.random.default_rng(seed)
        self._last: Optional[fc.Observation] = None
        self._last_out: Optional[Dict[str, np.ndarray]] = None
        self._out_for: Optional[fc.Observation] = None
        label = "model" if isinstance(checkpoint, tuple) else os.path.basename(str(checkpoint))
        self.name = name or f"seq({label},T={self.temperature:g})"

    # -- Opponent protocol --------------------------------------------------

    def reset(self, color: int, seed: Optional[int] = None) -> None:
        self.color = int(color)
        self.tokenizer.reset(self.color)
        self.state = self.model.init_state()
        self._rng = np.random.default_rng(seed if seed is not None else self.seed)
        self._last = None
        self._last_out = None
        self._out_for = None

    def observe(self, obs: fc.Observation) -> None:
        _check_obs(obs, "SeqAgent.observe")
        if self.color is None:
            self.reset(obs.observer)
        if obs == self._last:
            return
        rows = self.tokenizer.observe(obs)
        self.model.extend(self.state, rows)
        self._last = obs

    def act(self, obs: fc.Observation) -> int:
        probs = self.policy(obs)
        if self.temperature <= 0:
            return int(np.argmax(probs))
        legal = np.flatnonzero(probs > 0)
        p = probs[legal].astype(np.float64)
        return int(self._rng.choice(legal, p=p / p.sum()))

    # -- inspection ---------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, obs: fc.Observation) -> Dict[str, np.ndarray]:
        """Raw outputs at ``obs`` (fed first if new): ``policy`` logits
        (4672,), ``value`` probabilities (win, draw, loss), ``belief``
        probabilities (7, 8, 8) if the network has a belief head."""
        _check_obs(obs, "SeqAgent.evaluate")
        self.observe(obs)
        if self._out_for is obs and self._last_out is not None:
            return self._last_out
        out = self.model.decide(self.state)
        res = {
            "policy": out["policy"].float().cpu().numpy(),
            "value": torch.softmax(out["value"].float(), 0).cpu().numpy(),
        }
        if "belief" in out:
            res["belief"] = torch.softmax(out["belief"].float(), 0).cpu().numpy()
        self._last_out, self._out_for = res, obs
        return res

    def policy(self, obs: fc.Observation) -> np.ndarray:
        """Dense float32 ``(4672,)`` distribution over the legal actions
        (one-hot on the arg-max for ``temperature == 0``)."""
        _check_obs(obs, "SeqAgent.policy")
        if obs.is_terminal or not obs.is_my_turn:
            raise ValueError("SeqAgent: no decision to make for this observation")
        logits = self.evaluate(obs)["policy"]
        legal = np.asarray(obs.legal_actions(), dtype=np.int64)
        z = logits[legal].astype(np.float64)
        probs = np.zeros(fc.NUM_ACTIONS, np.float32)
        if self.temperature <= 0:
            probs[legal[int(np.argmax(z))]] = 1.0
        else:
            z = (z - z.max()) / self.temperature
            e = np.exp(z)
            probs[legal] = e / e.sum()
        return probs

    def value(self, obs: fc.Observation) -> Dict[str, float]:
        v = self.evaluate(obs)["value"]
        return dict(zip(VALUE_CLASSES, map(float, v)), score=float(v[0] + 0.5 * v[1]))

    def last_info(self) -> Optional[Dict[str, Any]]:
        if self._last_out is None:
            return None
        v = self._last_out["value"]
        return {"value": float(v[0] + 0.5 * v[1]), "belief_size": None, "notes": f"tokens={self.state.length}"}

    def __repr__(self) -> str:
        return f"SeqAgent({self.name})"
