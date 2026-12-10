"""``NNAgent``: a trained :class:`~fogchess.nn.model.FogNet` behind the
``Opponent`` protocol (``reset(color, seed)``, ``observe(obs)``,
``act(obs) -> action``).

The agent's only inputs are its own :class:`fogchess.Observation` objects:
they go through a :class:`fogchess.FeatureEncoder` (the Rust code that wrote
the training data) and the network sees ``planes_u8()`` — exactly the
quantised planes it was trained on, converted by the same ``x / 255`` in
:meth:`FogNet.forward`. Passing anything but an ``Observation`` raises
``TypeError``.

The encoder is built from the checkpoint's metadata
(:func:`checkpoint_features`): feature version 1 (32 planes) or 2 (41
planes; with the belief cap used for the training data), so networks of
either version keep working.

:func:`load_checkpoint` and :func:`load_agent` also accept sequence-model
checkpoints (``fogchess.seq``, format ``fogchess-seq``): ``load_agent``
returns an :class:`NNAgent` for ResNet checkpoints and a
:class:`fogchess.seq.SeqAgent` for sequence models, with the same
``Opponent`` protocol, so the evaluation scripts and the GUI play both.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

import fogchess as fc

from .model import FogNet, ModelConfig, VALUE_CLASSES


def checkpoint_features(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """``{"version", "num_planes", "belief_states"}`` of the features a
    checkpoint was trained on (older checkpoints: from ``model_config``;
    v2 without a recorded cap: ``fogchess.DEFAULT_BELIEF_STATES``).

    Raises ``ValueError`` if this build cannot compute them."""
    mc = ckpt.get("model_config", {}) or {}
    feats = dict(ckpt.get("features") or {})
    version = int(feats.get("version", mc.get("features_version", 1)))
    num_planes = int(feats.get("num_planes", mc.get("in_planes", 0)))
    belief_states = feats.get("belief_states", mc.get("belief_states"))
    if version not in fc.FEATURE_VERSIONS:
        raise ValueError(
            f"trained on feature set v{version}; this build computes {', '.join(f'v{v}' for v in fc.FEATURE_VERSIONS)}"
        )
    if num_planes != fc.num_feature_planes(version):
        raise ValueError(
            f"trained on {num_planes} planes but feature set v{version} has {fc.num_feature_planes(version)}"
        )
    if version >= 2:
        belief_states = int(belief_states) if belief_states else int(fc.DEFAULT_BELIEF_STATES)
    else:
        belief_states = None
    return {"version": version, "num_planes": num_planes, "belief_states": belief_states}


def make_encoder(ckpt: Dict[str, Any], belief_states: Optional[int] = None) -> fc.FeatureEncoder:
    """A fresh :class:`fogchess.FeatureEncoder` matching ``ckpt``
    (``belief_states`` overrides the recorded v2 belief cap)."""
    f = checkpoint_features(ckpt)
    if f["version"] >= 2:
        return fc.FeatureEncoder(version=f["version"], belief_states=belief_states or f["belief_states"])
    return fc.FeatureEncoder(version=f["version"])


def is_seq_checkpoint(ckpt: Any) -> bool:
    """Whether a loaded checkpoint dict is a ``fogchess.seq`` sequence model."""
    return isinstance(ckpt, dict) and ckpt.get("format") == "fogchess-seq"


def checkpoint_info(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """What a checkpoint's network reads: the feature set (ResNet,
    :func:`checkpoint_features`) or the model type and token format
    (sequence model)."""
    if is_seq_checkpoint(ckpt):
        return {"model_type": ckpt.get("model_type"), "token_format_version": ckpt.get("token_format_version")}
    return checkpoint_features(ckpt)


def load_checkpoint(path: Union[str, os.PathLike], device: Any = "cpu") -> Tuple[Any, Dict[str, Any]]:
    """Loads a ``train.py`` checkpoint; returns ``(model in eval mode, checkpoint dict)``.

    Refuses checkpoints whose feature set this build cannot compute
    (:func:`checkpoint_features`). Sequence-model checkpoints
    (``fogchess.seq.train``) load as their :class:`fogchess.seq.SeqNet`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if is_seq_checkpoint(ckpt):
        from ..seq.agent import model_from_checkpoint

        try:
            return model_from_checkpoint(ckpt, device), ckpt
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    if ckpt.get("format") != "fogchess-nn":
        raise ValueError(f"{path}: not a fogchess-nn checkpoint")
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    try:
        checkpoint_features(ckpt)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    model = FogNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def load_agent(
    checkpoint: Union[str, os.PathLike, Tuple[Any, Dict[str, Any]]],
    device: Any = "cpu",
    temperature: float = 0.0,
    seed: Optional[int] = None,
    name: Optional[str] = None,
) -> Any:
    """An ``Opponent`` for any network checkpoint (path or the pair from
    :func:`load_checkpoint`): :class:`NNAgent` (ResNet) or
    :class:`fogchess.seq.SeqAgent` (sequence model)."""
    if not isinstance(checkpoint, tuple):
        checkpoint = load_checkpoint(checkpoint, device)
    if is_seq_checkpoint(checkpoint[1]):
        from ..seq.agent import SeqAgent

        return SeqAgent(checkpoint, device, temperature, seed=seed, name=name)
    return NNAgent(checkpoint, device, temperature, seed=seed, name=name)


def _check_obs(obs: Any, who: str) -> fc.Observation:
    if not isinstance(obs, fc.Observation):
        raise TypeError(
            f"{who} accepts only fogchess.Observation objects, got {type(obs).__name__} "
            "(agents must never receive the referee Game)"
        )
    return obs


class NNAgent:
    """Plays with a trained network.

    * ``checkpoint``: path of a ``train.py`` checkpoint, or ``(model, ckpt)``
      from :func:`load_checkpoint` (to share one model between agents).
    * ``temperature``: 0 plays the arg-max legal action; ``T > 0`` samples
      ``softmax(logits / T)`` over the legal actions with the agent's seeded RNG.
    * ``belief_states``: v2 networks only — override the feature-belief cap
      recorded in the checkpoint (default: the training-time cap).
    """

    def __init__(
        self,
        checkpoint: Union[str, os.PathLike, Tuple[FogNet, Dict[str, Any]]],
        device: Any = "cpu",
        temperature: float = 0.0,
        seed: Optional[int] = None,
        name: Optional[str] = None,
        belief_states: Optional[int] = None,
    ):
        if isinstance(checkpoint, tuple):
            self.model, self.ckpt = checkpoint
            self.model.to(device).eval()
        else:
            self.model, self.ckpt = load_checkpoint(checkpoint, device)
        if is_seq_checkpoint(self.ckpt):
            raise ValueError("a sequence-model checkpoint: use load_agent() or fogchess.seq.SeqAgent")
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.seed = seed
        self.features = checkpoint_features(self.ckpt)
        self._belief_states = belief_states
        self.encoder = make_encoder(self.ckpt, belief_states)
        self.color: Optional[int] = None
        self._rng = np.random.default_rng(seed)
        self._last: Optional[fc.Observation] = None
        self._last_out: Optional[Dict[str, np.ndarray]] = None
        self.name = name or f"nn({os.path.basename(str(checkpoint)) if not isinstance(checkpoint, tuple) else 'model'},T={self.temperature:g})"

    # -- Opponent protocol --------------------------------------------------

    def reset(self, color: int, seed: Optional[int] = None) -> None:
        self.color = int(color)
        self.encoder.reset(self.color)
        self._rng = np.random.default_rng(seed if seed is not None else self.seed)
        self._last = None
        self._last_out = None

    def observe(self, obs: fc.Observation) -> None:
        _check_obs(obs, "NNAgent.observe")
        if self.color is None:
            self.reset(obs.observer)
        if obs == self._last:
            return
        self.encoder.observe(obs)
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
        """Raw network outputs for ``obs`` (fed first if it is new):
        ``policy`` logits (4672,), ``value`` probabilities (win, draw, loss),
        ``belief`` probabilities (7, 8, 8)."""
        _check_obs(obs, "NNAgent.evaluate")
        self.observe(obs)
        x = torch.from_numpy(self.encoder.planes_u8()[None]).to(self.device)
        out = self.model(x)
        res = {
            "policy": out["policy"][0].float().cpu().numpy(),
            "value": torch.softmax(out["value"][0].float(), 0).cpu().numpy(),
            "belief": torch.softmax(out["belief"][0].float(), 0).cpu().numpy(),
        }
        self._last_out = res
        return res

    def policy(self, obs: fc.Observation) -> np.ndarray:
        """Dense float32 ``(4672,)`` move distribution over the legal actions
        (one-hot on the arg-max for ``temperature == 0``)."""
        _check_obs(obs, "NNAgent.policy")
        if obs.is_terminal or not obs.is_my_turn:
            raise ValueError("NNAgent: no decision to make for this observation")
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
        b = self.encoder.belief_info()
        return {"value": float(v[0] + 0.5 * v[1]), "belief_size": b["len"] if b else None, "notes": ""}

    def __repr__(self) -> str:
        return f"NNAgent({self.name})"
