"""fogchess.rl — reinforcement learning on the batched Rust env (DESIGN.md §6 Phase IV).

* :class:`fogchess.VecEnv` (Rust, ``fow-rl``) — N learner games vs engine or
  external opponents; per-seat inputs from encoders fed only that seat's
  observations (feature planes or raw observation streams); belief labels
  only through ``belief_targets()``.
* :mod:`~fogchess.rl.policy` — the trainer's model interface
  (``batch_from`` / ``policy_value``) and ``FogNetPolicy`` (the ResNet).
* :mod:`~fogchess.rl.league` — registry engines + frozen snapshots, PFSP.
* :mod:`~fogchess.rl.ppo` — CLI / trainer: PPO with a KL penalty towards
  the imitation policy; checkpoints in the supervised format.

Needs torch (import explicitly).
"""

from __future__ import annotations

import importlib

_LAZY = {
    "FogNetPolicy": "policy",
    "load_policy": "policy",
    "masked_log_softmax": "policy",
    "League": "league",
    "parse_weighted": "league",
    "Trainer": "ppo",
    "build_parser": "ppo",
    "train": "ppo",
    "drive_externals": "ppo",
    "sample_actions": "ppo",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'fogchess.rl' has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
