"""fogchess.nn — supervised imitation learning (DESIGN.md §6 Phase III).

Modules (PyTorch is an optional dependency; ``import fogchess`` never needs
it, and :mod:`fogchess.nn.data` / :mod:`fogchess.nn.gen_data` work with numpy
alone):

* :mod:`~fogchess.nn.model` — ``FogNet`` ResNet with policy (4672 AlphaZero
  actions), value (W/D/L) and belief (7 classes per square) heads.
* :mod:`~fogchess.nn.data` — shard I/O (``np.savez_compressed`` + ``meta.json``),
  ``FogData`` / ``FogDataset`` and the batch collation (dense masked policy
  targets from CSR).
* :mod:`~fogchess.nn.gen_data` — CLI: ``generate_games`` → shards.
* :mod:`~fogchess.nn.train` — CLI: training loop, losses, metrics, checkpoints.
* :mod:`~fogchess.nn.agent` — ``NNAgent`` (``Opponent`` protocol).
* :mod:`~fogchess.nn.evaluate` — CLI: NNAgent vs ``fogchess.Engine`` opponents.

Information isolation: the network's inputs are ``fogchess.FeatureEncoder``
planes of the player's own observation stream (the same Rust code wrote the
training data); the true board is only ever a belief-head *label*.
"""

from __future__ import annotations

import importlib

_LAZY = {
    "FogNet": "model",
    "ModelConfig": "model",
    "policy_logits_from_map": "model",
    "count_parameters": "model",
    "NNAgent": "agent",
    "load_checkpoint": "agent",
    "load_agent": "agent",
    "checkpoint_info": "agent",
    "checkpoint_features": "agent",
    "make_encoder": "agent",
    "FogData": "data",
    "FogDataset": "data",
    "load_data": "data",
    "collate": "data",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'fogchess.nn' has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
