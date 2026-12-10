"""fogchess.seq — a sequence (transformer) network over the raw observation
stream (``python/fogchess/seq/README.md``).

The network's only input is the player's own observation stream as tokens
(:class:`fogchess.Tokenizer`: square-change tokens plus one step token per
ply; no belief, no remembered pieces, no material counts, no staleness).
Attention does the inference; the true board is only a training target of
the optional belief head.

Modules (PyTorch is needed for ``model`` / ``train`` / ``agent``;
``data`` works with numpy alone):

* :mod:`~fogchess.seq.data` — compact game storage (move lists + sparse
  teacher policy + teacher value; everything else replayed in Rust),
  converters, :class:`SeqData`, batch collation, token statistics.
* :mod:`~fogchess.seq.model` — :class:`SeqNet`: causal transformer over one
  player's tokens, square-slot decoder (policy over 4672 actions, belief),
  WDL value; full-sequence and incremental (KV-cache) paths.
* :mod:`~fogchess.seq.train` — CLI: training loop and checkpoints.
* :mod:`~fogchess.seq.agent` — :class:`SeqAgent` (``Opponent`` protocol).
"""

from __future__ import annotations

import importlib

_LAZY = {
    "SeqData": "data",
    "load_seq_data": "data",
    "convert_imitation": "data",
    "convert_human": "data",
    "token_statistics": "data",
    "SeqNet": "model",
    "SeqConfig": "model",
    "SeqAgent": "agent",
    "load_seq_checkpoint": "agent",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'fogchess.seq' has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
