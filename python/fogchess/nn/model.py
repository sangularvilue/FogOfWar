"""``FogNet``: a ResNet over the 8×8 feature planes with three heads.

Input: ``(B, C, 8, 8)`` feature planes from :class:`fogchess.FeatureEncoder`
(``C = fogchess.num_feature_planes(version)``: 32 for v1, 41 for v2), either uint8 as stored by
``generate_games`` (divided by 255 inside :meth:`FogNet.forward`, so training
and play use exactly the same conversion) or float in ``[0, 1]``.

Outputs (a dict):

* ``"policy"`` — ``(B, 4672)`` logits over the AlphaZero action encoding.
  The policy head produces a ``(B, 73, 8, 8)`` map ``[plane, rank, file]``
  in the observer's orientation and :func:`policy_logits_from_map` flattens it
  so that ``logits[b, (rank*8 + file) * 73 + plane] = map[b, plane, rank,
  file]`` — i.e. ``action = from_sq' * 73 + plane`` with ``from_sq' = rank*8 +
  file`` (DESIGN.md §4). Mask illegal actions before any softmax.
* ``"value"`` — ``(B, 3)`` logits over (win, draw, loss) from the mover's
  point of view (:data:`VALUE_CLASSES`).
* ``"belief"`` — ``(B, 7, 8, 8)`` logits per square over (empty-or-own,
  enemy P, N, B, R, Q, K), observer orientation. Trained only on squares the
  player cannot see.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import FEATURES_VERSION, NUM_ACTIONS, NUM_FEATURE_PLANES

#: Action planes per origin square of the AlphaZero encoding.
PLANES_PER_SQUARE = 73
#: Value-head classes, mover's point of view.
VALUE_CLASSES = ("win", "draw", "loss")
#: Belief-head classes per square.
BELIEF_CLASSES = ("empty", "pawn", "knight", "bishop", "rook", "queen", "king")

assert NUM_ACTIONS == 64 * PLANES_PER_SQUARE


@dataclass
class ModelConfig:
    """Architecture of :class:`FogNet` (stored in every checkpoint)."""

    in_planes: int = NUM_FEATURE_PLANES
    channels: int = 96
    blocks: int = 8
    #: Squeeze-and-excitation reduction ratio inside each block (0 = off).
    se_ratio: int = 4
    value_channels: int = 32
    value_hidden: int = 256
    belief_channels: int = 32
    #: Feature-set version of the input planes (1: 32 planes, 2: 41).
    features_version: int = FEATURES_VERSION
    #: v2: cap of the feature belief the network was trained with (None: v1
    #: or unknown -> ``fogchess.DEFAULT_BELIEF_STATES``).
    belief_states: Optional[int] = None
    extra: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def policy_logits_from_map(m: torch.Tensor) -> torch.Tensor:
    """``(B, 73, 8, 8)`` ``[plane, rank, file]`` → ``(B, 4672)`` with index
    ``(rank * 8 + file) * 73 + plane`` (the AlphaZero action layout)."""
    b = m.shape[0]
    return m.permute(0, 2, 3, 1).reshape(b, 64 * PLANES_PER_SQUARE)


def action_index(from_sq: int, plane: int) -> int:
    """Action id of (oriented origin square ``rank*8+file``, move plane)."""
    return from_sq * PLANES_PER_SQUARE + plane


class ResBlock(nn.Module):
    def __init__(self, ch: int, se_ratio: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = None
        if se_ratio > 0:
            hidden = max(ch // se_ratio, 8)
            # Squeeze-excitation with scale and bias (as in Lc0): global
            # context for every square (material counts, ply, ...).
            self.se = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2 * ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        if self.se is not None:
            s = self.se(y.mean(dim=(2, 3)))
            w, b = s.chunk(2, dim=1)
            y = y * torch.sigmoid(w)[:, :, None, None] + b[:, :, None, None]
        return F.relu(x + y, inplace=True)


def _conv_bn(cin: int, cout: int, k: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FogNet(nn.Module):
    """ResNet trunk + policy / value / belief heads (see the module docs)."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        cfg = config or ModelConfig()
        self.config = cfg
        ch = cfg.channels
        self.stem = _conv_bn(cfg.in_planes, ch, 3)
        self.trunk = nn.Sequential(*[ResBlock(ch, cfg.se_ratio) for _ in range(cfg.blocks)])
        self.policy_head = nn.Sequential(_conv_bn(ch, ch, 1), nn.Conv2d(ch, PLANES_PER_SQUARE, 1))
        self.value_conv = _conv_bn(ch, cfg.value_channels, 1)
        self.value_fc = nn.Sequential(
            nn.Linear(cfg.value_channels * 64, cfg.value_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.value_hidden, len(VALUE_CLASSES)),
        )
        self.belief_head = nn.Sequential(
            _conv_bn(ch, cfg.belief_channels, 1), nn.Conv2d(cfg.belief_channels, len(BELIEF_CLASSES), 1)
        )

    @staticmethod
    def prepare(x: torch.Tensor) -> torch.Tensor:
        """uint8 planes (as stored) → float ``x / 255``; float input unchanged."""
        if x.dtype == torch.uint8:
            return x.float().div_(255.0)
        return x if torch.is_floating_point(x) else x.float()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.prepare(x)
        if x.shape[1:] != (self.config.in_planes, 8, 8):
            raise ValueError(f"expected input (B, {self.config.in_planes}, 8, 8), got {tuple(x.shape)}")
        h = self.trunk(self.stem(x))
        policy = policy_logits_from_map(self.policy_head(h))
        v = self.value_conv(h).flatten(1)
        value = self.value_fc(v)
        belief = self.belief_head(h)
        return {"policy": policy, "value": value, "belief": belief}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
