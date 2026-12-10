"""``SeqNet``: a causal transformer over one player's raw observation tokens.

Input: token rows of :class:`fogchess.Tokenizer` (int ``(B, T, 8)``; columns
``fogchess.TOKEN_FIELD_NAMES``), nothing else. Architecture:

* **Embedding**: square tokens ``square + content``; step tokens ``kind +
  move from + move to + promotion + flags + e.p. + outcome``; every token
  ``+ type + f(ply)`` (sinusoidal ply features through a linear layer).
* **Trunk**: ``layers`` pre-LN transformer blocks, causal self-attention
  with rotary position embeddings whose position is the **ply** (tokens of
  one observation share it, so attention sees time in plies). Optional
  ``square_link``: each block first adds a projection of its input at the
  *previous token about the same square* — a pure index over the stream
  (like the slot pointers below), so a square's history is one hop per
  layer away instead of having to be found by content-based attention.
* **Decision read-out** at the step token of every observation where the
  player is to move. A *square-slot decoder* builds 64 square vectors: slot
  ``s`` starts from the trunk state of the latest token about square ``s``
  (a learned "never seen" vector before any), plus a square embedding and a
  projection of the decision token; then ``decoder_layers`` blocks of
  cross-attention to the causal prefix (keys up to the decision token),
  self-attention among the 64 slots and the decision token, and an MLP.
* **Heads**: policy — each slot gives the 73 move-type logits of moves
  *from* its square, so ``logits[(sq' * 73) + plane]`` is the AlphaZero
  action layout (mask illegal actions before any softmax); optional
  ``pair_policy`` adds a from-slot × to-slot attention score to every
  action (``q(slot_from) · k(slot_to)``: the move's target square enters
  the logit directly, e.g. a visible enemy king there); value — W/D/L
  logits from the decision token after the decoder; belief (optional,
  ``belief_head``) — 7 classes per square (empty-or-own, enemy P..K), a
  training-only auxiliary target, never an input.

Two equivalent paths: :meth:`SeqNet.forward` runs whole streams (one pass
gives every decision of a game: training), :meth:`SeqNet.init_state` /
:meth:`SeqNet.extend` / :meth:`SeqNet.decide` run incrementally with a KV
cache (play). Only float32 and ops available on CPU, CUDA and Apple MPS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import fogchess as fc

MODEL_TYPE = "seq-transformer"
PLANES_PER_SQUARE = 73
VALUE_CLASSES = ("win", "draw", "loss")
BELIEF_CLASSES = ("empty", "pawn", "knight", "bishop", "rook", "queen", "king")
NUM_TOKEN_TYPES = 5  # square, start, own move, opponent move, pad
PLY_FEATURES = 16


@dataclass
class SeqConfig:
    """Architecture of :class:`SeqNet` (stored in every checkpoint).

    The defaults are the second architecture of the README ("arch2"); the
    first one is :data:`FIRST_ARCHITECTURE` (one decoder layer with
    cross-attention, no square links, no pair policy)."""

    d_model: int = 128
    layers: int = 6
    heads: int = 4
    mlp_ratio: int = 4
    decoder_layers: int = 2
    #: Decoder slots cross-attend to the token prefix (else: slot
    #: initialisation + slot self-attention only).
    decoder_cross: bool = False
    belief_head: bool = True
    value_hidden: int = 128
    rope_base: float = 1000.0
    dropout: float = 0.0
    #: Trunk blocks read the block input at the previous token about the
    #: same square.
    square_link: bool = True
    #: Policy logits add a from-slot · to-slot attention score.
    pair_policy: bool = True
    model_type: str = MODEL_TYPE
    token_format_version: int = fc.TOKEN_FORMAT_VERSION
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SeqConfig":
        """Options missing from a stored config take the value they had
        before they existed (:data:`LEGACY_DEFAULTS`), never the current
        default."""
        return cls(**{**LEGACY_DEFAULTS, **{k: v for k, v in d.items() if k in cls.__dataclass_fields__}})


#: Values of options added after the first checkpoints were written.
LEGACY_DEFAULTS: Dict[str, Any] = {"decoder_layers": 1, "decoder_cross": True, "square_link": False, "pair_policy": False}
#: The first architecture of the README (``SeqConfig(**FIRST_ARCHITECTURE)``).
FIRST_ARCHITECTURE: Dict[str, Any] = dict(LEGACY_DEFAULTS)


_ACTION_TO: Optional[torch.Tensor] = None


def action_to_squares() -> torch.Tensor:
    """int64 ``(4672,)``: the (oriented) target square of every action, -1
    for actions that leave the board. Read once from fogchess's own action
    encoding (White's view, where oriented squares are absolute)."""
    global _ACTION_TO
    if _ACTION_TO is None:
        obs = fc.Game().observation(fc.WHITE)
        to = []
        for a in range(fc.NUM_ACTIONS):
            m = obs.action_to_move(a)
            to.append(-1 if m is None else (ord(m[2]) - ord("a")) + 8 * (int(m[3]) - 1))
        _ACTION_TO = torch.tensor(to, dtype=torch.long)
    return _ACTION_TO


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


class Rope(nn.Module):
    """Rotary embedding with real-valued (ply) positions (half-split form)."""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def cos_sin(self, pos: torch.Tensor):
        """``pos`` (..., T) → cos, sin (..., 1, T, head_dim/2) for (B, H, T, dh)."""
        ang = pos.float()[..., None] * self.inv_freq
        return ang.cos().unsqueeze(-3), ang.sin().unsqueeze(-3)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MLP(nn.Module):
    def __init__(self, d: int, ratio: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d, d * ratio)
        self.fc2 = nn.Linear(d * ratio, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    """Pre-LN causal self-attention block with rotary (ply) positions."""

    def __init__(self, cfg: SeqConfig):
        super().__init__()
        d, self.h = cfg.d_model, cfg.heads
        self.dh = d // cfg.heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, cfg.mlp_ratio, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        if cfg.square_link:
            self.ln_link = nn.LayerNorm(d)
            self.link = nn.Linear(d, d)
        else:
            self.link = None

    def add_link(self, x, src, prev):
        """``x + link(src[prev])`` where ``prev >= 0`` (B, n): ``src``
        (B, T, d) holds this block's inputs of the stream so far."""
        if self.link is None:
            return x
        g = torch.gather(src, 1, prev.clamp_min(0)[..., None].expand(-1, -1, src.shape[-1]))
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        return x + torch.where((prev >= 0)[..., None], self.link(self.ln_link(g)), zero)

    def qkv_heads(self, x, cos, sin):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def finish(self, x, y):
        b, _, t, _ = y.shape
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, -1)))
        return x + self.mlp(self.ln2(x))

    def forward(self, x, cos, sin, prev=None):
        if self.link is not None:
            x = self.add_link(x, x, prev)
        q, k, v = self.qkv_heads(x, cos, sin)
        return self.finish(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))

    def extend(self, x, cos, sin, cache: Optional[List[torch.Tensor]], prev=None):
        """New tokens ``x`` (1, n, d) after the cached keys/values (and,
        with ``square_link``, the cached block inputs)."""
        xin = None
        if self.link is not None:
            xin = x if not cache else torch.cat([cache[2], x], dim=1)
            x = self.add_link(x, xin, prev)
        q, k, v = self.qkv_heads(x, cos, sin)
        if cache:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        n, total = q.shape[2], k.shape[2]
        mask = None
        if n > 1:
            qi = torch.arange(total - n, total, device=x.device)[:, None]
            mask = torch.arange(total, device=x.device)[None, :] <= qi
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.finish(x, y), ([k, v] if xin is None else [k, v, xin])


class SlotLayer(nn.Module):
    """Decoder block over (decision token + 64 square slots): optional
    cross-attention to the token prefix, self-attention, MLP."""

    def __init__(self, cfg: SeqConfig):
        super().__init__()
        d, self.h = cfg.d_model, cfg.heads
        self.dh = d // cfg.heads
        self.cross = cfg.decoder_cross
        if self.cross:
            self.ln_q = nn.LayerNorm(d)
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
            self.cproj = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, cfg.mlp_ratio, cfg.dropout)

    def memory_kv(self, mem, cos, sin):
        """Keys/values of the trunk outputs ``mem`` (B, T, d)."""
        b, t, _ = mem.shape
        k, v = self.kv(mem).view(b, t, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return apply_rope(k, cos, sin), v

    def forward(self, z, mem_k, mem_v, q_cos, q_sin, mask):
        """``z`` (B, D, 65, d): decision token + slots of D decisions per
        row; ``mem_k/v`` (B, H, T, dh); ``mask`` (B, 1, D*65, T) bool (or
        None: every key); ``q_cos/sin`` (B, 1, D*65, dh/2)."""
        b, nd, ns, d = z.shape
        if self.cross:
            q = self.q(self.ln_q(z)).view(b, nd * ns, self.h, self.dh).transpose(1, 2)
            q = apply_rope(q, q_cos, q_sin)
            y = F.scaled_dot_product_attention(q, mem_k, mem_v, attn_mask=mask)
            z = z + self.cproj(y.transpose(1, 2).reshape(b, nd, ns, d))
        flat = z.reshape(b * nd, ns, d)
        q, k, v = self.qkv(self.ln1(flat)).view(b * nd, ns, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        flat = flat + self.proj(y.transpose(1, 2).reshape(b * nd, ns, d))
        flat = flat + self.mlp(self.ln2(flat))
        return flat.view(b, nd, ns, d)


def ply_features(ply: torch.Tensor) -> torch.Tensor:
    """Sinusoidal features of the ply (..., 2 * PLY_FEATURES), float32."""
    i = torch.arange(PLY_FEATURES, device=ply.device, dtype=torch.float32)
    inv = 1.0 / (1000.0 ** (i / PLY_FEATURES))
    ang = ply.float()[..., None] * inv
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class TokenEmbedding(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.kind = nn.Embedding(NUM_TOKEN_TYPES, d)
        self.square = nn.Embedding(64, d)
        self.content = nn.Embedding(fc.NUM_TOKEN_CONTENTS, d)
        self.move_from = nn.Embedding(65, d)
        self.move_to = nn.Embedding(65, d)
        self.promo = nn.Embedding(5, d)
        self.flags = nn.Embedding(64, d)
        self.ep = nn.Embedding(65, d)
        self.outcome = nn.Embedding(7, d)
        self.ply = nn.Linear(2 * PLY_FEATURES, d)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        typ = tok[..., 0]
        a, b = tok[..., 2], tok[..., 3]
        is_sq = (typ == 0).unsqueeze(-1)
        is_step = ((typ >= 1) & (typ <= 3)).unsqueeze(-1)
        x = self.kind(typ) + self.ply(ply_features(tok[..., 1]))
        sq = self.square(a.clamp(0, 63)) + self.content(b.clamp(0, fc.NUM_TOKEN_CONTENTS - 1))
        step = (
            self.move_from(a.clamp(0, 64)) + self.move_to(b.clamp(0, 64)) + self.promo(tok[..., 4].clamp(0, 4))
            + self.flags(tok[..., 5].clamp(0, 63)) + self.ep(tok[..., 6].clamp(0, 64))
            + self.outcome(tok[..., 7].clamp(0, 6))
        )
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        return x + torch.where(is_sq, sq, zero) + torch.where(is_step, step, zero)


# --------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------


class SeqState:
    """Incremental state of one stream (:meth:`SeqNet.init_state`)."""

    def __init__(self) -> None:
        self.caches: List[Optional[List[torch.Tensor]]] = []
        self.mem: Optional[torch.Tensor] = None          # (1, T, d) normed trunk outputs
        self.mem_kv: List[List[torch.Tensor]] = []       # per decoder layer (k, v)
        self.plies: List[int] = []
        self.slots = [-1] * 64                           # latest token index per square
        self.last_row: Optional[List[int]] = None

    @property
    def length(self) -> int:
        return len(self.plies)


class SeqNet(nn.Module):
    def __init__(self, config: Optional[SeqConfig] = None):
        super().__init__()
        cfg = config or SeqConfig()
        if cfg.d_model % cfg.heads or (cfg.d_model // cfg.heads) % 2:
            raise ValueError("d_model / heads must be an even integer")
        self.config = cfg
        d = cfg.d_model
        self.embed = TokenEmbedding(d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.ln_f = nn.LayerNorm(d)
        self.rope = Rope(d // cfg.heads, cfg.rope_base)
        self.slot_pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.unseen = nn.Parameter(torch.randn(d) * 0.02)
        self.slot_from_dec = nn.Linear(d, d)
        self.dec_layers = nn.ModuleList([SlotLayer(cfg) for _ in range(cfg.decoder_layers)])
        self.ln_dec = nn.LayerNorm(d)
        self.policy = nn.Linear(d, PLANES_PER_SQUARE)
        if cfg.pair_policy:
            self.pair_dim = d // 2
            self.pol_q = nn.Linear(d, self.pair_dim)
            self.pol_k = nn.Linear(d, self.pair_dim)
            # action -> from * 64 + to (off-board actions: to = 0; never legal)
            frm = torch.arange(fc.NUM_ACTIONS) // PLANES_PER_SQUARE
            self.register_buffer("action_pair", frm * 64 + action_to_squares().clamp_min(0), persistent=False)
        else:
            self.pol_q = self.pol_k = None
        self.value = nn.Sequential(nn.Linear(d, cfg.value_hidden), nn.GELU(), nn.Linear(cfg.value_hidden, 3))
        self.belief = nn.Linear(d, len(BELIEF_CLASSES)) if cfg.belief_head else None
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # -- shared pieces --------------------------------------------------------

    def _decode(self, mem, mem_kv, mem_plies, h_dec, slots, dec_t, dec_ply, valid):
        """Decoder over D decisions per row.

        ``mem`` (B, T, d) normed trunk outputs; ``h_dec`` (B, D, d) their
        decision tokens; ``slots`` (B, D, 64) latest token index per square
        (-1 none); ``dec_t`` (B, D) decision token index; ``dec_ply`` (B, D);
        ``valid`` (B, D) bool. Returns (B, D, 65, d) after the final LN."""
        b, nd, _ = slots.shape
        d = mem.shape[-1]
        idx = slots.clamp_min(0).reshape(b, nd * 64)
        gathered = torch.gather(mem, 1, idx[..., None].expand(-1, -1, d)).view(b, nd, 64, d)
        seen = (slots >= 0)[..., None]
        sl = torch.where(seen, gathered, self.unseen.view(1, 1, 1, d)) + self.slot_pos
        sl = sl + self.slot_from_dec(h_dec)[:, :, None, :]
        z = torch.cat([h_dec[:, :, None, :], sl], dim=2)  # (B, D, 65, d)
        q_cos = q_sin = mask = None
        if self.config.decoder_cross:
            t = mem.shape[1]
            qp = dec_ply[:, :, None].expand(-1, -1, 65).reshape(b, nd * 65)
            q_cos, q_sin = self.rope.cos_sin(qp)
            keys = torch.arange(t, device=mem.device)
            m = keys.view(1, 1, t) <= dec_t.masked_fill(~valid, 0)[:, :, None]  # (B, D, T)
            mask = m[:, :, None, :].expand(-1, -1, 65, -1).reshape(b, 1, nd * 65, t)
        for i, layer in enumerate(self.dec_layers):
            k, v = mem_kv[i] if mem_kv is not None else (None, None)
            z = layer(z, k, v, q_cos, q_sin, mask)
        return self.ln_dec(z)

    def _heads(self, z):
        """``z`` (N, 65, d) → policy (N, 4672), value (N, 3), belief (N, 7, 8, 8)."""
        n = z.shape[0]
        policy = self.policy(z[:, 1:]).reshape(n, 64 * PLANES_PER_SQUARE)
        if self.pol_q is not None:
            zs = z[:, 1:]
            pair = torch.matmul(self.pol_q(zs), self.pol_k(zs).transpose(1, 2)) / math.sqrt(self.pair_dim)
            policy = policy + torch.index_select(pair.reshape(n, 64 * 64), 1, self.action_pair)
        out = {"policy": policy, "value": self.value(z[:, 0])}
        if self.belief is not None:
            out["belief"] = self.belief(z[:, 1:]).permute(0, 2, 1).reshape(n, len(BELIEF_CLASSES), 8, 8)
        return out

    def _mem_kv(self, mem, cos, sin):
        if not self.config.decoder_cross:
            return None
        return [list(layer.memory_kv(mem, cos, sin)) for layer in self.dec_layers]

    # -- full sequences (training) --------------------------------------------

    def trunk(self, tokens: torch.Tensor, prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Normed trunk outputs (B, T, d) of token rows (B, T, 8); ``prev``
        (B, T): previous token about the same square (-1 none), needed with
        ``square_link`` (:func:`fogchess.seq.data.prev_same_square`)."""
        if self.config.square_link and prev is None:
            raise ValueError("square_link needs the batch's `prev` indices")
        cos, sin = self.rope.cos_sin(tokens[..., 1])
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, cos, sin, prev)
        return self.ln_f(x)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Every decision of a :func:`fogchess.seq.data.collate` batch (keys
        ``tokens``, ``dec_b``, ``dec_t``, ``slots``): outputs per decision in
        the batch's decision order."""
        tokens = batch["tokens"]
        dec_b, dec_t, slots = batch["dec_b"], batch["dec_t"], batch["slots"]
        bsz = tokens.shape[0]
        mem = self.trunk(tokens, batch.get("prev"))
        cos, sin = self.rope.cos_sin(tokens[..., 1])
        mem_kv = self._mem_kv(mem, cos, sin)
        # decisions -> (B, D) layout (dec_b is non-decreasing). The index
        # bookkeeping runs on the CPU: it needs a host sync for `nd` anyway,
        # and int64 bincount / cumsum are not available on every MPS build.
        n = dec_b.shape[0]
        db = dec_b.detach().cpu()
        counts = torch.bincount(db, minlength=bsz)
        nd = int(counts.max().item()) if n else 0
        starts = torch.cumsum(counts, 0) - counts
        flat = (db * nd + torch.arange(n) - starts[db]).to(tokens.device)
        pos_t = torch.zeros(bsz * nd, dtype=torch.long, device=tokens.device)
        pos_t[flat] = dec_t
        valid = torch.zeros(bsz * nd, dtype=torch.bool, device=tokens.device)
        valid[flat] = True
        sl = torch.full((bsz * nd, 64), -1, dtype=torch.long, device=tokens.device)
        sl[flat] = slots
        pos_t, valid, sl = pos_t.view(bsz, nd), valid.view(bsz, nd), sl.view(bsz, nd, 64)
        d = mem.shape[-1]
        h_dec = torch.gather(mem, 1, pos_t[..., None].expand(-1, -1, d))
        dec_ply = torch.gather(tokens[..., 1], 1, pos_t)
        z = self._decode(mem, mem_kv, tokens[..., 1], h_dec, sl, pos_t, dec_ply, valid)
        return self._heads(z.view(bsz * nd, 65, d)[flat])

    # -- incremental (play) ----------------------------------------------------

    def init_state(self) -> SeqState:
        st = SeqState()
        st.caches = [None] * len(self.blocks)
        return st

    @torch.no_grad()
    def extend(self, state: SeqState, rows: Any) -> SeqState:
        """Appends token rows (k, 8) of the next observation(s)."""
        dev = self.ln_f.weight.device
        r = torch.as_tensor(rows, dtype=torch.long).view(-1, fc.TOKEN_FIELDS).tolist()
        k = len(r)
        if k == 0:
            return state
        rows_t = torch.tensor(r, dtype=torch.long, device=dev).view(1, k, fc.TOKEN_FIELDS)
        base = state.length
        prev = []
        for j, row in enumerate(r):
            state.plies.append(int(row[1]))
            if row[0] == 0:
                prev.append(state.slots[int(row[2])])
                state.slots[int(row[2])] = base + j
            else:
                prev.append(-1)
        prev_t = torch.tensor(prev, dtype=torch.long, device=dev).view(1, k) if self.config.square_link else None
        cos, sin = self.rope.cos_sin(rows_t[..., 1])
        x = self.embed(rows_t)
        for i, blk in enumerate(self.blocks):
            x, state.caches[i] = blk.extend(x, cos, sin, state.caches[i], prev_t)
        x = self.ln_f(x)
        state.mem = x if state.mem is None else torch.cat([state.mem, x], dim=1)
        kv = self._mem_kv(x, cos, sin)
        if kv is not None:
            if not state.mem_kv:
                state.mem_kv = kv
            else:
                state.mem_kv = [[torch.cat([a, b], dim=2) for a, b in zip(old, new)] for old, new in zip(state.mem_kv, kv)]
        state.last_row = r[-1]
        return state

    @torch.no_grad()
    def decide(self, state: SeqState) -> Dict[str, torch.Tensor]:
        """Outputs at the latest token (must be a step token): policy logits
        (4672,), value logits (3,), belief logits (7, 8, 8) if enabled."""
        if state.mem is None or state.last_row is None or state.last_row[0] not in (1, 2, 3):
            raise ValueError("decide() needs a stream ending with a step token")
        dev = state.mem.device
        t = state.length - 1
        d = state.mem.shape[-1]
        h_dec = state.mem[:, t].view(1, 1, d)
        slots = torch.tensor(state.slots, dtype=torch.long, device=dev).view(1, 1, 64)
        dec_t = torch.tensor([[t]], dtype=torch.long, device=dev)
        dec_ply = torch.tensor([[state.plies[t]]], dtype=torch.long, device=dev)
        valid = torch.ones(1, 1, dtype=torch.bool, device=dev)
        z = self._decode(state.mem, state.mem_kv or None, None, h_dec, slots, dec_t, dec_ply, valid)
        out = self._heads(z.view(1, 65, d))
        return {k: v[0] for k, v in out.items()}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
