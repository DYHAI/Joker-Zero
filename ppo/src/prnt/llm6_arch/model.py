"""Six-layer Entity Transformer with LLM-style stabilization and fixed latent recurrence.

Architecture:
- One prelude block.
- Four recurrent core blocks, executed twice.
- One coda block.
- RMSNorm, per-head QK-Norm, a learned attention output gate, SwiGLU, and a
  source-entity-type x target-entity-type x attention-head relation bias.

The recurrent core receives half of the prelude representation before its second pass. This
keeps the parameter count fixed while giving the repeated pass a stable input anchor.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from prnt.env import (
    KIND_BOOSTER,
    KIND_CONSUMABLE,
    KIND_HAND,
    KIND_JOKER,
    KIND_PACK_CARD,
    KIND_SHOP_CARD,
    KIND_VOUCHER,
)
from prnt.model import BalatroEntityNet, ModelConfig

NUM_ENTITY_TYPES = 9
GLOBAL_TYPE = 0
HAND_TYPE = 1
JOKER_TYPE = 2
CONSUMABLE_TYPE = 3
SHOP_TYPE = 4
VOUCHER_TYPE = 5
BOOSTER_TYPE = 6
PACK_TYPE = 7
FALLBACK_TYPE = 8


class RMSNorm(nn.Module):
    """Root-mean-square normalization with fp32 statistics and trunk-dtype output."""

    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stats = x.float()
        stats = stats * torch.rsqrt(stats.square().mean(dim=-1, keepdim=True) + self.eps)
        return stats.to(x.dtype) * self.weight.to(x.dtype)


class StableTransformerBlock(nn.Module):
    """Pre-RMSNorm block with QK-Norm, attention output gate, and SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_gate = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2))
        nn.init.normal_(self.gate_up.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2))
        nn.init.zeros_(self.attn_gate)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        hidden = self.norm1(x)
        qkv = self.qkv(hidden).view(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        gate = torch.sigmoid(self.attn_gate).unsqueeze(0).unsqueeze(-2)
        attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq, dim)
        x = x + self.proj(attended)

        hidden = self.norm2(x)
        gate, value = self.gate_up(hidden).chunk(2, dim=-1)
        x = x + self.down(F.silu(gate) * value)
        return x


class LLMStableLoopNet(BalatroEntityNet):
    """Six-block Entity Transformer with a parameter-shared four-block core."""

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        *,
        core_loops: int = 2,
        injection_scale: float = 0.5,
    ) -> None:
        resolved = cfg or ModelConfig(n_layers=6, n_heads=4, d_ff=672)
        if resolved.n_layers != 6:
            raise ValueError("LLMStableLoopNet requires exactly six transformer blocks")
        if core_loops < 1:
            raise ValueError("core_loops must be >= 1")
        if injection_scale < 0.0:
            raise ValueError("injection_scale must be non-negative")

        super().__init__(resolved)
        self.core_loops = core_loops
        self.injection_scale = injection_scale

        d = self.cfg.d_model
        self.in_norm = RMSNorm(d)
        self.blocks = nn.ModuleList(
            [
                StableTransformerBlock(d, self.cfg.n_heads, self.cfg.d_ff)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(d)
        self.relation_bias = nn.Parameter(
            torch.zeros(self.cfg.n_heads, NUM_ENTITY_TYPES, NUM_ENTITY_TYPES)
        )
        self.register_buffer(
            "kind_entity_type_ids",
            self._make_kind_entity_type_ids(),
            persistent=False,
        )

    @staticmethod
    def _make_kind_entity_type_ids() -> torch.Tensor:
        types = torch.full((8,), FALLBACK_TYPE, dtype=torch.long)
        types[KIND_HAND] = HAND_TYPE
        types[KIND_JOKER] = JOKER_TYPE
        types[KIND_CONSUMABLE] = CONSUMABLE_TYPE
        types[KIND_SHOP_CARD] = SHOP_TYPE
        types[KIND_VOUCHER] = VOUCHER_TYPE
        types[KIND_BOOSTER] = BOOSTER_TYPE
        types[KIND_PACK_CARD] = PACK_TYPE
        return types

    @property
    def experiment_config(self) -> dict[str, Any]:
        """Checkpoint metadata consumed by live Steam and replay loaders."""
        return {
            "architecture": "llm6_rms_qknorm_swiglu_relbias_fixed_loop2",
            "model_class": type(self).__name__,
            "model_config": asdict(self.cfg),
            "loop_config": {
                "prelude_blocks": 1,
                "core_blocks": 4,
                "core_loops": self.core_loops,
                "coda_blocks": 1,
                "block_passes": 1 + 4 * self.core_loops + 1,
                "injection_scale": self.injection_scale,
            },
            "improvements": {
                "normalization": "RMSNorm",
                "qk_norm": True,
                "attention_output_gate": True,
                "ffn": "SwiGLU",
                "relation_bias": "source_entity_type_x_target_entity_type_x_head",
                "heads": self.cfg.n_heads,
                "head_dim": self.cfg.d_model // self.cfg.n_heads,
            },
        }

    def _build_relation_bias(self, dtype: torch.dtype, type_ids: torch.Tensor) -> torch.Tensor:
        if type_ids.ndim == 1:
            typed = self.relation_bias[:, type_ids[:, None], type_ids[None, :]]
            return typed.unsqueeze(0).to(dtype)
        batch, seq = type_ids.shape
        left = type_ids[:, :, None].expand(batch, seq, seq)
        right = type_ids[:, None, :].expand(batch, seq, seq)
        typed = self.relation_bias[:, left, right].permute(1, 0, 2, 3)
        return typed.to(dtype)

    def _embed_with_relation_bias(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, attention_bias = self._embed_inputs(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        type_ids = torch.cat(
            [
                torch.full(
                    (global_feats.shape[0], 1),
                    GLOBAL_TYPE,
                    dtype=torch.long,
                    device=global_feats.device,
                ),
                self.kind_entity_type_ids[tok_kind.long()],
            ],
            dim=1,
        )
        attention_bias = attention_bias + self._build_relation_bias(x.dtype, type_ids)
        return x, attention_bias

    def _run_looped_trunk(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> torch.Tensor:
        x, attention_bias = self._embed_with_relation_bias(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )

        blocks = list(self.blocks)
        prelude = blocks[:1]
        core = blocks[1:5]
        coda = blocks[5:]

        x = self._run_blocks(x, attention_bias, prelude)
        prelude_state = x
        for loop_index in range(self.core_loops):
            if loop_index > 0:
                x = x + self.injection_scale * prelude_state
            x = self._run_blocks(x, attention_bias, core)
        return self._run_blocks(x, attention_bias, coda)

    def encode(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._run_looped_trunk(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        return self._finish_trunk(x)

    def forward(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        play_previews: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._run_looped_trunk(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        cls, ent = self._finish_trunk(x)
        return self._apply_heads(cls, ent, tok_valid, tok_kind, play_previews, action_mask)
