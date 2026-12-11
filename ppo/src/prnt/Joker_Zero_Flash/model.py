"""Three-layer Entity Transformer for Joker-Zero-Flash.

Flash keeps the complete Joker-Zero public observation, semantic conditioning, dynamic entity
pooling, action heads, critics, and PPO contract. It changes only the trunk: three physical
transformer blocks are executed once, with no recurrent loop or prelude injection.
"""

from __future__ import annotations

from typing import Any

import torch

from prnt.llm6_arch.model import GLOBAL_TYPE, JOKER_TYPE
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.Six_Tranformer_Rep.model import SixTransformerRepNet

FLASH_OBSERVATION_SCHEMA_VERSION = 11
FLASH_MODEL_RELEASE_VERSION = 1


class JokerZeroFlashNet(SixTransformerRepNet):
    """Three-block, single-pass Joker-Zero policy."""

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        *,
        semantic_dim: int = 8,
        dynamic_tokens: bool = True,
        token_bucket_override: int | None = None,
    ) -> None:
        resolved = cfg or ModelConfig(n_layers=3, n_heads=4, d_ff=672)
        if resolved.n_layers != 3:
            raise ValueError("JokerZeroFlashNet requires exactly three transformer blocks")
        if semantic_dim < 1:
            raise ValueError("semantic_dim must be positive")

        # Bypass SixTransformerRepNet.__init__, which intentionally requires six blocks, while
        # reusing its representation, conditioning, action-head, and semantic implementations.
        BalatroEntityNet.__init__(self, resolved)
        self.core_loops = 0
        self.injection_scale = 0.0
        self.semantic_dim = semantic_dim
        self.dynamic_tokens = dynamic_tokens
        self.token_bucket_override = token_bucket_override
        self._init_semantic_modules(self.cfg.d_model)

    @property
    def experiment_config(self) -> dict[str, Any]:
        metadata = super().experiment_config
        metadata["architecture"] = "joker_zero_flash_three_layer_lossless_public_context"
        metadata["release_version"] = FLASH_MODEL_RELEASE_VERSION
        metadata["implementation_revision"] = 1
        metadata["observation_schema"]["version"] = FLASH_OBSERVATION_SCHEMA_VERSION
        metadata["loop_config"] = {
            "prelude_blocks": 0,
            "core_blocks": 0,
            "core_loops": 0,
            "coda_blocks": 0,
            "block_passes": self.cfg.n_layers,
            "injection_scale": 0.0,
            "loop": False,
        }
        metadata["loop_version"] = 0
        metadata["flash_config"] = {
            "transformer_blocks": self.cfg.n_layers,
            "loop": False,
            "execution": "three independent blocks in one forward pass",
            "shared_observation_contract": "Joker-Zero v11",
        }
        return metadata

    def _run_looped_trunk(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x, base_bias, condition, semantic_effects = self._embed_with_semantics(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        blocks = list(self.blocks)

        if not self.dynamic_tokens:
            entity_types = torch.cat(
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
            valid_seq = torch.cat(
                [
                    torch.ones(
                        (global_feats.shape[0], 1),
                        dtype=torch.bool,
                        device=global_feats.device,
                    ),
                    tok_valid,
                ],
                dim=1,
            )
            semantic_effects = self._add_context_synergy(
                semantic_effects,
                valid_seq,
                entity_types,
            )
            joker_slots = torch.cat(
                [
                    torch.full(
                        (global_feats.shape[0], 1),
                        -1,
                        dtype=tok_slot.dtype,
                        device=global_feats.device,
                    ),
                    tok_slot,
                ],
                dim=1,
            )
            joker_slots = torch.where(
                entity_types == JOKER_TYPE,
                joker_slots,
                torch.full_like(joker_slots, -1),
            )
            x = self._run_conditioned_blocks(
                x,
                base_bias,
                condition,
                semantic_effects,
                entity_types,
                joker_slots,
                blocks,
            )
            return x, None, None

        (
            x,
            base_bias,
            condition,
            semantic_effects,
            entity_type_ids,
            joker_slots,
            gather_index,
            compact_valid,
        ) = self._compact_embedded(
            x,
            base_bias,
            condition,
            semantic_effects,
            tok_valid,
            tok_kind,
            tok_slot,
        )
        x = self._run_conditioned_blocks(
            x,
            base_bias,
            condition,
            semantic_effects,
            entity_type_ids,
            joker_slots,
            blocks,
        )
        return x, gather_index, compact_valid
