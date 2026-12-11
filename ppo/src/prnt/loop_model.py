"""Parameter-identical latent recurrence for the Balatro Entity Transformer.

The first trunk block is a fixed prelude, the middle blocks form a reusable recurrent core,
and the final block is a coda.  A one-loop forward pass is exactly the original four-block
model path, so an existing checkpoint can be resumed without changing any parameter key or
shape.  Extra loops refine only the latent entity state; no halting parameters are introduced.

When ``min_loops == max_loops`` the network performs that fixed number of loops. Otherwise,
the per-decision loop count is selected from the model's own successive policy distributions:
the model stops after its legal-action distribution has stabilized, or immediately after the
first loop when its normalized action entropy is below the configured confidence threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from prnt.model import BalatroEntityNet, ModelConfig


@dataclass(frozen=True)
class LoopConfig:
    """Inference and training controls for latent recurrence."""

    min_loops: int = 1
    max_loops: int = 4
    injection_scale: float = 0.5
    kl_threshold: float = 1.0e-3
    entropy_threshold: float = 0.10

    def __post_init__(self) -> None:
        if self.min_loops < 1:
            raise ValueError("min_loops must be >= 1")
        if self.max_loops < self.min_loops:
            raise ValueError("max_loops must be >= min_loops")
        if self.injection_scale < 0.0:
            raise ValueError("injection_scale must be non-negative")
        if self.kl_threshold < 0.0 or self.entropy_threshold < 0.0:
            raise ValueError("stopping thresholds must be non-negative")


class LoopBalatroEntityNet(BalatroEntityNet):
    """Reuse the existing four-layer Entity Transformer as an adaptive-depth network.

    `loops=1` is byte-for-byte the baseline trunk path.  For additional loops, the recurrent
    core receives its previous latent state plus a fixed-strength injection of the prelude
    representation (Huginn-style input re-injection).  All added controls are Python
    dataclass fields; the parameter set and `state_dict` remain identical to the baseline.
    """

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        loop_cfg: LoopConfig | None = None,
    ) -> None:
        super().__init__(cfg)
        self.loop_cfg = loop_cfg or LoopConfig()
        self.last_loop_stats: dict[str, float] = {}

    @property
    def is_fixed_depth(self) -> bool:
        """Whether every decision uses the same configured number of latent loops."""
        return self.loop_cfg.min_loops == self.loop_cfg.max_loops

    @property
    def experiment_config(self) -> dict[str, Any]:
        """Metadata persisted in loop checkpoints but ignored by baseline loaders."""
        return {
            "architecture": (
                "fixed_latent_recurrence"
                if self.is_fixed_depth
                else "adaptive_latent_recurrence"
            ),
            "model_class": type(self).__name__,
            "fixed_loops": (
                self.loop_cfg.max_loops if self.is_fixed_depth else None
            ),
            "loop_config": asdict(self.loop_cfg),
        }

    def _block_groups(
        self,
    ) -> tuple[list[torch.nn.Module], list[torch.nn.Module], list[torch.nn.Module]]:
        """Return `(prelude, recurrent_core, coda)` without duplicating parameters."""
        blocks = list(self.blocks)
        if len(blocks) >= 3:
            return blocks[:1], blocks[1:-1], blocks[-1:]
        if len(blocks) == 2:
            return blocks[:1], [], blocks[1:]
        if len(blocks) == 1:
            return [], [], blocks
        raise ValueError("LoopBalatroEntityNet requires at least one transformer block")

    @staticmethod
    def _masked_policy_stats(
        masked_logits: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return legal-action probabilities and entropy normalized to `[0, 1]`."""
        probs = F.softmax(masked_logits, dim=-1)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        n_legal = action_mask.sum(dim=-1).clamp(min=2)
        return probs, entropy / torch.log(n_legal.float())

    def forward_adaptive(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        play_previews: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        min_loops: int | None = None,
        max_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run adaptive latent reasoning and return the usual policy/critic tuple.

        Pass `min_loops == max_loops` to force a fixed inference depth for an ablation.
        The model stores only lightweight scalar loop statistics in `last_loop_stats`.
        """
        lo = self.loop_cfg.min_loops if min_loops is None else min_loops
        hi = self.loop_cfg.max_loops if max_loops is None else max_loops
        if lo < 1 or hi < lo:
            raise ValueError("expected 1 <= min_loops <= max_loops")

        x, full_bias = self._embed_inputs(
            global_feats, tok_valid, tok_kind, tok_center, tok_slot, tok_feats
        )
        prelude, core, coda = self._block_groups()
        if prelude:
            x = self._run_blocks(x, full_bias, prelude)
        prelude_x = x

        batch_size = global_feats.shape[0]
        device = global_feats.device
        active_idx = torch.arange(batch_size, device=device, dtype=torch.long)
        loop_counts = torch.zeros(batch_size, device=device, dtype=torch.int64)
        previous_probs: torch.Tensor | None = None
        result_logits: torch.Tensor | None = None
        result_v_tac: torch.Tensor | None = None
        result_v_mac: torch.Tensor | None = None
        result_v_tac_logits: torch.Tensor | None = None
        result_v_mac_logits: torch.Tensor | None = None

        for loop_i in range(1, hi + 1):
            if loop_i == 1:
                core_input = x
            else:
                core_input = x + self.loop_cfg.injection_scale * prelude_x[active_idx]

            active_bias = full_bias[active_idx]
            if core:
                x_active = self._run_blocks(core_input, active_bias, core)
            else:
                x_active = core_input
            if coda:
                x_active = self._run_blocks(x_active, active_bias, coda)
            cls, ent = self._finish_trunk(x_active)

            logits, v_tac, v_mac, v_tac_logits, v_mac_logits = self._apply_heads(
                cls,
                ent,
                tok_valid[active_idx],
                tok_kind[active_idx],
                play_previews[active_idx],
                action_mask[active_idx],
            )
            if result_logits is None:
                result_logits = torch.zeros(
                    (batch_size, logits.shape[-1]), device=device, dtype=logits.dtype
                )
                result_v_tac = torch.zeros(batch_size, device=device, dtype=v_tac.dtype)
                result_v_mac = torch.zeros(batch_size, device=device, dtype=v_mac.dtype)
                result_v_tac_logits = torch.zeros_like(v_tac_logits[:1]).expand(
                    batch_size, -1
                ).clone()
                result_v_mac_logits = torch.zeros_like(v_mac_logits[:1]).expand(
                    batch_size, -1
                ).clone()
            assert result_v_tac is not None
            assert result_v_mac is not None
            assert result_v_tac_logits is not None
            assert result_v_mac_logits is not None
            result_logits = result_logits.index_copy(0, active_idx, logits)
            result_v_tac = result_v_tac.index_copy(0, active_idx, v_tac)
            result_v_mac = result_v_mac.index_copy(0, active_idx, v_mac)
            result_v_tac_logits = result_v_tac_logits.index_copy(0, active_idx, v_tac_logits)
            result_v_mac_logits = result_v_mac_logits.index_copy(0, active_idx, v_mac_logits)
            loop_counts[active_idx] += 1

            # Fixed-depth runs must not evaluate adaptive stopping predicates in the hot path.
            # Besides being unnecessary, the tensor-to-Python conversion breaks torch.compile.
            if self.is_fixed_depth:
                if loop_i == hi:
                    break
                x = x_active
                continue

            probs, normalized_entropy = self._masked_policy_stats(
                logits, action_mask[active_idx]
            )
            confident = normalized_entropy <= self.loop_cfg.entropy_threshold
            if previous_probs is None:
                converged = torch.zeros_like(confident)
            else:
                prev_log = previous_probs.clamp(min=1e-12).log()
                curr_log = probs.clamp(min=1e-12).log()
                kl = (previous_probs * (prev_log - curr_log)).sum(dim=-1)
                converged = kl <= self.loop_cfg.kl_threshold
            should_stop = (loop_i >= lo) & (confident | converged)
            if loop_i == hi or not bool((~should_stop).any()):
                break

            keep = ~should_stop
            active_idx = active_idx[keep]
            x = x_active[keep]
            previous_probs = probs[keep].detach()

        assert result_logits is not None
        assert result_v_tac is not None
        assert result_v_mac is not None
        assert result_v_tac_logits is not None
        assert result_v_mac_logits is not None
        if not self.training and not torch.compiler.is_compiling():
            counts_cpu = loop_counts.detach().cpu()
            self.last_loop_stats = {
                "loop_mean": float(counts_cpu.float().mean().item()),
                "loop_min": float(counts_cpu.min().item()),
                "loop_max": float(counts_cpu.max().item()),
                "loop_p90": float(torch.quantile(counts_cpu.float(), 0.9).item()),
                **{
                    f"loop_{depth}": float((counts_cpu == depth).float().mean().item())
                    for depth in range(1, hi + 1)
                },
            }
        return (
            result_logits,
            result_v_tac,
            result_v_mac,
            result_v_tac_logits,
            result_v_mac_logits,
        )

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
        return self.forward_adaptive(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
            play_previews,
            action_mask,
        )
