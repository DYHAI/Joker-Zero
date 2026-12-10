"""Tests for the six-layer LLM-style Entity Transformer experiment."""

from __future__ import annotations

from pathlib import Path

import torch

from prnt.env import (
    ACTION_DIM,
    MAX_TOKENS,
    TOK_BOOSTER_START,
    TOK_CONSUMABLE_START,
    TOK_HAND_START,
    TOK_JOKER_START,
    TOK_PACK_START,
    TOK_SHOP_CARD_START,
    TOK_VOUCHER_START,
    FastBalatroVecEnv,
)
from prnt.llm6_arch.curriculum import (
    STAGES,
    _stage_run_dir,
    gold_mixed_stakes,
    validate_schedule,
)
from prnt.llm6_arch.model import (
    BOOSTER_TYPE,
    CONSUMABLE_TYPE,
    HAND_TYPE,
    JOKER_TYPE,
    NUM_ENTITY_TYPES,
    PACK_TYPE,
    SHOP_TYPE,
    VOUCHER_TYPE,
    LLMStableLoopNet,
    RMSNorm,
    StableTransformerBlock,
)
from prnt.model import ModelConfig


def _batch(device: torch.device, num_envs: int = 4) -> tuple[torch.Tensor, ...]:
    env = FastBalatroVecEnv(num_envs=num_envs, num_threads=2, seed=7)
    batch = env.reset()
    return (
        torch.from_numpy(batch.global_feats).to(device),
        torch.from_numpy(batch.tok_valid).to(device),
        torch.from_numpy(batch.tok_kind).to(device),
        torch.from_numpy(batch.tok_center).to(device),
        torch.from_numpy(batch.tok_slot).to(device),
        torch.from_numpy(batch.tok_feats).to(device),
        torch.from_numpy(batch.play_previews).to(device),
        torch.from_numpy(batch.action_mask).to(device),
    )


def test_stable_block_components_and_parameter_matched_swiglu() -> None:
    d_model = 256
    n_heads = 4
    d_ff = 672
    block = StableTransformerBlock(d_model, n_heads, d_ff)

    assert isinstance(block.norm1, RMSNorm)
    assert isinstance(block.norm2, RMSNorm)
    assert block.q_norm.weight.shape == (d_model // n_heads,)
    assert block.k_norm.weight.shape == (d_model // n_heads,)
    assert block.attn_gate.shape == (n_heads, d_model // n_heads)
    assert block.gate_up.out_features == 2 * d_ff

    old_ffn_parameters = 2 * d_model * 1024
    swiglu_parameters = 3 * d_model * d_ff
    assert 0.95 < swiglu_parameters / old_ffn_parameters < 1.01


def test_llm6_forward_backward_relation_bias_and_metadata() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=64, n_layers=6, n_heads=4, d_ff=168, d_subset=32)
    model = LLMStableLoopNet(cfg).to(device)
    batch = _batch(device)

    logits, v_tac, v_mac, v_tac_logits, v_mac_logits = model(*batch)
    assert logits.shape == (4, ACTION_DIM)
    assert v_tac.shape == (4,)
    assert v_mac.shape == (4,)
    assert v_tac_logits.shape == (4, cfg.num_value_bins)
    assert v_mac_logits.shape == (4, cfg.num_value_bins)
    outputs = (logits, v_tac, v_mac, v_tac_logits, v_mac_logits)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)

    assert model.relation_bias.shape == (cfg.n_heads, NUM_ENTITY_TYPES, NUM_ENTITY_TYPES)
    assert model._build_relation_bias(torch.float32).shape == (
        1,
        cfg.n_heads,
        MAX_TOKENS + 1,
        MAX_TOKENS + 1,
    )
    types = model.entity_type_ids
    assert types[0] == 0
    assert bool((types[1 + TOK_HAND_START : 1 + TOK_JOKER_START] == HAND_TYPE).all())
    assert bool((types[1 + TOK_JOKER_START : 1 + TOK_CONSUMABLE_START] == JOKER_TYPE).all())
    assert bool(
        (types[1 + TOK_CONSUMABLE_START : 1 + TOK_SHOP_CARD_START] == CONSUMABLE_TYPE).all()
    )
    assert bool((types[1 + TOK_SHOP_CARD_START : 1 + TOK_VOUCHER_START] == SHOP_TYPE).all())
    assert bool((types[1 + TOK_VOUCHER_START : 1 + TOK_BOOSTER_START] == VOUCHER_TYPE).all())
    assert bool((types[1 + TOK_BOOSTER_START : 1 + TOK_PACK_START] == BOOSTER_TYPE).all())
    assert bool((types[1 + TOK_PACK_START : 1 + MAX_TOKENS] == PACK_TYPE).all())

    loss = (
        torch.logsumexp(logits, dim=-1).mean()
        + v_tac.mean()
        + v_mac.mean()
        + v_tac_logits.mean() * 0.0
        + v_mac_logits.mean() * 0.0
    )
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(gradient).all()) for gradient in grads)

    metadata = model.experiment_config
    assert metadata["model_class"] == "LLMStableLoopNet"
    assert metadata["improvements"]["heads"] == 4
    assert metadata["improvements"]["head_dim"] == 16
    assert metadata["loop_config"]["block_passes"] == 10
    assert metadata["loop_config"]["core_loops"] == 2


def test_curriculum_budget_and_gold_mix() -> None:
    validate_schedule()
    assert [stage.target_step for stage in STAGES[:-1]] == [
        10_000_000,
        20_000_000,
        30_000_000,
        40_000_000,
        50_000_000,
        60_000_000,
        70_000_000,
    ]
    assert STAGES[-1].target_step == 300_000_000

    stakes = gold_mixed_stakes()
    assert len(stakes) == 70
    assert stakes.count(8) == 63
    assert {stake: stakes.count(stake) for stake in range(1, 8)} == {
        stake: 1 for stake in range(1, 8)
    }


def test_curriculum_stages_have_independent_run_directories() -> None:
    root = Path("runs/example")
    assert _stage_run_dir(root, 0, STAGES[0]) == root / "stages/01-white"
    assert _stage_run_dir(root, 7, STAGES[7]) == root / "stages/08-gold"
