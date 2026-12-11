"""Tests for the White-stake endless Joker-Zero-Flash-Inf variant."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from prnt.checkpoint_compat import create_policy_from_checkpoint
from prnt.env import (
    ACT_CASH_OUT,
    ACT_SELECT_BLIND,
    ACT_SWAP_HAND_RIGHT_START,
    NUM_SUBSETS,
    FastBalatroVecEnv,
)
from prnt.Joker_Zero_Flash.model import JokerZeroFlashNet
from prnt.Joker_Zero_Flash_Inf.curriculum import (
    STAGE_BUDGETS,
    TOTAL_BUDGET,
    curriculum_schedule,
    stage_config,
    validate_schedule,
)
from prnt.Joker_Zero_Flash_Inf.model import (
    INF_ARCHITECTURE,
    JokerZeroFlashInfNet,
)
from prnt.model import ModelConfig
from prnt.seeds import SPLIT_MAP
from prnt.train import (
    _load_warm_start_state,
    _validate_warm_start_metadata,
    validate_train_config,
)

ACT_SWAP_HAND_RIGHT_0 = ACT_SWAP_HAND_RIGHT_START


def _small_flash_config(*, value_max: float) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        value_min=-0.5,
        value_max=value_max,
    )


def test_inf_keeps_flash_parameters_and_identifies_variant() -> None:
    model = JokerZeroFlashInfNet()
    assert sum(parameter.numel() for parameter in model.parameters()) == 5_182_104
    assert model.cfg.n_layers == 3
    assert model.core_loops == 0
    metadata = model.experiment_config
    assert metadata["architecture"] == INF_ARCHITECTURE
    assert metadata["inf_config"]["stake"] == "white"
    assert metadata["inf_config"]["endless_after_ante8"] is True


def test_inf_schedule_is_white_only_and_endless(tmp_path: Path) -> None:
    validate_schedule()
    for stage, budget in enumerate(STAGE_BUDGETS, start=1):
        cfg = stage_config(stage, tmp_path / str(stage), seed=42 + stage)
        assert cfg.total_steps == budget
        assert cfg.stakes == (1,)
        assert len(cfg.back_keys) == 15
        assert cfg.endless and cfg.eval_endless
        assert cfg.reward_mode == "endless"
        assert cfg.init_checkpoint is None
        assert cfg.boss_practice_prob == 0.0
        assert cfg.lr_warmup_updates == 20
        validate_train_config(cfg)

    schedule = curriculum_schedule(tmp_path / "run")
    assert schedule["stake"] == "white"
    assert schedule["endless_after_ante8"] is True
    assert schedule["total_budget"] == TOTAL_BUDGET == 200_000_000
    assert [stage["total_steps"] for stage in schedule["stages"]] == [
        20_000_000,
        60_000_000,
        120_000_000,
        200_000_000,
    ]
    assert all(stage["save_every"] == 250 for stage in schedule["stages"])

    mismatch = replace(stage_config(1, tmp_path / "bad", seed=7), endless=False)
    with pytest.raises(ValueError, match="must be enabled together"):
        validate_train_config(mismatch)


def test_flash_policy_warm_start_rebases_only_value_heads() -> None:
    flash_cfg = _small_flash_config(value_max=8.2)
    flash = JokerZeroFlashNet(flash_cfg, dynamic_tokens=True)
    checkpoint = {
        "model": flash.state_dict(),
        "model_config": asdict(flash_cfg),
        "experiment_config": flash.experiment_config,
        "model_class": "JokerZeroFlashNet",
    }

    inf_cfg = _small_flash_config(value_max=32.0)
    inf = JokerZeroFlashInfNet(inf_cfg, dynamic_tokens=True)
    initial_critic = {
        name: parameter.detach().clone()
        for name, parameter in inf.named_parameters()
        if name.startswith(("v_tac_head.", "v_mac_head."))
    }
    reset_value_heads = _validate_warm_start_metadata(checkpoint, inf, inf_cfg)
    assert reset_value_heads is True
    _load_warm_start_state(
        inf,
        checkpoint["model"],
        reset_value_heads=reset_value_heads,
        label="policy",
    )

    for name, parameter in flash.named_parameters():
        if not name.startswith(("v_tac_head.", "v_mac_head.")):
            assert torch.equal(dict(inf.named_parameters())[name], parameter)
    for name, initial in initial_critic.items():
        assert torch.equal(dict(inf.named_parameters())[name], initial)
    assert float(inf.value_bin_edges[-1]) == pytest.approx(32.0)


def test_inf_checkpoint_is_supported_by_strict_evaluation_loader() -> None:
    cfg = _small_flash_config(value_max=32.0)
    model = JokerZeroFlashInfNet(cfg, dynamic_tokens=True)
    checkpoint = {
        "model": model.state_dict(),
        "model_config": asdict(cfg),
        "experiment_config": model.experiment_config,
        "model_class": "JokerZeroFlashInfNet",
    }
    loaded = create_policy_from_checkpoint(checkpoint, cfg)
    assert isinstance(loaded, JokerZeroFlashInfNet)
    loaded.load_state_dict(checkpoint["model"], strict=True)


def test_endless_reward_pays_depth_scaled_small_blind_clear() -> None:
    env = FastBalatroVecEnv(
        num_envs=1,
        num_threads=1,
        reward_mode="endless",
        endless=True,
        auto_reset=False,
    )
    cleared = False
    for seed in SPLIT_MAP["DEV-500"][:20]:
        env.reset(seeds=[seed])
        batch = env.step(np.array([ACT_SELECT_BLIND], dtype=np.int64))
        assert float(batch.rewards[0]) == 0.0
        assert bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0])
        batch = env.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
        assert float(batch.rewards[0]) == pytest.approx(-0.001)

        for _ in range(10):
            if bool(batch.terminated[0] or batch.truncated[0]):
                break
            play_mask = batch.action_mask[0, :NUM_SUBSETS]
            assert bool(play_mask.any())
            scores = np.where(play_mask, batch.play_previews[0, :, 0], -1e9)
            batch = env.step(np.array([int(np.argmax(scores))], dtype=np.int64))
            if bool(batch.action_mask[0, ACT_CASH_OUT]):
                assert float(batch.rewards[0]) == pytest.approx(0.08)
                assert float(batch.ep_rounds[0]) == 1.0
                assert not bool(batch.terminated[0])
                cleared = True
                break
        if cleared:
            break
    assert cleared, "Expected greedy play previews to clear Small Blind 1"
