"""Tests for the three-layer, non-recurrent Joker-Zero-Flash branch."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from prnt.checkpoint_compat import create_policy_from_checkpoint
from prnt.env import ACTION_DIM, FastBalatroVecEnv
from prnt.Joker_Zero_Flash.curriculum import (
    STAGE_BUDGET,
    TOTAL_BUDGET,
    curriculum_schedule,
    stage_config,
    validate_schedule,
)
from prnt.Joker_Zero_Flash.model import JokerZeroFlashNet
from prnt.model import ModelConfig
from prnt.Six_Tranformer_Rep.curriculum import stage_config as six_stage_config


def test_flash_is_three_single_pass_blocks_and_keeps_full_action_head() -> None:
    cfg = ModelConfig(d_model=64, n_layers=3, n_heads=4, d_ff=128, d_subset=32)
    model = JokerZeroFlashNet(cfg, dynamic_tokens=True).eval()
    assert len(model.blocks) == 3
    assert model.core_loops == 0

    calls = [0, 0, 0]
    hooks = []
    for index, block in enumerate(model.blocks):
        hooks.append(
            block.register_forward_hook(
                lambda _module, _args, _output, i=index: calls.__setitem__(i, calls[i] + 1)
            )
        )

    env = FastBalatroVecEnv(num_envs=2, num_threads=1, seed=902)
    batch = env.reset()
    with torch.inference_mode():
        outputs = model(
            torch.from_numpy(batch.global_feats),
            torch.from_numpy(batch.tok_valid),
            torch.from_numpy(batch.tok_kind),
            torch.from_numpy(batch.tok_center),
            torch.from_numpy(batch.tok_slot),
            torch.from_numpy(batch.tok_feats),
            torch.from_numpy(batch.play_previews),
            torch.from_numpy(batch.action_mask),
        )
    for hook in hooks:
        hook.remove()

    assert calls == [1, 1, 1]
    assert outputs[0].shape == (2, ACTION_DIM)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)

    metadata = model.experiment_config
    assert metadata["model_class"] == "JokerZeroFlashNet"
    assert metadata["architecture"] == "joker_zero_flash_three_layer_lossless_public_context"
    assert metadata["release_version"] == 1
    assert metadata["loop_config"] == {
        "prelude_blocks": 0,
        "core_blocks": 0,
        "core_loops": 0,
        "coda_blocks": 0,
        "block_passes": 3,
        "injection_scale": 0.0,
        "loop": False,
    }
    assert metadata["flash_config"]["loop"] is False
    assert metadata["observation_schema"]["version"] == 11
    assert metadata["observation_schema"]["token_packing"]["enabled"] is True


def test_flash_checkpoint_round_trip() -> None:
    cfg = ModelConfig(d_model=64, n_layers=3, n_heads=4, d_ff=128, d_subset=32)
    model = JokerZeroFlashNet(cfg, dynamic_tokens=True)
    checkpoint = {
        "model": model.state_dict(),
        "model_config": asdict(cfg),
        "experiment_config": model.experiment_config,
        "model_class": "JokerZeroFlashNet",
    }
    loaded = create_policy_from_checkpoint(checkpoint, cfg)
    assert isinstance(loaded, JokerZeroFlashNet)
    loaded.load_state_dict(checkpoint["model"], strict=True)


def test_flash_production_parameter_budget_is_smaller() -> None:
    model = JokerZeroFlashNet()
    assert sum(parameter.numel() for parameter in model.parameters()) == 5_182_104
    assert model.cfg.n_layers == 3


def test_flash_curriculum_inherits_joker_zero_except_trunk(tmp_path: Path) -> None:
    validate_schedule()
    for stage in range(1, 9):
        flash_dir = tmp_path / "flash" / str(stage)
        baseline_dir = tmp_path / "joker-zero" / str(stage)
        flash = stage_config(stage, flash_dir, seed=42)
        baseline = six_stage_config(stage, baseline_dir, seed=42)
        assert flash.total_steps == (stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET)
        assert flash.n_layers == 3
        assert flash.lr_warmup_updates == baseline.lr_warmup_updates == 20

        flash_values = asdict(flash)
        baseline_values = asdict(baseline)
        assert flash_values.pop("n_layers") == 3
        assert baseline_values.pop("n_layers") == 6
        flash_values.pop("run_dir")
        baseline_values.pop("run_dir")
        assert flash_values == baseline_values

    schedule = curriculum_schedule(tmp_path / "flash-run")
    assert schedule["architecture"] == "joker_zero_flash_three_layer_lossless_public_context"
    assert schedule["total_budget"] == 300_000_000
    assert [stage["total_steps"] for stage in schedule["stages"]] == [
        20_000_000,
        40_000_000,
        60_000_000,
        80_000_000,
        100_000_000,
        120_000_000,
        140_000_000,
        300_000_000,
    ]
    assert all(stage["n_layers"] == 3 for stage in schedule["stages"])
    assert all(stage["lr_warmup_updates"] == 20 for stage in schedule["stages"])
