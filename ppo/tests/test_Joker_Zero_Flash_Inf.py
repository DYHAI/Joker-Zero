"""Tests for the White-stake endless Joker-Zero-Flash-Inf variant."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from prnt.checkpoint_compat import create_policy_from_checkpoint
from prnt.diagnostics import episode_metrics
from prnt.env import (
    ACT_CASH_OUT,
    ACT_SELECT_BLIND,
    ACT_SWAP_HAND_RIGHT_START,
    NUM_SUBSETS,
    FastBalatroVecEnv,
)
from prnt.evaluate import FastEvalResult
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
from prnt.seeds import SPLIT_MAP, wilson_ci
from prnt.train import (
    _evaluation_improved,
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
    assert "ante8_boss_landmark" not in schedule["reward"]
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


def test_endless_checkpoint_selection_prioritizes_mean_ante() -> None:
    assert _evaluation_improved(
        eval_win_rate=0.40,
        eval_mean_ante=10.5,
        best_win_rate=0.60,
        best_mean_ante=9.0,
        endless=True,
    )
    assert not _evaluation_improved(
        eval_win_rate=0.80,
        eval_mean_ante=9.0,
        best_win_rate=0.40,
        best_mean_ante=10.5,
        endless=True,
    )


def test_endless_ante8_winner_can_still_be_diagnosed_as_later_failure() -> None:
    flat, nested = episode_metrics(
        [
            {
                "won": True,
                "game_over": True,
                "ante": 11.0,
                "rounds": 31.0,
                "raw_return": 8.0,
                "tactical_return": 6.0,
                "macro_return": 2.0,
                "deck": 0,
                "stake": 1,
                "ante_bucket": 3,
                "phase": 1,
                "boss": 1,
                "failure_reason": "boss_at_ante_11",
            }
        ]
    )
    assert flat["failure_rate"] == 1.0
    assert nested["failure"]["boss_at_ante_11"]["count"] == 1.0


def test_inf_train_forwards_endless_mode_to_formal_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prnt.train as train_module

    seen: dict[str, object] = {}

    def fake_evaluate(_model: object, **kwargs: object) -> FastEvalResult:
        seen.update(kwargs)
        return FastEvalResult(
            split="DEV-500",
            n_seeds=1,
            win_ci=wilson_ci(0, 1),
            mean_ante=1.0,
            max_ante=1,
            mean_rounds=0.0,
            outcomes=(False,),
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_module, "evaluate_model", fake_evaluate)
    cfg = replace(
        stage_config(1, tmp_path / "eval-forward", seed=11),
        num_envs=2,
        num_threads=1,
        rollout_steps=4,
        total_steps=8,
        minibatch_size=8,
        microbatch_size=8,
        microbatch_sizes_by_token_bucket=(),
        ppo_epochs=1,
        d_model=32,
        n_heads=2,
        d_ff=64,
        d_subset=16,
        max_steps_per_ep=32,
        lr_warmup_updates=1,
        eval_every=1,
        eval_seeds=1,
        eval_batch_envs=1,
        eval_all_decks=False,
        eval_max_steps=77,
        save_every=0,
        save_eval_checkpoints=False,
        compile=False,
    )
    train_module.train(cfg, partial(JokerZeroFlashInfNet, dynamic_tokens=True))
    assert seen["endless"] is True
    assert seen["max_steps"] == 77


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
        episode_reward = 0.0
        assert bool(batch.action_mask[0, ACT_SWAP_HAND_RIGHT_0])
        batch = env.step(np.array([ACT_SWAP_HAND_RIGHT_0], dtype=np.int64))
        assert float(batch.rewards[0]) == pytest.approx(-0.001)
        episode_reward += float(batch.rewards[0])

        for _ in range(10):
            if bool(batch.terminated[0] or batch.truncated[0]):
                break
            play_mask = batch.action_mask[0, :NUM_SUBSETS]
            assert bool(play_mask.any())
            scores = np.where(play_mask, batch.play_previews[0, :, 0], -1e9)
            batch = env.step(np.array([int(np.argmax(scores))], dtype=np.int64))
            episode_reward += float(batch.rewards[0])
            if bool(batch.action_mask[0, ACT_CASH_OUT]):
                assert episode_reward == pytest.approx(0.099)
                assert float(batch.ep_rounds[0]) == 1.0
                assert float(batch.ep_score[0]) > 0.0
                assert not bool(batch.terminated[0])
                cleared = True
                break
        if cleared:
            break
    assert cleared, "Expected greedy play previews to clear Small Blind 1"
