"""Tests for the 1B Golden-mix Blue endless continuation."""

from __future__ import annotations

from pathlib import Path

from prnt.Joker_Zero_Flash_Inf.golden_curriculum import (
    BLUE_BACK,
    BUDGET_DECISIONS,
    GOLD_STAKE,
    GOLDEN_STAKE_TABLE,
    LOWER_STAKES,
    LR_SCHEDULE,
    STAGE_BUDGETS,
    curriculum_schedule,
    stage_config,
    validate_schedule,
)


def test_golden_stake_table_is_exact_80_20_mix() -> None:
    assert len(GOLDEN_STAKE_TABLE) == 35
    assert GOLDEN_STAKE_TABLE.count(GOLD_STAKE) == 28
    assert sum(GOLDEN_STAKE_TABLE.count(stake) for stake in LOWER_STAKES) == 7
    assert all(GOLDEN_STAKE_TABLE.count(stake) == 1 for stake in LOWER_STAKES)


def test_golden_continuation_schedule_preserves_blue_endless_model(tmp_path: Path) -> None:
    start_step = 1_480_000_000
    validate_schedule(start_step)
    assert BUDGET_DECISIONS == 1_000_000_000
    for index, stage_budget in enumerate(STAGE_BUDGETS, start=1):
        cfg = stage_config(
            index,
            tmp_path / f"stage-{index}",
            start_step=start_step,
            seed=42 + index,
        )
        assert cfg.total_steps == start_step + stage_budget
        assert cfg.back_keys == (BLUE_BACK,)
        assert cfg.stakes == GOLDEN_STAKE_TABLE
        assert cfg.eval_stake == GOLD_STAKE
        assert cfg.endless and cfg.eval_endless
        assert cfg.reward_mode == "endless"
        assert cfg.boss_practice_prob == 0.0
        assert cfg.lr_warmup_updates == (20 if index == 1 else 0)
        assert (cfg.lr_muon, cfg.lr_adam) == LR_SCHEDULE[index - 1]


def test_golden_machine_config_tracks_additional_budget_origin(tmp_path: Path) -> None:
    start_step = 1_480_000_000
    init_checkpoint = tmp_path / "source-latest.pt"
    schedule = curriculum_schedule(
        tmp_path / "golden",
        init_checkpoint=init_checkpoint,
        start_step=start_step,
    )
    assert schedule["budget_decisions"] == 1_000_000_000
    assert schedule["progress_start_step"] == start_step
    assert schedule["progress_target_step"] == start_step + 1_000_000_000
    assert schedule["total_budget"] == 1_000_000_000
    assert schedule["gold_probability"] == 0.8
    assert schedule["lower_total_probability"] == 0.2
    assert schedule["stages"][-1]["total_steps"] == start_step + 1_000_000_000
