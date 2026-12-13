"""Tests for the from-scratch Blue/White endless 300M profile."""

from __future__ import annotations

from pathlib import Path

from prnt.Joker_Zero_Flash_Inf.blue_curriculum import (
    BLUE_BACK,
    LR_SCHEDULE,
    STAGE_BUDGETS,
    TOTAL_BUDGET,
    curriculum_schedule,
    legacy_curriculum_schedule,
    stage_config,
    validate_schedule,
)


def test_blue_scratch_schedule_is_white_endless_and_from_zero(tmp_path: Path) -> None:
    validate_schedule()
    assert TOTAL_BUDGET == 2_000_000_000
    assert STAGE_BUDGETS == (
        20_000_000,
        40_000_000,
        60_000_000,
        80_000_000,
        100_000_000,
        120_000_000,
        140_000_000,
        300_000_000,
        500_000_000,
        750_000_000,
        1_000_000_000,
        1_250_000_000,
        1_500_000_000,
        1_750_000_000,
        2_000_000_000,
    )
    for index, budget in enumerate(STAGE_BUDGETS, start=1):
        cfg = stage_config(index, tmp_path / f"stage-{index}", seed=42 + index)
        assert cfg.total_steps == budget
        assert cfg.back_keys == (BLUE_BACK,)
        assert cfg.stakes == (1,)
        assert cfg.endless and cfg.eval_endless
        assert cfg.reward_mode == "endless"
        assert cfg.init_checkpoint is None
        assert cfg.resume is None
        assert cfg.lr_warmup_updates == (20 if index <= 8 else 0)
        assert cfg.save_every == cfg.eval_every == 250
        assert (cfg.lr_muon, cfg.lr_adam) == LR_SCHEDULE[index - 1]


def test_blue_scratch_machine_config_records_dense_reward(tmp_path: Path) -> None:
    schedule = curriculum_schedule(tmp_path / "blue-300m")
    assert schedule["from_scratch"] is True
    assert schedule["stake"] == "white"
    assert schedule["deck"] == BLUE_BACK
    assert schedule["total_budget"] == 2_000_000_000
    assert "score_progress" in schedule["reward"]
    assert "0.25 * clear_reward" in schedule["reward"]["score_progress"]
    assert [stage["total_steps"] for stage in schedule["stages"]][-1] == 2_000_000_000
    assert all(stage["init_checkpoint"] is None for stage in schedule["stages"])
    assert [stage["lr_warmup_updates"] for stage in schedule["stages"]] == [
        20,
        20,
        20,
        20,
        20,
        20,
        20,
        20,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    assert [
        (stage["lr_muon"], stage["lr_adam"]) for stage in schedule["stages"][-7:]
    ] == [
        (1.25e-4, 6.25e-5),
        (1.0e-4, 5.0e-5),
        (7.5e-5, 3.75e-5),
        (6.0e-5, 3.0e-5),
        (5.0e-5, 2.5e-5),
        (4.0e-5, 2.0e-5),
        (3.0e-5, 1.5e-5),
    ]


def test_legacy_1b_curriculum_remains_available_for_safe_migration(tmp_path: Path) -> None:
    schedule = legacy_curriculum_schedule(tmp_path / "blue-2b")
    assert schedule["profile"] == "blue-white-endless-from-scratch-1b"
    assert schedule["total_budget"] == 1_000_000_000
    assert len(schedule["stages"]) == 11
    assert schedule["stages"][-1]["total_steps"] == 1_000_000_000
