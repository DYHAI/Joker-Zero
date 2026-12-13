"""From-scratch 2B White-stake endless training on the Blue deck."""

from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import torch

from prnt.Joker_Zero_Flash_Inf.model import INF_ARCHITECTURE, JokerZeroFlashInfNet
from prnt.Six_Tranformer_Rep.curriculum import (
    DECISIONS_PER_UPDATE,
    MICROBATCH_SIZES_BY_TOKEN_BUCKET,
)
from prnt.train import TrainConfig, train

BLUE_BACK = "b_blue"
PROFILE = "blue-white-endless-from-scratch-2b"
LEGACY_PROFILE = "blue-white-endless-from-scratch-1b"
LEGACY_TOTAL_BUDGET = 1_000_000_000
LEGACY_STAGE_COUNT = 11
STAGE_NAMES = (
    "blue-calibration",
    "blue-foundation",
    "blue-economy",
    "blue-midgame",
    "blue-long",
    "blue-deeper",
    "blue-advanced",
    "blue-deep-specialization",
    "blue-billion-deep-specialization",
    "blue-billion-refinement",
    "blue-billion-final",
    "blue-1b-consolidation",
    "blue-1250m-deep-refinement",
    "blue-1500m-final-refinement",
    "blue-2b-final",
)
STAGE_BUDGETS = (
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
LR_SCHEDULE = (
    (1.0e-3, 5.0e-4),
    (5.0e-4, 2.5e-4),
    (3.0e-4, 1.5e-4),
    (2.5e-4, 1.25e-4),
    (2.5e-4, 1.25e-4),
    (1.25e-4, 6.25e-5),
    (1.25e-4, 6.25e-5),
    (1.25e-4, 6.25e-5),
    (1.25e-4, 6.25e-5),
    (1.0e-4, 5.0e-5),
    (7.5e-5, 3.75e-5),
    (6.0e-5, 3.0e-5),
    (5.0e-5, 2.5e-5),
    (4.0e-5, 2.0e-5),
    (3.0e-5, 1.5e-5),
)
EPISODE_LIMITS = (
    5_000,
    6_000,
    7_000,
    8_000,
    9_000,
    10_000,
    11_000,
    12_000,
    12_000,
    12_000,
    12_000,
    12_000,
    12_000,
    12_000,
    12_000,
)
TOTAL_BUDGET = STAGE_BUDGETS[-1]
NO_WARMUP_START_STAGE = 9


def stage_config(stage: int, run_dir: Path, *, seed: int) -> TrainConfig:
    """Build one from-scratch Blue-deck White endless stage."""
    if not 1 <= stage <= len(STAGE_NAMES):
        raise ValueError(f"stage must be in 1..{len(STAGE_NAMES)}")
    lr_muon, lr_adam = LR_SCHEDULE[stage - 1]
    episode_limit = EPISODE_LIMITS[stage - 1]
    return TrainConfig(
        num_envs=160,
        num_threads=16,
        rollout_steps=250,
        back_keys=(BLUE_BACK,),
        stakes=(1,),
        total_steps=STAGE_BUDGETS[stage - 1],
        max_steps_per_ep=episode_limit,
        minibatch_size=8192,
        microbatch_size=896,
        microbatch_sizes_by_token_bucket=MICROBATCH_SIZES_BY_TOKEN_BUCKET,
        ppo_epochs=2,
        d_model=256,
        n_layers=3,
        n_heads=4,
        d_ff=672,
        d_subset=64,
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
        clip_eps=0.2,
        target_kl=0.02,
        vf_coef=1.0,
        ent_coef_tac=(
            0.0025,
            0.0024,
            0.0023,
            0.0022,
            0.0021,
            0.0020,
            0.0019,
            0.0018,
            0.0018,
            0.0016,
            0.0015,
            0.0014,
            0.0013,
            0.0012,
            0.0010,
        )[stage - 1],
        ent_coef_mac=(
            0.0035,
            0.0034,
            0.0032,
            0.0030,
            0.0028,
            0.0027,
            0.0026,
            0.0025,
            0.0025,
            0.0023,
            0.0022,
            0.0021,
            0.0020,
            0.0019,
            0.0017,
        )[stage - 1],
        max_grad_norm=1.0,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        lr_warmup_updates=20 if stage < NO_WARMUP_START_STAGE else 0,
        ema_decay=0.995,
        run_dir=str(run_dir),
        log_every=1,
        eval_every=250,
        eval_seeds=32,
        eval_batch_envs=32,
        eval_stake=1,
        eval_all_decks=False,
        eval_endless=True,
        eval_max_steps=episode_limit + 1_000,
        save_every=250,
        save_eval_checkpoints=True,
        compile=True,
        reward_mode="endless",
        endless=True,
        boss_practice_prob=0.0,
        boss_practice_min_ante=5,
        lr_plateau_patience=0,
        lr_min_scale=0.25,
        seed=seed,
    )


def validate_schedule() -> None:
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("Blue scratch training expects 40,000 decisions per PPO update")
    if TOTAL_BUDGET != 2_000_000_000:
        raise ValueError("Blue scratch training must total exactly 2B decisions")
    for index, name in enumerate(STAGE_NAMES, start=1):
        cfg = stage_config(index, Path("."), seed=42 + 1009 * (index - 1))
        if cfg.total_steps != STAGE_BUDGETS[index - 1]:
            raise ValueError(f"{name} has an unexpected cumulative budget")
        if cfg.back_keys != (BLUE_BACK,):
            raise ValueError(f"{name} must train the Blue deck only")
        if cfg.stakes != (1,):
            raise ValueError(f"{name} must train White stake only")
        if not cfg.endless or not cfg.eval_endless or cfg.reward_mode != "endless":
            raise ValueError(f"{name} must train and evaluate in endless mode")
        if cfg.init_checkpoint is not None or cfg.resume is not None:
            raise ValueError(f"{name} preset must start without inherited weights")
        if cfg.num_envs * cfg.rollout_steps != DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} must use 40,000 decisions per update")
        expected_warmup = 20 if index < NO_WARMUP_START_STAGE else 0
        if cfg.lr_warmup_updates != expected_warmup:
            raise ValueError(
                f"{name} must use {expected_warmup}-increment LR warmup"
            )
        if cfg.save_every != 250 or cfg.eval_every != 250:
            raise ValueError(f"{name} must save and evaluate every 10M decisions")
        if cfg.boss_practice_prob != 0.0:
            raise ValueError(f"{name} must disable Boss Practice")
        if cfg.microbatch_sizes_by_token_bucket != MICROBATCH_SIZES_BY_TOKEN_BUCKET:
            raise ValueError(f"{name} must inherit Flash dynamic-token microbatches")


def blue_stage_dir(run_dir: Path, stage: int) -> Path:
    return run_dir / "stages" / f"{stage:02d}-{STAGE_NAMES[stage - 1]}"


def curriculum_schedule(run_dir: Path) -> dict[str, Any]:
    return {
        "architecture": INF_ARCHITECTURE,
        "model": "Joker-Zero-Flash-Inf",
        "profile": PROFILE,
        "from_scratch": True,
        "stake": "white",
        "deck": BLUE_BACK,
        "endless_after_ante8": True,
        "decisions_per_update": DECISIONS_PER_UPDATE,
        "total_budget": TOTAL_BUDGET,
        "reward": {
            "mode": "endless",
            "blind_clear": "0.08 * sqrt(ante), multiplied by 1.5 on Boss Blinds",
            "score_progress": (
                "0.25 * clear_reward * delta(sqrt(clamp(chips/target, 0, 1)))"
            ),
            "terminal_failure": -0.10,
            "free_move_friction": -0.001,
        },
        "stages": [
            asdict(
                stage_config(
                    index,
                    blue_stage_dir(run_dir, index),
                    seed=42 + 1009 * (index - 1),
                )
            )
            for index in range(1, len(STAGE_NAMES) + 1)
        ],
    }


def legacy_curriculum_schedule(run_dir: Path) -> dict[str, Any]:
    """Reconstruct the exact pre-extension 1B schedule for safe migration."""
    schedule = curriculum_schedule(run_dir)
    schedule["profile"] = LEGACY_PROFILE
    schedule["total_budget"] = LEGACY_TOTAL_BUDGET
    schedule["stages"] = schedule["stages"][:LEGACY_STAGE_COUNT]
    return schedule


def _checkpoint_step(path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint.get("global_step", 0))


def _copy_checkpoint(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def _append_event(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_curriculum(run_dir: Path) -> None:
    """Train Blue/White endless from random initialization through 2B decisions."""
    validate_schedule()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "curriculum_manifest.jsonl"
    latest_path = run_dir / "latest.pt"

    schedule = curriculum_schedule(run_dir)
    schedule_json = json.loads(json.dumps(schedule))
    config_path = run_dir / "curriculum_config.json"
    migrated_from_1b = False
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != schedule_json:
            legacy = legacy_curriculum_schedule(run_dir)
            if existing != json.loads(json.dumps(legacy)):
                raise ValueError(
                    f"existing Blue curriculum config at {config_path} does not match"
                )
            legacy_path = run_dir / "curriculum_config_1b.json"
            if not legacy_path.is_file():
                _write_json_atomic(legacy_path, existing)
            migrated_from_1b = True
    _write_json_atomic(config_path, schedule_json)
    if migrated_from_1b:
        _append_event(
            manifest_path,
            {
                "event": "curriculum_budget_extended",
                "from_budget": LEGACY_TOTAL_BUDGET,
                "to_budget": TOTAL_BUDGET,
                "legacy_config": str(run_dir / "curriculum_config_1b.json"),
            },
        )

    for stage in range(1, len(STAGE_NAMES) + 1):
        target_step = STAGE_BUDGETS[stage - 1]
        current_dir = blue_stage_dir(run_dir, stage)
        current_dir.mkdir(parents=True, exist_ok=True)
        stage_latest = current_dir / "latest.pt"
        completed = checkpoint_dir / f"{stage:02d}-step-{target_step:012d}.pt"
        if completed.is_file():
            latest_path = completed
            continue

        resume = (
            stage_latest
            if stage_latest.is_file()
            else latest_path
            if latest_path.is_file()
            else None
        )
        if resume is not None and _checkpoint_step(resume) >= target_step:
            _copy_checkpoint(resume, completed)
            _append_event(
                manifest_path,
                {"event": "stage_recovered", "stage": stage, "checkpoint": str(completed)},
            )
            latest_path = completed
            continue

        cfg = stage_config(
            stage,
            current_dir,
            seed=42 + 1009 * (stage - 1),
        )
        if resume is not None:
            cfg.resume = str(resume)
        _append_event(
            manifest_path,
            {
                "event": "stage_start",
                "stage": stage,
                "target_step": target_step,
                "resume": cfg.resume,
                "train_config": asdict(cfg),
            },
        )
        metrics = train(cfg, partial(JokerZeroFlashInfNet, dynamic_tokens=True))
        reached = int(metrics.get("step", 0))
        if reached < target_step:
            _append_event(
                manifest_path,
                {
                    "event": "stage_interrupted",
                    "stage": stage,
                    "step": reached,
                    "target_step": target_step,
                },
            )
            raise RuntimeError(
                f"Blue curriculum interrupted at stage {stage}: {reached}/{target_step}"
            )
        if not stage_latest.is_file():
            raise RuntimeError("Blue train() completed without latest.pt")
        _copy_checkpoint(stage_latest, completed)
        _copy_checkpoint(stage_latest, checkpoint_dir / "latest.pt")
        _copy_checkpoint(stage_latest, run_dir / "latest.pt")
        best = current_dir / "best.pt"
        if best.is_file():
            _copy_checkpoint(best, checkpoint_dir / f"{stage:02d}-best.pt")
        _append_event(
            manifest_path,
            {"event": "stage_complete", "stage": stage, "checkpoint": str(completed)},
        )
        latest_path = completed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/Joker-Zero-Flash-Inf-Blue-Scratch-300M-20261212"),
    )
    run_curriculum(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
