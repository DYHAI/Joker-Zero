"""1B Golden-stake Blue endless continuation with 20% easier-stake replay."""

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
PROFILE = "blue-golden-endless-continuation-1b"
GOLD_STAKE = 8
LOWER_STAKES = (1, 2, 3, 4, 5, 6, 7)

# 28 Gold entries + one entry for each White..Orange stake:
# P(Gold) = 28/35 = 80%; P(each lower stake) = 1/35; P(lower total) = 20%.
GOLDEN_STAKE_TABLE = tuple(
    value
    for lower_stake in LOWER_STAKES
    for value in (GOLD_STAKE, GOLD_STAKE, GOLD_STAKE, GOLD_STAKE, lower_stake)
)

BUDGET_DECISIONS = 1_000_000_000
STAGE_NAMES = (
    "golden-adaptation",
    "golden-refinement",
    "golden-deep-refinement",
    "golden-final",
)
STAGE_BUDGETS = (
    250_000_000,
    500_000_000,
    750_000_000,
    1_000_000_000,
)
LR_SCHEDULE = (
    (1.0e-4, 5.0e-5),
    (7.5e-5, 3.75e-5),
    (5.0e-5, 2.5e-5),
    (3.0e-5, 1.5e-5),
)
ENTROPY_TAC = (0.0018, 0.0015, 0.0012, 0.0010)
ENTROPY_MAC = (0.0027, 0.0023, 0.0019, 0.0017)
TRAIN_STEPS_PER_EPISODE = 12_000
NO_WARMUP_START_STAGE = 2


def stage_config(
    stage: int,
    run_dir: Path,
    *,
    start_step: int,
    seed: int,
) -> TrainConfig:
    """Build one Golden continuation stage with absolute training-step targets."""
    if not 1 <= stage <= len(STAGE_NAMES):
        raise ValueError(f"stage must be in 1..{len(STAGE_NAMES)}")
    if start_step <= 0 or start_step % DECISIONS_PER_UPDATE != 0:
        raise ValueError("start_step must be a positive multiple of 40,000")
    lr_muon, lr_adam = LR_SCHEDULE[stage - 1]
    return TrainConfig(
        num_envs=160,
        num_threads=16,
        rollout_steps=250,
        back_keys=(BLUE_BACK,),
        stakes=GOLDEN_STAKE_TABLE,
        total_steps=start_step + STAGE_BUDGETS[stage - 1],
        max_steps_per_ep=TRAIN_STEPS_PER_EPISODE,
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
        ent_coef_tac=ENTROPY_TAC[stage - 1],
        ent_coef_mac=ENTROPY_MAC[stage - 1],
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
        eval_stake=GOLD_STAKE,
        eval_all_decks=False,
        eval_endless=True,
        eval_max_steps=TRAIN_STEPS_PER_EPISODE + 1_000,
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


def validate_schedule(start_step: int) -> None:
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("Golden continuation expects 40,000 decisions per PPO update")
    if BUDGET_DECISIONS != 1_000_000_000:
        raise ValueError("Golden continuation budget must total exactly 1B decisions")
    if len(GOLDEN_STAKE_TABLE) != 35:
        raise ValueError("Golden stake table must contain exactly 35 entries")
    if GOLDEN_STAKE_TABLE.count(GOLD_STAKE) != 28:
        raise ValueError("Golden stake probability must be exactly 80%")
    for stake in LOWER_STAKES:
        if GOLDEN_STAKE_TABLE.count(stake) != 1:
            raise ValueError("Each White..Orange stake must have probability 1/35")

    for index, name in enumerate(STAGE_NAMES, start=1):
        cfg = stage_config(index, Path("."), start_step=start_step, seed=42 + index)
        if cfg.total_steps != start_step + STAGE_BUDGETS[index - 1]:
            raise ValueError(f"{name} has an unexpected continuation budget")
        if cfg.back_keys != (BLUE_BACK,):
            raise ValueError(f"{name} must continue training the Blue deck only")
        if cfg.stakes != GOLDEN_STAKE_TABLE or cfg.eval_stake != GOLD_STAKE:
            raise ValueError(f"{name} must use 80% Gold and evaluate on Gold")
        if not cfg.endless or not cfg.eval_endless or cfg.reward_mode != "endless":
            raise ValueError(f"{name} must train and evaluate in endless mode")
        if cfg.num_envs * cfg.rollout_steps != DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} must use 40,000 decisions per update")
        if cfg.lr_warmup_updates != (20 if index < NO_WARMUP_START_STAGE else 0):
            raise ValueError(f"{name} has an unexpected warmup schedule")
        if cfg.save_every != 250 or cfg.eval_every != 250:
            raise ValueError(f"{name} must save and evaluate every 10M decisions")
        if cfg.boss_practice_prob != 0.0:
            raise ValueError(f"{name} must disable Boss Practice")
        if cfg.microbatch_sizes_by_token_bucket != MICROBATCH_SIZES_BY_TOKEN_BUCKET:
            raise ValueError(f"{name} must preserve Flash dynamic-token microbatches")


def golden_stage_dir(run_dir: Path, stage: int) -> Path:
    return run_dir / "stages" / f"{stage:02d}-{STAGE_NAMES[stage - 1]}"


def curriculum_schedule(
    run_dir: Path,
    *,
    init_checkpoint: Path,
    start_step: int,
) -> dict[str, Any]:
    return {
        "architecture": INF_ARCHITECTURE,
        "model": "Joker-Zero-Flash-Inf",
        "profile": PROFILE,
        "init_checkpoint": str(init_checkpoint.resolve()),
        "start_step": start_step,
        "budget_decisions": BUDGET_DECISIONS,
        "progress_start_step": start_step,
        "progress_target_step": start_step + BUDGET_DECISIONS,
        "total_budget": BUDGET_DECISIONS,
        "stake": "gold-80-lower-20",
        "gold_stake": GOLD_STAKE,
        "gold_probability": 0.8,
        "lower_stakes": list(LOWER_STAKES),
        "lower_total_probability": 0.2,
        "lower_each_probability": 1.0 / 35.0,
        "stake_table": list(GOLDEN_STAKE_TABLE),
        "deck": BLUE_BACK,
        "endless_after_ante8": True,
        "decisions_per_update": DECISIONS_PER_UPDATE,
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
                    golden_stage_dir(run_dir, index),
                    start_step=start_step,
                    seed=42 + 1009 * (index - 1),
                )
            )
            for index in range(1, len(STAGE_NAMES) + 1)
        ],
    }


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


def run_curriculum(
    run_dir: Path,
    *,
    init_checkpoint: Path,
) -> None:
    """Continue the current policy for 1B Golden-mix decisions in a new run."""
    init_checkpoint = init_checkpoint.resolve()
    if not init_checkpoint.is_file():
        raise FileNotFoundError(f"continuation checkpoint not found: {init_checkpoint}")
    start_step = _checkpoint_step(init_checkpoint)
    validate_schedule(start_step)

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "curriculum_manifest.jsonl"
    latest_path = run_dir / "latest.pt"

    schedule = curriculum_schedule(
        run_dir,
        init_checkpoint=init_checkpoint,
        start_step=start_step,
    )
    schedule_json = json.loads(json.dumps(schedule))
    config_path = run_dir / "curriculum_config.json"
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != schedule_json:
            raise ValueError(
                f"existing Golden curriculum config at {config_path} does not match; "
                "choose a new run directory"
            )
    _write_json_atomic(config_path, schedule_json)

    for stage in range(1, len(STAGE_NAMES) + 1):
        target_step = start_step + STAGE_BUDGETS[stage - 1]
        current_dir = golden_stage_dir(run_dir, stage)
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
            else init_checkpoint
            if stage == 1
            else None
        )
        if resume is None:
            raise RuntimeError(f"no resume checkpoint available for Golden stage {stage}")
        if _checkpoint_step(resume) >= target_step:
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
            start_step=start_step,
            seed=42 + 1009 * (stage - 1),
        )
        cfg.resume = str(resume)
        _append_event(
            manifest_path,
            {
                "event": "stage_start",
                "stage": stage,
                "target_step": target_step,
                "continuation_budget_step": STAGE_BUDGETS[stage - 1],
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
                    "continuation_budget_step": reached - start_step,
                },
            )
            raise RuntimeError(
                f"Golden curriculum interrupted at stage {stage}: "
                f"{reached}/{target_step} absolute ({reached - start_step}/"
                f"{BUDGET_DECISIONS} continuation)"
            )
        if not stage_latest.is_file():
            raise RuntimeError("Golden train() completed without latest.pt")
        _copy_checkpoint(stage_latest, completed)
        _copy_checkpoint(stage_latest, checkpoint_dir / "latest.pt")
        _copy_checkpoint(stage_latest, run_dir / "latest.pt")
        best = current_dir / "best.pt"
        if best.is_file():
            _copy_checkpoint(best, checkpoint_dir / f"{stage:02d}-best.pt")
        _append_event(
            manifest_path,
            {
                "event": "stage_complete",
                "stage": stage,
                "checkpoint": str(completed),
                "continuation_budget_step": STAGE_BUDGETS[stage - 1],
            },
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
        default=Path("runs/Joker-Zero-Flash-Inf-Blue-Golden-1B-20261217"),
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    run_curriculum(args.run_dir, init_checkpoint=args.init_checkpoint)


if __name__ == "__main__":
    main()
