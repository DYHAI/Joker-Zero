"""From-scratch 300M-step Joker-Zero-Flash curriculum.

All data, PPO, curriculum, evaluation, checkpoint, and warmup settings match Joker-Zero. Only
the model trunk changes from the six-block recurrent Joker-Zero to three single-pass blocks.
"""

from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch

from prnt.Joker_Zero_Flash.model import JokerZeroFlashNet
from prnt.Six_Tranformer_Rep.curriculum import (
    DECISIONS_PER_UPDATE,
    GOLD_BUDGET,
    MICROBATCH_SIZES_BY_TOKEN_BUCKET,
    STAGE_BUDGET,
    STAGE_NAMES,
    TOTAL_BUDGET,
    gold_mixed_stakes,
    stake_mixed_stakes,
)
from prnt.Six_Tranformer_Rep.curriculum import stage_config as six_stage_config
from prnt.train import ALL_BACK_KEYS, TrainConfig, train

FLASH_ARCHITECTURE = "joker_zero_flash_three_layer_lossless_public_context"


def stage_config(stage: int, run_dir: Path, *, seed: int) -> TrainConfig:
    """Return the Joker-Zero stage config with only the trunk reduced to three blocks."""
    base = six_stage_config(stage, run_dir, seed=seed)
    return replace(base, n_layers=3, run_dir=str(run_dir))


def validate_schedule() -> None:
    """Validate Flash boundaries and prove every non-model setting matches Joker-Zero."""
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("Flash expects 40,000 decisions per PPO update")
    if GOLD_BUDGET != 160_000_000:
        raise ValueError("Flash Gold must add exactly 160M decisions")

    for stage, name in enumerate(STAGE_NAMES, start=1):
        expected_step = stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET
        flash = stage_config(stage, Path("."), seed=42 + 1009 * (stage - 1))
        baseline = six_stage_config(stage, Path("."), seed=42 + 1009 * (stage - 1))
        if flash.total_steps != expected_step or expected_step % DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} stage boundary must be {expected_step} decisions")
        if flash.num_envs * flash.rollout_steps != DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} stage must use 40,000 decisions per PPO update")
        if flash.back_keys != ALL_BACK_KEYS or len(flash.back_keys) != 15:
            raise ValueError(f"{name} stage must sample all 15 decks")
        if not flash.eval_all_decks or flash.eval_stake != stage:
            raise ValueError(f"{name} stage must evaluate all decks at its own stake")
        if (flash.n_layers, flash.n_heads, flash.d_ff, flash.d_subset) != (3, 4, 672, 64):
            raise ValueError(f"{name} stage architecture does not match Joker-Zero-Flash")
        if flash.lr_warmup_updates != 20:
            raise ValueError(f"{name} stage must use the shared 20-increment LR warmup")
        if flash.microbatch_sizes_by_token_bucket != MICROBATCH_SIZES_BY_TOKEN_BUCKET:
            raise ValueError(f"{name} stage must inherit the Joker-Zero bucket schedule")
        if flash.boss_practice_prob != 0.0:
            raise ValueError(f"{name} stage must not enable late-ante replay")

        flash_values = asdict(flash)
        baseline_values = asdict(baseline)
        for key in ("n_layers", "run_dir"):
            assert flash_values.pop(key) is not None
            baseline_values.pop(key)
        if flash_values != baseline_values:
            raise ValueError(f"{name} stage differs from Joker-Zero outside n_layers/run_dir")

        expected_stakes = stake_mixed_stakes(stage)
        if flash.stakes != expected_stakes:
            raise ValueError(f"{name} stage has an unexpected stake sampler")
        if stage > 1 and flash.stakes.count(stage) * 10 != len(flash.stakes) * 9:
            raise ValueError(f"{name} stage must sample its own stake exactly 90%")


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


def stage_run_dir(run_dir: Path, stage: int) -> Path:
    return run_dir / "stages" / f"{stage:02d}-{STAGE_NAMES[stage - 1]}"


def curriculum_schedule(run_dir: Path) -> dict[str, Any]:
    """Return the exact machine-readable Flash schedule."""
    return {
        "architecture": FLASH_ARCHITECTURE,
        "model": "Joker-Zero-Flash",
        "from_scratch": True,
        "decisions_per_update": DECISIONS_PER_UPDATE,
        "total_budget": TOTAL_BUDGET,
        "gold_mixed_stakes": list(gold_mixed_stakes()),
        "stake_mixes": {
            name: list(stake_mixed_stakes(stage))
            for stage, name in enumerate(STAGE_NAMES, start=1)
        },
        "stages": [
            asdict(
                stage_config(
                    index,
                    stage_run_dir(run_dir, index),
                    seed=42 + 1009 * (index - 1),
                )
            )
            for index in range(1, 9)
        ],
    }


def run_curriculum(run_dir: Path) -> None:
    """Train Flash stages sequentially from scratch."""
    validate_schedule()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "curriculum_manifest.jsonl"
    latest_path = run_dir / "latest.pt"

    schedule = curriculum_schedule(run_dir)
    schedule_json = json.loads(json.dumps(schedule))
    config_path = run_dir / "curriculum_config.json"
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != schedule_json:
            raise ValueError(
                f"existing Flash curriculum config at {config_path} does not match; "
                "choose a new run directory"
            )
    config_path.write_text(json.dumps(schedule_json, indent=2) + "\n", encoding="utf-8")

    for stage in range(1, 9):
        target_step = stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET
        current_dir = stage_run_dir(run_dir, stage)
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

        cfg = stage_config(stage, current_dir, seed=42 + 1009 * (stage - 1))
        cfg = replace(cfg, resume=str(resume) if resume is not None else None)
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
        metrics = train(
            cfg,
            partial(JokerZeroFlashNet, dynamic_tokens=True),
        )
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
                f"Flash curriculum interrupted at stage {stage}: {reached}/{target_step}"
            )

        if not stage_latest.is_file():
            raise RuntimeError("Flash train() completed without writing latest.pt")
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
        default=Path("runs/Joker-Zero-Flash-v1-20261211"),
    )
    run_curriculum(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
