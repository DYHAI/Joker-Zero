"""Four-stage White-stake endless curriculum for Joker-Zero-Flash-Inf.

The network, observation contract, action head, dynamic-token batching, and 15-deck mixture are
unchanged from Joker-Zero-Flash. This variant changes only the training distribution, horizon,
and reward: every episode stays on White stake and continues past Ante 8 until Game Over or the
configured decision limit.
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

from prnt.Joker_Zero_Flash_Inf.model import (
    INF_ARCHITECTURE,
    INF_RELEASE_VERSION,
    JokerZeroFlashInfNet,
)
from prnt.Six_Tranformer_Rep.curriculum import (
    DECISIONS_PER_UPDATE,
    MICROBATCH_SIZES_BY_TOKEN_BUCKET,
)
from prnt.train import ALL_BACK_KEYS, TrainConfig, train

STAGE_NAMES = (
    "white-endless-calibration",
    "white-endless-mid",
    "white-endless-long",
    "white-endless-deep",
)
STAGE_BUDGETS = (20_000_000, 60_000_000, 120_000_000, 200_000_000)
TOTAL_BUDGET = STAGE_BUDGETS[-1]
LR_SCHEDULE = (
    (5.0e-4, 2.5e-4),
    (3.0e-4, 1.5e-4),
    (2.0e-4, 1.0e-4),
    (1.25e-4, 6.25e-5),
)


def stage_config(
    stage: int,
    run_dir: Path,
    *,
    seed: int,
    init_checkpoint: Path | None = None,
) -> TrainConfig:
    """Build one White-only endless stage."""
    if not 1 <= stage <= len(STAGE_NAMES):
        raise ValueError(f"stage must be in 1..{len(STAGE_NAMES)}")
    lr_muon, lr_adam = LR_SCHEDULE[stage - 1]
    return TrainConfig(
        num_envs=160,
        num_threads=16,
        rollout_steps=250,
        back_keys=ALL_BACK_KEYS,
        stakes=(1,),
        total_steps=STAGE_BUDGETS[stage - 1],
        max_steps_per_ep=(5_000, 8_000, 10_000, 12_000)[stage - 1],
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
        ent_coef_tac=(0.0025, 0.0022, 0.0020, 0.0018)[stage - 1],
        ent_coef_mac=(0.0035, 0.0032, 0.0028, 0.0025)[stage - 1],
        max_grad_norm=1.0,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        lr_warmup_updates=20,
        ema_decay=0.995,
        run_dir=str(run_dir),
        log_every=1,
        eval_every=250,
        eval_seeds=16,
        eval_batch_envs=32,
        eval_stake=1,
        eval_all_decks=True,
        eval_endless=True,
        eval_max_steps=(6_000, 8_000, 10_000, 12_000)[stage - 1],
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
        init_checkpoint=str(init_checkpoint) if init_checkpoint is not None else None,
    )


def validate_schedule() -> None:
    """Fail fast if the endless variant drifts from the Flash representation contract."""
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("Joker-Zero-Flash-Inf expects 40,000 decisions per PPO update")
    if TOTAL_BUDGET != 200_000_000:
        raise ValueError("Joker-Zero-Flash-Inf continuation budget must remain 200M decisions")
    for index, name in enumerate(STAGE_NAMES, start=1):
        cfg = stage_config(index, Path("."), seed=42 + 1009 * (index - 1))
        if cfg.total_steps != STAGE_BUDGETS[index - 1]:
            raise ValueError(f"{name} has an unexpected cumulative step boundary")
        if cfg.num_envs * cfg.rollout_steps != DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} must use exactly 40,000 decisions per PPO update")
        if cfg.back_keys != ALL_BACK_KEYS or len(cfg.back_keys) != 15:
            raise ValueError(f"{name} must sample all 15 decks")
        if cfg.stakes != (1,):
            raise ValueError(f"{name} must use White stake only")
        if not cfg.endless or not cfg.eval_endless or cfg.reward_mode != "endless":
            raise ValueError(f"{name} must train and evaluate in endless mode")
        if cfg.boss_practice_prob != 0.0:
            raise ValueError(f"{name} must not enable Boss Practice")
        if (cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.d_subset) != (3, 4, 672, 64):
            raise ValueError(f"{name} architecture does not match Joker-Zero-Flash")
        if cfg.lr_warmup_updates != 20:
            raise ValueError(f"{name} must warm up linearly over 20 PPO updates")
        if cfg.microbatch_sizes_by_token_bucket != MICROBATCH_SIZES_BY_TOKEN_BUCKET:
            raise ValueError(f"{name} must inherit the Flash dynamic-token microbatches")
        if cfg.save_every != 250:
            raise ValueError(f"{name} must save every 250 updates / 10M decisions")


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


def curriculum_schedule(
    run_dir: Path,
    *,
    init_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Return the exact machine-readable two-stage schedule."""
    return {
        "architecture": INF_ARCHITECTURE,
        "model": "Joker-Zero-Flash-Inf",
        "release_version": INF_RELEASE_VERSION,
        "stake": "white",
        "endless_after_ante8": True,
        "decks": list(ALL_BACK_KEYS),
        "decisions_per_update": DECISIONS_PER_UPDATE,
        "total_budget": TOTAL_BUDGET,
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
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
                    stage_run_dir(run_dir, index),
                    seed=42 + 1009 * (index - 1),
                    init_checkpoint=init_checkpoint if index == 1 else None,
                )
            )
            for index in range(1, len(STAGE_NAMES) + 1)
        ],
    }


def run_curriculum(
    run_dir: Path,
    *,
    init_checkpoint: Path | None = None,
) -> None:
    """Train White-stake endless bootstrap, then the long-horizon deep stage."""
    validate_schedule()
    if init_checkpoint is not None and not init_checkpoint.is_file():
        raise FileNotFoundError(f"warm-start checkpoint not found: {init_checkpoint}")

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "curriculum_manifest.jsonl"
    latest_path = run_dir / "latest.pt"

    schedule = curriculum_schedule(run_dir, init_checkpoint=init_checkpoint)
    schedule_json = json.loads(json.dumps(schedule))
    config_path = run_dir / "curriculum_config.json"
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != schedule_json:
            raise ValueError(
                f"existing Inf curriculum config at {config_path} does not match; "
                "choose a new run directory"
            )
    config_path.write_text(json.dumps(schedule_json, indent=2) + "\n", encoding="utf-8")

    for stage in range(1, len(STAGE_NAMES) + 1):
        target_step = STAGE_BUDGETS[stage - 1]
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

        cfg = stage_config(
            stage,
            current_dir,
            seed=42 + 1009 * (stage - 1),
            init_checkpoint=init_checkpoint if stage == 1 and resume is None else None,
        )
        cfg = replace(cfg, resume=str(resume) if resume is not None else None)
        _append_event(
            manifest_path,
            {
                "event": "stage_start",
                "stage": stage,
                "target_step": target_step,
                "resume": cfg.resume,
                "init_checkpoint": cfg.init_checkpoint,
                "train_config": asdict(cfg),
            },
        )
        metrics = train(
            cfg,
            partial(JokerZeroFlashInfNet, dynamic_tokens=True),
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
                f"Joker-Zero-Flash-Inf interrupted at stage {stage}: "
                f"{reached}/{target_step}"
            )

        if not stage_latest.is_file():
            raise RuntimeError("Joker-Zero-Flash-Inf train() completed without latest.pt")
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
        default=Path("runs/Joker-Zero-Flash-Inf-200M-20261212"),
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional Joker-Zero-Flash checkpoint for policy/EMA warm start.",
    )
    args = parser.parse_args()
    run_curriculum(args.run_dir, init_checkpoint=args.init_checkpoint)


if __name__ == "__main__":
    main()
