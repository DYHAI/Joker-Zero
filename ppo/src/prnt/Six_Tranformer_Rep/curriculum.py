"""From-scratch 300M-step v11 shared-entity-pool PPO curriculum."""

from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import torch

from prnt.env import TOKEN_LENGTH_BUCKETS
from prnt.Six_Tranformer_Rep.model import SixTransformerRepNet
from prnt.train import ALL_BACK_KEYS, TrainConfig, train

DECISIONS_PER_UPDATE = 160 * 250
STAGE_BUDGET = 20_000_000
TOTAL_BUDGET = 300_000_000
GOLD_BUDGET = TOTAL_BUDGET - 7 * STAGE_BUDGET
STAGE_NAMES = ("white", "red", "green", "black", "blue", "purple", "orange", "gold")
MICROBATCH_SIZES_BY_TOKEN_BUCKET = (
    896,  # 12
    896,  # 16
    896,  # 24
    896,  # 32
    896,  # 48
    768,  # 64
    640,  # 80
    512,  # 96
    512,  # 116
    448,  # 128
    256,  # 160
    160,  # 192
    112,  # 224
    80,  # 256
)
PRNT_LR_SCHEDULE = (
    (1.0e-3, 5.0e-4),
    (5.0e-4, 2.5e-4),
    (3.0e-4, 1.5e-4),
    (2.5e-4, 1.25e-4),
    (2.5e-4, 1.25e-4),
    (1.25e-4, 6.25e-5),
    (1.25e-4, 6.25e-5),
    (1.25e-4, 6.25e-5),
)


def stake_mixed_stakes(stage: int) -> tuple[int, ...]:
    """Sample 90% at the current stake and 10% uniformly across all easier stakes."""
    if not 1 <= stage <= 8:
        raise ValueError("stage must be in 1..8")
    if stage == 1:
        return (1,)
    easier = tuple(range(1, stage))
    return easier + (stage,) * (9 * len(easier))


def gold_mixed_stakes() -> tuple[int, ...]:
    """Backward-compatible Gold sampler alias."""
    return stake_mixed_stakes(8)


def validate_schedule() -> None:
    """Fail before creating a run directory when the curriculum preset drifts."""
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("the curriculum expects 40,000 decisions per PPO update")
    if GOLD_BUDGET != 160_000_000:
        raise ValueError("Gold must add exactly 160M decisions after the first seven stakes")

    for stage, name in enumerate(STAGE_NAMES, start=1):
        expected_step = stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET
        cfg = stage_config(stage, Path("."), seed=42 + 1009 * (stage - 1))
        if cfg.total_steps != expected_step or expected_step % DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} stage boundary must be {expected_step} decisions")
        if cfg.num_envs * cfg.rollout_steps != DECISIONS_PER_UPDATE:
            raise ValueError(f"{name} stage does not use one 40,000-decision PPO update")
        if cfg.back_keys != ALL_BACK_KEYS or len(cfg.back_keys) != 15:
            raise ValueError(f"{name} stage must sample all 15 decks")
        if not cfg.eval_all_decks or cfg.eval_stake != stage:
            raise ValueError(f"{name} stage must evaluate all decks at its own stake")
        if (cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.d_subset) != (6, 4, 672, 64):
            raise ValueError(f"{name} stage architecture does not match Six_Tranformer_Rep")
        if len(cfg.microbatch_sizes_by_token_bucket) != len(TOKEN_LENGTH_BUCKETS):
            raise ValueError(f"{name} stage must define one microbatch size per token bucket")
        if cfg.microbatch_sizes_by_token_bucket != MICROBATCH_SIZES_BY_TOKEN_BUCKET:
            raise ValueError(f"{name} stage has unexpected per-bucket microbatch sizes")
        if cfg.boss_practice_prob != 0.0:
            raise ValueError(f"{name} stage must not enable late-ante replay")

        expected_stakes = stake_mixed_stakes(stage)
        if stage > 1 and cfg.stakes.count(stage) * 10 != len(cfg.stakes) * 9:
            raise ValueError(f"{name} stage must sample its own stake exactly 90%")
        if any(expected_stakes.count(stake) != 1 for stake in range(1, stage)):
            raise ValueError(f"{name} stage must replay every easier stake equally")
        if cfg.stakes != expected_stakes:
            raise ValueError(f"{name} stage has an unexpected stake sampler")


def stage_config(stage: int, run_dir: Path, *, seed: int) -> TrainConfig:
    """Build a stage whose target is from zero so the new branch cannot load old weights."""
    if not 1 <= stage <= 8:
        raise ValueError("stage must be in 1..8")
    lr_muon, lr_adam = PRNT_LR_SCHEDULE[stage - 1]
    ent_tac = (0.0030, 0.0030, 0.0028, 0.0026, 0.0024, 0.0022, 0.0020, 0.0018)[stage - 1]
    ent_mac = (0.0040, 0.0040, 0.0038, 0.0036, 0.0034, 0.0032, 0.0030, 0.0025)[stage - 1]
    target_kl = 0.025 if stage <= 4 else 0.0225 if stage <= 6 else 0.020
    target_step = stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET
    is_gold = stage == 8
    return TrainConfig(
        num_envs=160,
        num_threads=16,
        rollout_steps=250,
        back_keys=ALL_BACK_KEYS,
        stakes=stake_mixed_stakes(stage),
        total_steps=target_step,
        minibatch_size=8192,
        # Per-bucket microbatches above are measured on the 16 GiB target GPU; 256-token
        # tail buckets use much smaller slices while 12-48 token buckets keep 896.
        microbatch_size=896,
        microbatch_sizes_by_token_bucket=MICROBATCH_SIZES_BY_TOKEN_BUCKET,
        ppo_epochs=2,
        d_model=256,
        n_layers=6,
        n_heads=4,
        d_ff=672,
        d_subset=64,
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
        clip_eps=0.2,
        target_kl=target_kl,
        vf_coef=1.0,
        ent_coef_tac=ent_tac,
        ent_coef_mac=ent_mac,
        max_grad_norm=1.0,
        lr_muon=lr_muon,
        lr_adam=lr_adam,
        # Every stage begins with a zero-LR update, then rises linearly to its target LR over
        # twenty nominal warmup increments (0, 5%, ..., 95%, then 100%). At 40K decisions per
        # PPO update this spends 800K decisions warming up before the first full-rate update.
        lr_warmup_updates=20,
        ema_decay=0.995,
        run_dir=str(run_dir),
        log_every=1,
        eval_every=250 if is_gold else 50,
        eval_seeds=32,
        eval_batch_envs=64,
        eval_stake=stage,
        eval_all_decks=True,
        save_every=250 if is_gold else 50,
        save_eval_checkpoints=is_gold,
        compile=True,
        boss_practice_prob=0.0,
        boss_practice_min_ante=5,
        lr_plateau_patience=0,
        lr_min_scale=0.25,
        seed=seed,
    )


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
    """Return the exact machine-readable configuration applied to every stage."""
    return {
        "architecture": "six_transformer_rep_lossless_public_context_fixed_loop",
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
    """Train stages sequentially, resuming only checkpoints created by this new run."""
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
                f"existing curriculum config at {config_path} does not match v11; "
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
        cfg.resume = str(resume) if resume is not None else None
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
            partial(SixTransformerRepNet, dynamic_tokens=True),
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
            raise RuntimeError(f"curriculum interrupted at stage {stage}: {reached}/{target_step}")

        if not stage_latest.is_file():
            raise RuntimeError("train() completed without writing latest.pt")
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
        default=Path("runs/Six_Tranformer_Rep-v11-shared-20261211"),
    )
    run_curriculum(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
