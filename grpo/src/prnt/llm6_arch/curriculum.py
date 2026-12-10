"""300M-step PPO curriculum for the six-layer LLM-style Entity Transformer."""

from __future__ import annotations

import gc
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from prnt.llm6_arch.model import LLMStableLoopNet
from prnt.train import ALL_BACK_KEYS, TrainConfig, train

DECISIONS_PER_UPDATE = 160 * 250
STAGE_BUDGET = 10_000_000
TOTAL_BUDGET = 300_000_000
GOLD_BUDGET = TOTAL_BUDGET - 7 * STAGE_BUDGET


@dataclass(frozen=True)
class PPOStage:
    name: str
    stake: int
    target_step: int
    lr_muon: float
    lr_adam: float
    ent_tac: float
    ent_mac: float
    target_kl: float
    gold_mix: bool = False


STAGES: tuple[PPOStage, ...] = (
    PPOStage("white", 1, 10_000_000, 6.0e-4, 3.0e-4, 0.0030, 0.0040, 0.025),
    PPOStage("red", 2, 20_000_000, 5.0e-4, 2.5e-4, 0.0030, 0.0040, 0.025),
    PPOStage("green", 3, 30_000_000, 4.0e-4, 2.0e-4, 0.0028, 0.0038, 0.025),
    PPOStage("black", 4, 40_000_000, 3.5e-4, 1.75e-4, 0.0026, 0.0036, 0.025),
    PPOStage("blue", 5, 50_000_000, 3.0e-4, 1.5e-4, 0.0024, 0.0034, 0.0225),
    PPOStage("purple", 6, 60_000_000, 2.75e-4, 1.375e-4, 0.0022, 0.0032, 0.0225),
    PPOStage("orange", 7, 70_000_000, 2.5e-4, 1.25e-4, 0.0020, 0.0030, 0.020),
    PPOStage(
        "gold",
        8,
        TOTAL_BUDGET,
        2.0e-4,
        1.0e-4,
        0.0018,
        0.0025,
        0.020,
        gold_mix=True,
    ),
)


def gold_mixed_stakes() -> tuple[int, ...]:
    """Return a list whose uniform reset sampling is 90% Gold and 10% earlier stakes."""
    return (1, 2, 3, 4, 5, 6, 7) + (8,) * 63


def validate_schedule() -> None:
    if DECISIONS_PER_UPDATE != 40_000:
        raise ValueError("the curriculum expects 40,000 decisions per PPO update")
    if any(stage.target_step % DECISIONS_PER_UPDATE for stage in STAGES):
        raise ValueError("every stage boundary must divide the PPO update size")
    if STAGES[-1].target_step != TOTAL_BUDGET:
        raise ValueError("curriculum must end at 300M decisions")
    mix = gold_mixed_stakes()
    if sum(stake == 8 for stake in mix) / len(mix) != 0.9:
        raise ValueError("Gold mix must be exactly 90/10")


def stage_config(stage: PPOStage, run_dir: Path, *, seed: int) -> TrainConfig:
    """Build the tuned PPO configuration for one curriculum stage."""
    is_gold = stage.gold_mix
    return TrainConfig(
        num_envs=160,
        num_threads=16,
        rollout_steps=250,
        back_keys=ALL_BACK_KEYS,
        stakes=gold_mixed_stakes() if is_gold else (stage.stake,),
        total_steps=stage.target_step,
        minibatch_size=8192,
        microbatch_size=2048,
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
        target_kl=stage.target_kl,
        vf_coef=1.0,
        ent_coef_tac=stage.ent_tac,
        ent_coef_mac=stage.ent_mac,
        max_grad_norm=1.0,
        lr_muon=stage.lr_muon,
        lr_adam=stage.lr_adam,
        ema_decay=0.995,
        run_dir=str(run_dir),
        log_every=1,
        eval_every=250 if is_gold else 50,
        eval_seeds=32,
        eval_batch_envs=64,
        eval_stake=stage.stake,
        eval_all_decks=True,
        save_every=250 if is_gold else 50,
        save_eval_checkpoints=is_gold,
        compile=True,
        boss_practice_prob=0.1 if is_gold else 0.0,
        boss_practice_min_ante=5,
        lr_plateau_patience=6 if is_gold else 0,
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


def _append_manifest(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _stage_run_dir(run_dir: Path, index: int, stage: PPOStage) -> Path:
    """Keep each stake's metrics and best checkpoint independent."""
    return run_dir / "stages" / f"{index + 1:02d}-{stage.name}"


def run_curriculum(run_dir: Path) -> None:
    """Run or resume all PPO stages in one background-safe process."""
    validate_schedule()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "curriculum_manifest.jsonl"
    latest_path = run_dir / "latest.pt"

    schedule = {
        "architecture": "llm6_rms_qknorm_swiglu_relbias_fixed_loop2",
        "decisions_per_update": DECISIONS_PER_UPDATE,
        "gold_mixed_stakes": list(gold_mixed_stakes()),
        "stages": [asdict(stage) for stage in STAGES],
    }
    (run_dir / "curriculum_config.json").write_text(
        json.dumps(schedule, indent=2) + "\n",
        encoding="utf-8",
    )

    for index, stage in enumerate(STAGES):
        stage_run_dir = _stage_run_dir(run_dir, index, stage)
        stage_run_dir.mkdir(parents=True, exist_ok=True)
        stage_latest_path = stage_run_dir / "latest.pt"
        completed_path = checkpoint_dir / f"{stage.name}-step-{stage.target_step:012d}.pt"
        if completed_path.is_file():
            latest_path = completed_path
            continue

        resume = (
            stage_latest_path
            if stage_latest_path.is_file()
            else latest_path if latest_path.is_file() else None
        )
        if resume is not None and _checkpoint_step(resume) >= stage.target_step:
            _copy_checkpoint(resume, completed_path)
            _append_manifest(
                manifest_path,
                {
                    "event": "stage_recovered",
                    "stage": stage.name,
                    "step": stage.target_step,
                    "checkpoint": str(completed_path),
                },
            )
            latest_path = completed_path
            continue

        cfg = stage_config(stage, stage_run_dir, seed=42 + 1009 * index)
        cfg.resume = str(resume) if resume is not None else None
        factory = LLMStableLoopNet

        _append_manifest(
            manifest_path,
            {
                "event": "stage_start",
                "stage": stage.name,
                "target_step": stage.target_step,
                "resume": str(resume) if resume is not None else None,
                "train_config": asdict(cfg),
            },
        )
        metrics = train(cfg, factory)
        reached = int(metrics.get("step", 0))
        if reached < stage.target_step:
            _append_manifest(
                manifest_path,
                {
                    "event": "stage_interrupted",
                    "stage": stage.name,
                    "step": reached,
                    "target_step": stage.target_step,
                },
            )
            raise RuntimeError(
                f"curriculum interrupted during {stage.name}: {reached}/{stage.target_step}"
            )

        if not stage_latest_path.is_file():
            raise RuntimeError("train() completed without writing latest.pt")
        _copy_checkpoint(stage_latest_path, completed_path)
        _copy_checkpoint(stage_latest_path, checkpoint_dir / "latest.pt")
        _copy_checkpoint(stage_latest_path, run_dir / "latest.pt")
        best_path = stage_run_dir / "best.pt"
        if best_path.is_file():
            _copy_checkpoint(best_path, checkpoint_dir / f"{stage.name}-best.pt")
        _append_manifest(
            manifest_path,
            {
                "event": "stage_complete",
                "stage": stage.name,
                "step": stage.target_step,
                "checkpoint": str(completed_path),
            },
        )
        latest_path = completed_path
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/llm6-stable-ppo-curriculum"),
    )
    args = parser.parse_args()
    run_curriculum(args.run_dir)


if __name__ == "__main__":
    main()
