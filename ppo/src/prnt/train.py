"""From-scratch AlphaDefect-inspired Two-Timescale SMDP PPO trainer for Balatro.

Key ingredients:
- Single shared Entity Transformer (`bf16` trunk, `fp32` semantic heads & HL-Gauss critics)
- Zero-copy parallel Rust `FastBalatroVecEnv` (with leak-free exact 637-subset previews)
- Two-Timescale SMDP GAE (gamma=1.0) with independent tactical vs. macro advantage
  standardization and separate entropy bonuses (higher exploration on shops/skips)
- Hybrid Muon (hidden 2D Transformer matrices) + AdamW (embeddings, norms, heads)
- EMA model tracking & periodic locked-seed DEV-500 evaluation
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.boss_practice import BossPracticeBuffer, value_to_win_prob
from prnt.checkpoint_compat import experiment_metadata_compatible
from prnt.diagnostics import (
    BLIND_NAMES,
    distribution_metrics,
    episode_metrics,
    json_safe,
    transition_metrics,
    value_calibration_metrics,
)
from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
    TOKEN_LENGTH_BUCKETS,
    FastBalatroVecEnv,
)
from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.ppo import (
    ModelEMA,
    build_muon_adamw_optimizers,
    compute_two_timescale_gae,
)


@dataclass
class TrainConfig:
    # Environment
    num_envs: int = 128
    num_threads: int = 4
    rollout_steps: int = 128  # Batch B = num_envs * rollout_steps (16,384 default; scale to 65k+)
    back_keys: tuple[str, ...] = ("b_red",)
    stakes: tuple[int, ...] = (1,)
    max_steps_per_ep: int = 2500
    max_free_moves: int = 6
    reward_mode: str = "milestone"
    endless: bool = False
    zero_previews: bool = False
    seed: int = 42

    # Model
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64

    # PPO & Two-Timescale SMDP GAE
    total_steps: int = 1_048_576
    gamma: float = 1.0
    lam_tac: float = 0.95
    lam_mac: float = 0.95
    ppo_epochs: int = 2
    minibatch_size: int = 2048
    microbatch_size: int = 512  # Gradient accumulation slice; stays <2.5 GB VRAM on RTX 4060
    microbatch_sizes_by_token_bucket: tuple[int, ...] = ()
    clip_eps: float = 0.2
    target_kl: float = 0.03
    vf_coef: float = 1.0
    ent_coef_tac: float = 0.003
    ent_coef_mac: float = 0.005
    max_grad_norm: float = 1.0
    lr_muon: float = 1.0e-3
    lr_adam: float = 5.0e-4
    lr_warmup_updates: int = 0
    ema_decay: float = 0.995

    # Logging, eval & checkpoints
    run_dir: str = "runs/default"
    log_every: int = 1
    eval_every: int = 20
    eval_seeds: int = 64
    eval_batch_envs: int = 64
    eval_stake: int | None = None
    eval_all_decks: bool = False
    eval_endless: bool = False
    eval_max_steps: int = 2500
    save_every: int = 20
    save_eval_checkpoints: bool = False
    resume: str | None = None
    init_checkpoint: str | None = None
    compile: bool = False

    # Saved-state late-ante boss practice (an ablation; off by default) & plateau LR halving
    boss_practice_prob: float = 0.0
    boss_practice_min_ante: int = 5
    boss_practice_capacity: int = 4096
    boss_practice_warmup: int = 128
    boss_practice_max_replays: int = 12
    boss_practice_capture_prob: float = 0.35
    lr_plateau_patience: int = 0
    lr_min_scale: float = 0.125


def _unwrap_model(model: Any) -> BalatroEntityNet:
    """Return the underlying `BalatroEntityNet` whether compiled or eager."""
    return getattr(model, "_orig_mod", model)


def _validate_resume_metadata(
    checkpoint: dict[str, Any],
    raw_model: Any,
    model_config: ModelConfig,
) -> None:
    """Reject a resume checkpoint before loading any state from an incompatible model."""
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Resume checkpoint must contain a dict payload, got {type(checkpoint).__name__}"
        )

    saved_model_config = checkpoint.get("model_config")
    expected_model_config = asdict(model_config)
    if saved_model_config != expected_model_config:
        raise ValueError(
            "Resume checkpoint model_config does not match the requested training model: "
            f"saved={saved_model_config!r}, expected={expected_model_config!r}"
        )

    expected_experiment = getattr(raw_model, "experiment_config", None)
    saved_experiment = checkpoint.get("experiment_config")
    if expected_experiment is not None:
        if not isinstance(saved_experiment, dict):
            raise ValueError(
                "Resume checkpoint is missing experiment_config required by "
                f"{type(raw_model).__name__}"
            )
        if not experiment_metadata_compatible(saved_experiment, expected_experiment):
            for field, expected_value in expected_experiment.items():
                if saved_experiment.get(field) != expected_value:
                    raise ValueError(
                        "Resume checkpoint experiment_config mismatch at "
                        f"{field!r}: saved={saved_experiment.get(field)!r}, "
                        f"expected={expected_value!r}"
                    )
    elif saved_experiment not in (None, {}):
        raise ValueError(
            "Resume checkpoint experiment_config describes a different model class: "
            f"saved={saved_experiment!r}, expected plain {type(raw_model).__name__}"
        )

    expected_class = (
        expected_experiment["model_class"]
        if expected_experiment is not None
        else type(raw_model).__name__
    )
    saved_class = checkpoint.get("model_class")
    if saved_class is not None and saved_class != expected_class:
        raise ValueError(
            f"Resume checkpoint model_class mismatch: saved={saved_class!r}, "
            f"expected={expected_class!r}"
        )


def _validate_warm_start_metadata(
    checkpoint: dict[str, Any],
    raw_model: Any,
    model_config: ModelConfig,
) -> bool:
    """Validate a policy warm start and report whether critic value bins changed."""
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Warm-start checkpoint must contain a dict payload, got "
            f"{type(checkpoint).__name__}"
        )

    expected_class = type(raw_model).__name__
    saved_class = checkpoint.get("model_class")
    flash_classes = {"JokerZeroFlashNet", "JokerZeroFlashInfNet"}
    if saved_class != expected_class and {saved_class, expected_class} != flash_classes:
        raise ValueError(
            f"Warm-start model_class mismatch: saved={saved_class!r}, "
            f"expected={expected_class!r}"
        )

    saved_config = checkpoint.get("model_config")
    if not isinstance(saved_config, dict):
        raise ValueError("Warm-start checkpoint is missing model_config")
    expected_config = asdict(model_config)
    ignored_bounds = {"value_min", "value_max"}
    structural_saved = {
        key: value for key, value in saved_config.items() if key not in ignored_bounds
    }
    structural_expected = {
        key: value for key, value in expected_config.items() if key not in ignored_bounds
    }
    if structural_saved != structural_expected:
        raise ValueError(
            "Warm-start model structure does not match the requested model: "
            f"saved={structural_saved!r}, expected={structural_expected!r}"
        )

    saved_experiment = checkpoint.get("experiment_config")
    expected_experiment = getattr(raw_model, "experiment_config", None)
    if not isinstance(saved_experiment, dict) or not isinstance(expected_experiment, dict):
        raise ValueError("Warm-start checkpoint is missing Flash experiment metadata")
    ignored_experiment_keys = {
        "architecture",
        "model_class",
        "model_config",
        "inf_config",
    }
    saved_metadata = {
        key: value
        for key, value in saved_experiment.items()
        if key not in ignored_experiment_keys
    }
    expected_metadata = {
        key: value
        for key, value in expected_experiment.items()
        if key not in ignored_experiment_keys
    }
    if saved_metadata != expected_metadata:
        for key in sorted(set(saved_metadata) | set(expected_metadata)):
            if saved_metadata.get(key) != expected_metadata.get(key):
                raise ValueError(
                    "Warm-start experiment metadata mismatch at "
                    f"{key!r}: saved={saved_metadata.get(key)!r}, "
                    f"expected={expected_metadata.get(key)!r}"
                )

    return bool(
        saved_config["value_min"] != expected_config["value_min"]
        or saved_config["value_max"] != expected_config["value_max"]
    )


def _load_warm_start_state(
    destination: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    reset_value_heads: bool,
    label: str,
) -> None:
    """Load a Flash warm start, optionally retaining newly initialized critic heads."""
    cleaned = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    if reset_value_heads:
        value_prefixes = (
            "v_tac_head.",
            "v_mac_head.",
            "value_bin_edges",
            "value_bin_centers",
        )
        cleaned = {
            key: value
            for key, value in cleaned.items()
            if not key.startswith(value_prefixes)
        }
    missing, unexpected = destination.load_state_dict(cleaned, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected {label} warm-start keys: {unexpected}")
    if not reset_value_heads and missing:
        raise ValueError(f"Missing {label} warm-start keys: {missing}")
    if reset_value_heads:
        allowed_missing = all(
            key.startswith(
                (
                    "v_tac_head.",
                    "v_mac_head.",
                    "value_bin_edges",
                    "value_bin_centers",
                )
            )
            for key in missing
        )
        if not allowed_missing:
            raise ValueError(f"Missing non-critic {label} warm-start keys: {missing}")


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a torch checkpoint durably, then atomically replace its public path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)

        # Persist the directory entry as well as the file contents when supported.
        try:
            directory_fd = os.open(
                path.parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
        except OSError:
            pass
        else:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _truncate_jsonl_to_step(path: Path, max_step: int) -> None:
    """Drop post-checkpoint metrics after resuming, preserving the original in a backup."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    kept: list[str] = []
    seen: set[tuple[Any, Any]] = set()
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, (int, float)) or step > max_step:
            continue
        key = (row.get("step"), row.get("update"))
        if key in seen:
            continue
        seen.add(key)
        kept.append(line)
    if len(kept) == len(lines) and all(line in kept for line in lines):
        return
    backup = path.with_name(f"{path.stem}.before-step-{max_step:012d}{path.suffix}")
    if not backup.exists():
        shutil.copy2(path, backup)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    temporary.replace(path)


class RolloutBuffer:
    """Host-pinned rollout storage for `(T, N)` trajectories."""

    def __init__(self, t_steps: int, n_envs: int, *, pin_memory: bool = False) -> None:
        self.t_steps = t_steps
        self.n_envs = n_envs
        kw = {"pin_memory": pin_memory}

        self.global_feats = torch.zeros((t_steps, n_envs, D_GLOBAL), dtype=torch.float32, **kw)
        self.tok_valid = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.bool, **kw)
        self.tok_kind = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_center = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_slot = torch.zeros((t_steps, n_envs, MAX_TOKENS), dtype=torch.int16, **kw)
        self.tok_feats = torch.zeros(
            (t_steps, n_envs, MAX_TOKENS, D_TOKEN), dtype=torch.float32, **kw
        )
        # Store play_previews in bf16 on CUDA to halve RAM & PCIe transfer (2.67 GB -> 1.33 GB).
        prev_dtype = torch.bfloat16 if pin_memory else torch.float32
        self.play_previews = torch.zeros(
            (t_steps, n_envs, NUM_SUBSETS, D_PREVIEW), dtype=prev_dtype, **kw
        )
        self.action_mask = torch.zeros((t_steps, n_envs, ACTION_DIM), dtype=torch.bool, **kw)
        self.is_macro = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)

        self.actions = torch.zeros((t_steps, n_envs), dtype=torch.int64, **kw)
        self.log_probs = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_tac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.v_mac = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.rewards = torch.zeros((t_steps, n_envs), dtype=torch.float32, **kw)
        self.dones = torch.zeros((t_steps, n_envs), dtype=torch.bool, **kw)


def validate_train_config(cfg: TrainConfig) -> None:
    """Reject configurations that cannot produce an exact, finite PPO schedule."""
    if cfg.num_envs <= 0 or cfg.num_threads <= 0 or cfg.rollout_steps <= 0:
        raise ValueError("num_envs, num_threads, and rollout_steps must be positive")
    if cfg.seed < 0 or cfg.seed >= 2**64:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    if not cfg.back_keys or any(key not in ALL_BACK_KEYS for key in cfg.back_keys):
        raise ValueError("back_keys must be a non-empty subset of the supported decks")
    if not cfg.stakes or any(stake not in range(1, 9) for stake in cfg.stakes):
        raise ValueError("stakes must be a non-empty sequence containing only values 1..8")
    if not 0 < cfg.max_steps_per_ep < 2**32 or not 0 <= cfg.max_free_moves <= 255:
        raise ValueError("max_steps_per_ep must fit u32 and max_free_moves must fit u8")
    if cfg.reward_mode not in ("milestone", "win_only", "endless"):
        raise ValueError("reward_mode must be 'milestone', 'win_only', or 'endless'")
    if cfg.endless != (cfg.reward_mode == "endless"):
        raise ValueError(
            "endless environment mode and endless reward mode must be enabled together"
        )
    if cfg.eval_endless != cfg.endless:
        raise ValueError("evaluation endless mode must match the training endless mode")
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    if cfg.total_steps <= 0 or cfg.total_steps % steps_per_update != 0:
        raise ValueError("total_steps must be a positive multiple of num_envs * rollout_steps")
    if cfg.ppo_epochs <= 0 or cfg.minibatch_size <= 0 or cfg.microbatch_size <= 0:
        raise ValueError("PPO epochs and minibatch sizes must be positive")
    if cfg.microbatch_sizes_by_token_bucket:
        if len(cfg.microbatch_sizes_by_token_bucket) != len(TOKEN_LENGTH_BUCKETS):
            raise ValueError(
                "microbatch_sizes_by_token_bucket must have one entry per token length bucket"
            )
        if any(size <= 0 for size in cfg.microbatch_sizes_by_token_bucket):
            raise ValueError("per-bucket microbatch sizes must all be positive")
    if cfg.gamma < 0.0 or cfg.lam_tac < 0.0 or cfg.lam_mac < 0.0:
        raise ValueError("gamma and GAE lambdas must be nonnegative")
    if cfg.clip_eps <= 0.0 or cfg.target_kl < 0.0 or cfg.max_grad_norm <= 0.0:
        raise ValueError("clip_eps and max_grad_norm must be positive; target_kl nonnegative")
    if cfg.lr_muon <= 0.0 or cfg.lr_adam <= 0.0:
        raise ValueError("learning rates must be positive")
    if cfg.lr_warmup_updates < 0:
        raise ValueError("lr_warmup_updates must be nonnegative")
    if cfg.lr_warmup_updates > cfg.total_steps // (cfg.num_envs * cfg.rollout_steps):
        raise ValueError("lr_warmup_updates must not exceed the number of PPO updates")
    if not 0.0 <= cfg.ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1)")
    if cfg.eval_seeds <= 0 or cfg.eval_batch_envs <= 0:
        raise ValueError("eval_seeds and eval_batch_envs must be positive")
    if cfg.eval_max_steps <= 0:
        raise ValueError("eval_max_steps must be positive")
    if cfg.log_every < 0 or cfg.eval_every < 0 or cfg.save_every < 0:
        raise ValueError("logging, evaluation, and save cadences must be nonnegative")
    if cfg.eval_stake is not None and cfg.eval_stake not in range(1, 9):
        raise ValueError("eval_stake must be null or a value in 1..8")
    if cfg.boss_practice_prob < 0.0 or cfg.boss_practice_prob > 1.0:
        raise ValueError("boss_practice_prob must be in [0, 1]")
    if cfg.endless and cfg.boss_practice_prob != 0.0:
        raise ValueError("boss practice is not compatible with endless training")
    if cfg.boss_practice_capture_prob < 0.0 or cfg.boss_practice_capture_prob > 1.0:
        raise ValueError("boss_practice_capture_prob must be in [0, 1]")
    if (
        cfg.boss_practice_capacity <= 0
        or cfg.boss_practice_warmup < 0
        or cfg.boss_practice_max_replays <= 0
    ):
        raise ValueError("boss-practice capacity and replay limits must be compatible")
    if cfg.lr_plateau_patience < 0 or not 0.0 < cfg.lr_min_scale <= 1.0:
        raise ValueError("LR plateau patience must be nonnegative and min scale in (0, 1]")
    if cfg.resume is not None and cfg.init_checkpoint is not None:
        raise ValueError("resume and init_checkpoint are mutually exclusive")


def _standardize_masked(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Standardize elements selected by `mask` independently; leave others untouched."""
    count = int(mask.sum().item())
    if count <= 1:
        return x
    vals = x[mask]
    mean = vals.mean()
    std = vals.std(unbiased=False).clamp(min=1e-6)
    out = x.clone()
    out[mask] = (vals - mean) / std
    return out


def _evaluation_improved(
    *,
    eval_win_rate: float,
    eval_mean_ante: float,
    best_win_rate: float,
    best_mean_ante: float,
    endless: bool,
) -> bool:
    """Select endless checkpoints by depth; retain finite-run checkpoint ordering."""
    if endless:
        return eval_mean_ante > best_mean_ante + 1.0e-12 or (
            abs(eval_mean_ante - best_mean_ante) <= 1.0e-12
            and eval_win_rate > best_win_rate
        )
    return eval_win_rate > best_win_rate or (
        eval_win_rate == best_win_rate and eval_mean_ante > best_mean_ante
    )


def _token_bucket_microbatches(
    minibatch_indices: torch.Tensor,
    flat_token_buckets: torch.Tensor,
    bucket_sizes: tuple[int, ...],
) -> list[torch.Tensor]:
    """Split a minibatch into exact token buckets, then into per-bucket microbatches."""
    minibatch_buckets = flat_token_buckets[minibatch_indices]
    chunks: list[torch.Tensor] = []
    for bucket_index in torch.unique(minibatch_buckets).tolist():
        bucket_indices = minibatch_indices[minibatch_buckets == bucket_index]
        micro = min(int(bucket_sizes[bucket_index]), int(bucket_indices.numel()))
        for start in range(0, int(bucket_indices.numel()), micro):
            chunks.append(bucket_indices[start : start + micro])
    return chunks


def ppo_update(
    model: Any,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    ema: ModelEMA,
    buf: RolloutBuffer,
    advantages: torch.Tensor,  # (T, N) on CPU
    returns: torch.Tensor,  # (T, N) on CPU
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run clipped PPO epochs with separate tactical/macro advantage norm & HL-Gauss critics."""
    raw_model = _unwrap_model(model)
    t_steps, n_envs = buf.rewards.shape
    total_b = t_steps * n_envs

    flat_is_macro = buf.is_macro.reshape(total_b)
    flat_adv = advantages.reshape(total_b)
    # AlphaDefect Section 2.3: standardize tactical & macro advantages independently.
    flat_adv = _standardize_masked(flat_adv, ~flat_is_macro)
    flat_adv = _standardize_masked(flat_adv, flat_is_macro)

    flat_ret = returns.reshape(total_b)
    flat_act = buf.actions.reshape(total_b)
    flat_old_lp = buf.log_probs.reshape(total_b)

    flat_g = buf.global_feats.reshape(total_b, D_GLOBAL)
    flat_tv = buf.tok_valid.reshape(total_b, MAX_TOKENS)
    flat_tk = buf.tok_kind.reshape(total_b, MAX_TOKENS)
    flat_tc = buf.tok_center.reshape(total_b, MAX_TOKENS)
    flat_ts = buf.tok_slot.reshape(total_b, MAX_TOKENS)
    flat_tf = buf.tok_feats.reshape(total_b, MAX_TOKENS, D_TOKEN)
    flat_pr = buf.play_previews.reshape(total_b, NUM_SUBSETS, D_PREVIEW)
    flat_mk = buf.action_mask.reshape(total_b, ACTION_DIM)

    token_lengths = flat_tv.sum(dim=-1).long() + 1
    bucket_boundaries = torch.tensor(TOKEN_LENGTH_BUCKETS, dtype=torch.int64)
    flat_token_bucket = torch.bucketize(token_lengths, bucket_boundaries)
    if not bool(getattr(raw_model, "dynamic_tokens", False)):
        flat_token_bucket.fill_(len(TOKEN_LENGTH_BUCKETS) - 1)
    bucket_sizes = (
        cfg.microbatch_sizes_by_token_bucket
        if cfg.microbatch_sizes_by_token_bucket
        else (cfg.microbatch_size,) * len(TOKEN_LENGTH_BUCKETS)
    )

    model.train()
    mb = min(cfg.minibatch_size, total_b)
    pg_losses: list[float] = []
    v_losses: list[float] = []
    ent_tac_list: list[float] = []
    ent_mac_list: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    micro_sizes_used: list[int] = []
    early_stopped = False

    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(total_b)
        for start in range(0, total_b, mb):
            mb_idx = perm[start : start + mb]
            mb_len = int(mb_idx.numel())

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            mb_kl_sum = 0.0
            mb_clip_sum = 0.0
            mb_pg_sum = 0.0
            mb_vf_sum = 0.0
            mb_tac_ent_sum = 0.0
            mb_tac_cnt = 0
            mb_mac_ent_sum = 0.0
            mb_mac_cnt = 0

            for idx in _token_bucket_microbatches(
                mb_idx,
                flat_token_bucket,
                bucket_sizes,
            ):
                chunk_len = int(idx.numel())
                micro_sizes_used.append(chunk_len)
                weight = chunk_len / mb_len

                g = flat_g[idx].to(device, non_blocking=True)
                tv = flat_tv[idx].to(device, non_blocking=True)
                tk = flat_tk[idx].to(device, non_blocking=True)
                tc = flat_tc[idx].to(device, non_blocking=True)
                ts = flat_ts[idx].to(device, non_blocking=True)
                tf = flat_tf[idx].to(device, non_blocking=True)
                pr = flat_pr[idx].to(device, non_blocking=True)
                mk = flat_mk[idx].to(device, non_blocking=True)

                act = flat_act[idx].to(device, non_blocking=True)
                old_lp = flat_old_lp[idx].to(device, non_blocking=True)
                adv = flat_adv[idx].to(device, non_blocking=True)
                ret = flat_ret[idx].to(device, non_blocking=True)
                mac = flat_is_macro[idx].to(device, non_blocking=True)
                tac = ~mac

                logits, _, _, v_tac_logits, v_mac_logits = model(g, tv, tk, tc, ts, tf, pr, mk)
                log_probs_all = F.log_softmax(logits, dim=-1)
                probs_all = log_probs_all.exp()
                new_lp = log_probs_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                entropy = -(probs_all * log_probs_all.clamp(min=-100.0)).sum(dim=-1)

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                with torch.no_grad():
                    mb_kl_sum += float(((ratio - 1.0) - log_ratio).sum().item())
                    mb_clip_sum += float(
                        ((ratio - 1.0).abs() > cfg.clip_eps).float().sum().item()
                    )

                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).mean()

                v_loss_tac = raw_model.hl_gauss_loss(v_tac_logits, ret)
                v_loss_mac = raw_model.hl_gauss_loss(v_mac_logits, ret)
                v_loss = torch.where(mac, v_loss_mac, v_loss_tac).mean()

                ent_coef = torch.where(
                    mac,
                    torch.full_like(entropy, cfg.ent_coef_mac),
                    torch.full_like(entropy, cfg.ent_coef_tac),
                )
                ent_bonus = (ent_coef * entropy).mean()

                loss = (pg_loss + cfg.vf_coef * v_loss - ent_bonus) * weight
                loss.backward()

                mb_pg_sum += float(pg_loss.item()) * chunk_len
                mb_vf_sum += float(v_loss.item()) * chunk_len
                if bool(tac.any()):
                    mb_tac_ent_sum += float(entropy[tac].sum().item())
                    mb_tac_cnt += int(tac.sum().item())
                if bool(mac.any()):
                    mb_mac_ent_sum += float(entropy[mac].sum().item())
                    mb_mac_cnt += int(mac.sum().item())

            approx_kl = mb_kl_sum / mb_len
            if cfg.target_kl > 0.0 and approx_kl > 1.5 * cfg.target_kl:
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                early_stopped = True
                break

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.max_grad_norm)
            opt_muon.step()
            opt_adam.step()
            ema.update(raw_model)

            pg_losses.append(mb_pg_sum / mb_len)
            v_losses.append(mb_vf_sum / mb_len)
            kls.append(approx_kl)
            clip_fracs.append(mb_clip_sum / mb_len)
            if mb_tac_cnt > 0:
                ent_tac_list.append(mb_tac_ent_sum / mb_tac_cnt)
            if mb_mac_cnt > 0:
                ent_mac_list.append(mb_mac_ent_sum / mb_mac_cnt)

        if early_stopped:
            break

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "ent_tac": float(np.mean(ent_tac_list)) if ent_tac_list else 0.0,
        "ent_mac": float(np.mean(ent_mac_list)) if ent_mac_list else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "early_stop": 1.0 if early_stopped else 0.0,
        "microbatch_effective_mean": (
            float(np.mean(micro_sizes_used)) if micro_sizes_used else 0.0
        ),
        "microbatch_effective_min": (
            float(np.min(micro_sizes_used)) if micro_sizes_used else 0.0
        ),
    }


def train(
    cfg: TrainConfig,
    model_factory: Callable[[ModelConfig], torch.nn.Module] | None = None,
) -> dict[str, float]:
    """Run the full Two-Timescale SMDP PPO training loop."""
    validate_train_config(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    if cfg.reward_mode == "milestone":
        v_min, v_max = -0.5, 8.2
    elif cfg.reward_mode == "endless":
        v_min, v_max = -0.5, 32.0
    else:
        v_min, v_max = -0.2, 1.2
    mcfg = ModelConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        d_subset=cfg.d_subset,
        value_min=v_min,
        value_max=v_max,
    )
    raw_model = (
        model_factory(mcfg) if model_factory is not None else BalatroEntityNet(mcfg)
    ).to(device)
    experiment_config = getattr(raw_model, "experiment_config", None)
    if experiment_config:
        (run_dir / "model_experiment.json").write_text(
            json.dumps(experiment_config, indent=2) + "\n",
            encoding="utf-8",
        )
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model, lr_muon=cfg.lr_muon, lr_adam=cfg.lr_adam
    )
    ema = ModelEMA(raw_model, decay=cfg.ema_decay)

    global_step = 0
    update_idx = 0
    best_win_rate = -1.0
    best_eval_ante = -1.0
    evals_since_improve = 0
    lr_scale = 1.0
    warmup_updates_done = 0

    def current_warmup_fraction() -> float:
        if cfg.lr_warmup_updates > 0:
            return min(
                1.0,
                warmup_updates_done / cfg.lr_warmup_updates,
            )
        return 1.0

    def set_learning_rates() -> float:
        warmup_fraction = current_warmup_fraction()
        for pg in opt_muon.param_groups:
            pg["lr"] = cfg.lr_muon * lr_scale * warmup_fraction
        for pg in opt_adam.param_groups:
            pg["lr"] = cfg.lr_adam * lr_scale * warmup_fraction
        return warmup_fraction

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        _validate_resume_metadata(ckpt, raw_model, mcfg)
        model_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        ema_sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["ema"].items()}
        raw_model.load_state_dict(model_sd)
        ema.module.load_state_dict(ema_sd)
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        global_step = int(ckpt.get("global_step", 0))
        update_idx = int(ckpt.get("update_idx", 0))
        saved_run_dir = ckpt.get("run_dir")
        same_run = (
            Path(saved_run_dir).resolve() == run_dir.resolve()
            if saved_run_dir
            else (run_dir / "best.pt").exists()
        )
        if same_run:
            lr_scale = float(ckpt.get("lr_scale", 1.0))
            if (run_dir / "best.pt").exists():
                best_win_rate = float(ckpt.get("best_win_rate", -1.0))
                best_eval_ante = float(ckpt.get("best_eval_ante", -1.0))
                evals_since_improve = int(ckpt.get("evals_since_improve", 0))
            warmup_updates_done = int(
                ckpt.get("warmup_updates_done", 0)
            )
        # A production curriculum with plateau decay disabled must not inherit a reduced LR
        # scale from an older checkpoint or an aborted experimental configuration.
        if cfg.lr_plateau_patience == 0:
            lr_scale = 1.0
        # A different run_dir is a new curriculum stage, so its warmup and evaluation history
        # start from zero; an interrupted stage resumes its recorded warmup progress.
        if not same_run:
            warmup_updates_done = 0
        set_learning_rates()
        ema.num_updates = int(ckpt.get("ema_updates", update_idx))
    elif cfg.init_checkpoint:
        ckpt = torch.load(cfg.init_checkpoint, map_location=device, weights_only=False)
        reset_value_heads = _validate_warm_start_metadata(ckpt, raw_model, mcfg)
        _load_warm_start_state(
            raw_model,
            ckpt["model"],
            reset_value_heads=reset_value_heads,
            label="policy",
        )
        _load_warm_start_state(
            ema.module,
            ckpt["ema"],
            reset_value_heads=reset_value_heads,
            label="EMA",
        )
        set_learning_rates()
        print(
            f"Warm start: {cfg.init_checkpoint} | "
            f"policy/EMA loaded | value_heads_reset={reset_value_heads}",
            flush=True,
        )
    else:
        set_learning_rates()

    if cfg.compile:
        # Token packing selects one of a small fixed set of bucket lengths. Capturing the scalar
        # avoids an eager graph break, while the raised cache limit accommodates every bucket.
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.cache_size_limit = max(
            torch._dynamo.config.cache_size_limit,
            32,
        )
        torch._dynamo.config.accumulated_cache_size_limit = max(
            torch._dynamo.config.accumulated_cache_size_limit,
            256,
        )
    model: Any = torch.compile(raw_model) if cfg.compile else raw_model

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Training {type(raw_model).__name__} ({n_params:,} params) on {device} | "
        f"envs={cfg.num_envs} threads={cfg.num_threads} T={cfg.rollout_steps} "
        f"B={cfg.num_envs * cfg.rollout_steps:,} previews={not cfg.zero_previews} "
        f"compile={cfg.compile} boss_practice={cfg.boss_practice_prob:.2f} "
        f"endless={cfg.endless}"
    )

    env = FastBalatroVecEnv(
        num_envs=cfg.num_envs,
        back_keys=list(cfg.back_keys),
        stakes=list(cfg.stakes),
        seed=cfg.seed,
        num_threads=cfg.num_threads,
        max_steps=cfg.max_steps_per_ep,
        max_free_moves=cfg.max_free_moves,
        reward_mode=cfg.reward_mode,
        zero_previews=cfg.zero_previews,
        auto_reset=True,
        endless=cfg.endless,
    )
    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, pin_memory=(device.type == "cuda"))

    bp_buf: BossPracticeBuffer | None = None
    if cfg.boss_practice_prob > 0.0:
        bp_buf = BossPracticeBuffer(
            capacity=cfg.boss_practice_capacity,
            min_ante=cfg.boss_practice_min_ante,
            max_replays=cfg.boss_practice_max_replays,
            seed=cfg.seed + 1337,
        )
    bp_rng = np.random.default_rng(cfg.seed + 4242)
    env_practice_sid = np.zeros(cfg.num_envs, dtype=np.int64)

    batch = env.reset()
    prev_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
    metrics_path = run_dir / "metrics.jsonl"
    diagnostics_path = run_dir / "diagnostics.jsonl"
    if cfg.resume:
        _truncate_jsonl_to_step(metrics_path, global_step)
        _truncate_jsonl_to_step(diagnostics_path, global_step)
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    last_metrics: dict[str, float] = {}
    episode_records: list[dict[str, Any]] = []
    episode_raw_reward = np.zeros(cfg.num_envs, dtype=np.float64)
    episode_tactical_reward = np.zeros(cfg.num_envs, dtype=np.float64)
    episode_macro_reward = np.zeros(cfg.num_envs, dtype=np.float64)
    current_deck = batch.global_feats[:, 256:272].argmax(axis=1).astype(np.int8)
    current_stake = np.clip(
        np.rint(batch.global_feats[:, 233] * 8.0).astype(np.int16), 1, 8
    )
    current_ante = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int16)

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\n[signal] Received signal {signum}; finishing current update "
                f"and saving latest.pt cleanly...",
                flush=True,
            )

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    try:
        while global_step < cfg.total_steps and not stop_requested:
            t_roll_start = time.perf_counter()
            episode_records = []
            ep_wins: list[float] = []
            ep_antes: list[float] = []
            ep_rounds: list[float] = []
            ep_scores: list[float] = []
            practice_wins: list[float] = []
            loop_metric_sums: dict[str, float] = {}
            loop_metric_count = 0
            max_score_observed = 0.0

            model.eval()
            with torch.inference_mode():
                for t in range(cfg.rollout_steps):
                    # These are the observations that led to the action at update step t. Record
                    # them before auto-reset replaces terminal observations with the next episode.
                    current_deck = batch.global_feats[:, 256:272].argmax(axis=1).astype(np.int8)
                    current_stake = np.clip(
                        np.rint(batch.global_feats[:, 233] * 8.0).astype(np.int16),
                        1,
                        8,
                    )
                    current_ante = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int16)
                    # g[15] is ln(1 + current blind chips) / 15. Decode the same public score
                    # already visible to the policy for dashboard observability.
                    score_state = np.expm1(
                        np.clip(
                            batch.global_feats[:, 15].astype(np.float64),
                            0.0,
                            40.0 / 15.0,
                        )
                        * 15.0
                    )
                    if score_state.size:
                        max_score_observed = max(
                            max_score_observed,
                            float(np.nanmax(score_state)),
                        )
                    # Copy current obs into rollout buffer.
                    buf.global_feats[t].copy_(torch.from_numpy(batch.global_feats))
                    buf.tok_valid[t].copy_(torch.from_numpy(batch.tok_valid))
                    buf.tok_kind[t].copy_(torch.from_numpy(batch.tok_kind))
                    buf.tok_center[t].copy_(torch.from_numpy(batch.tok_center))
                    buf.tok_slot[t].copy_(torch.from_numpy(batch.tok_slot))
                    buf.tok_feats[t].copy_(torch.from_numpy(batch.tok_feats))
                    buf.play_previews[t].copy_(torch.from_numpy(batch.play_previews))
                    buf.action_mask[t].copy_(torch.from_numpy(batch.action_mask))
                    buf.is_macro[t].copy_(torch.from_numpy(batch.is_macro))

                    g = buf.global_feats[t].to(device, non_blocking=True)
                    tv = buf.tok_valid[t].to(device, non_blocking=True)
                    tk = buf.tok_kind[t].to(device, non_blocking=True)
                    tc = buf.tok_center[t].to(device, non_blocking=True)
                    ts = buf.tok_slot[t].to(device, non_blocking=True)
                    tf = buf.tok_feats[t].to(device, non_blocking=True)
                    pr = buf.play_previews[t].to(device, non_blocking=True)
                    mk = buf.action_mask[t].to(device, non_blocking=True)

                    logits, v_tac, v_mac, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
                    loop_stats = getattr(raw_model, "last_loop_stats", None)
                    if loop_stats:
                        loop_metric_count += 1
                        for key, value in loop_stats.items():
                            loop_metric_sums[key] = loop_metric_sums.get(key, 0.0) + value
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = log_p.exp()
                    act = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    act_lp = log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1)

                    buf.actions[t].copy_(act.cpu())
                    buf.log_probs[t].copy_(act_lp.cpu())
                    buf.v_tac[t].copy_(v_tac.cpu())
                    buf.v_mac[t].copy_(v_mac.cpu())

                    # Capture the current late-ante state together with the critic values
                    # computed from that same observation. This keeps replay priority aligned
                    # with the snapshot rather than the preceding decision state.
                    if bp_buf is not None:
                        cur_phase = np.argmax(batch.global_feats[:, :7], axis=1).astype(np.int8)
                        antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
                        entered_late = (
                            (env_practice_sid == 0)
                            & (antes_cur >= cfg.boss_practice_min_ante)
                            & (cur_phase != prev_phase)
                            & ((cur_phase == 1) | (cur_phase == 3))
                        )
                        if bool(entered_late.any()):
                            for idx_i in np.flatnonzero(entered_late):
                                i = int(idx_i)
                                ph = int(cur_phase[i])
                                g_i = batch.global_feats[i]
                                # For tactical blind entry, only capture at opening turn.
                                if ph == 1 and (g_i[20] > 0.0 or g_i[21] > 0.0):
                                    continue
                                is_boss = bool(g_i[13] > 0.5)
                                cap_p = (
                                    min(1.0, 2.0 * cfg.boss_practice_capture_prob)
                                    if (ph == 1 and is_boss)
                                    else cfg.boss_practice_capture_prob
                                )
                                if float(bp_rng.random()) >= cap_p:
                                    continue
                                v_est = float(
                                    buf.v_mac[t, i].item() if ph == 3 else buf.v_tac[t, i].item()
                                )
                                bp_buf.add(
                                    env.snapshot_env(i),
                                    ante=int(antes_cur[i]),
                                    is_boss=is_boss,
                                    is_shop=(ph == 3),
                                    p_init=value_to_win_prob(v_est, reward_mode=cfg.reward_mode),
                                )
                        prev_phase = cur_phase

                    batch = env.step(buf.actions[t].numpy())
                    done = batch.terminated | batch.truncated
                    buf.rewards[t].copy_(torch.from_numpy(batch.rewards))
                    buf.dones[t].copy_(torch.from_numpy(done))
                    step_macro = buf.is_macro[t].numpy()
                    step_reward = batch.rewards.astype(np.float64, copy=False)
                    episode_raw_reward += step_reward
                    episode_tactical_reward += np.where(~step_macro, step_reward, 0.0)
                    episode_macro_reward += np.where(step_macro, step_reward, 0.0)

                    if bool(done.any()):
                        done_indices = np.flatnonzero(done)
                        for idx_i in done_indices:
                            i = int(idx_i)
                            won_i = bool(batch.ep_won[i])
                            game_over_i = bool(batch.terminated[i])
                            truncated_i = bool(batch.truncated[i])
                            sid_i = int(env_practice_sid[i])
                            if sid_i > 0:
                                practice_wins.append(float(won_i))
                                if bp_buf is not None:
                                    bp_buf.record_outcome(sid_i, won_i)
                                env_practice_sid[i] = 0
                            else:
                                ep_wins.append(float(won_i))
                                ep_antes.append(float(batch.ep_ante[i]))
                                ep_rounds.append(float(batch.ep_rounds[i]))
                                ep_scores.append(float(batch.ep_score[i]))
                                ante_i = max(1, int(current_ante[i]))
                                # Blind slot remains public in global_feats[11:14].
                                pre_g = buf.global_feats[t, i].numpy()
                                if pre_g[11] > 0.5:
                                    blind_idx = 0
                                elif pre_g[12] > 0.5:
                                    blind_idx = 1
                                elif pre_g[13] > 0.5:
                                    blind_idx = 2
                                else:
                                    blind_idx = 3
                                blind_name = BLIND_NAMES[blind_idx]
                                phase_idx = int(np.argmax(pre_g[:7]))
                                is_boss = bool(pre_g[13] > 0.5)
                                failed_i = game_over_i and (cfg.endless or not won_i)
                                failure_reason = (
                                    f"{blind_name}_at_ante_{ante_i}"
                                    if failed_i
                                    else "max_steps"
                                    if truncated_i
                                    else ""
                                )
                                episode_records.append(
                                    {
                                        "won": won_i,
                                        "game_over": failed_i,
                                        "ante": float(batch.ep_ante[i]),
                                        "rounds": float(batch.ep_rounds[i]),
                                        "final_score": float(batch.ep_score[i]),
                                        "raw_return": float(episode_raw_reward[i]),
                                        "tactical_return": float(episode_tactical_reward[i]),
                                        "macro_return": float(episode_macro_reward[i]),
                                        "deck": max(0, min(15, int(current_deck[i]))),
                                        "stake": max(1, min(8, int(current_stake[i]))),
                                        "blind": blind_idx,
                                        "phase": phase_idx,
                                        "boss": int(is_boss),
                                        "ante_bucket": (
                                            0
                                            if ante_i <= 2
                                            else 1
                                            if ante_i <= 5
                                            else 2
                                            if ante_i <= 8
                                            else 3
                                        ),
                                        "failure_reason": failure_reason,
                                    }
                                )
                            episode_raw_reward[i] = 0.0
                            episode_tactical_reward[i] = 0.0
                            episode_macro_reward[i] = 0.0

                            # Optionally start next episode from a saved late-ante state.
                            if (
                                bp_buf is not None
                                and len(bp_buf) >= cfg.boss_practice_warmup
                                and float(bp_rng.random()) < cfg.boss_practice_prob
                            ):
                                entry = bp_buf.sample()
                                if entry is not None:
                                    rseed = int(bp_rng.integers(1, 2**62))
                                    env.restore_and_encode(i, entry.snapshot_json, rseed)
                                    env_practice_sid[i] = entry.state_id

                # Bootstrap value at step T.
                _, next_v_tac, next_v_mac, _, _ = model(
                    torch.from_numpy(batch.global_feats).to(device),
                    torch.from_numpy(batch.tok_valid).to(device),
                    torch.from_numpy(batch.tok_kind).to(device),
                    torch.from_numpy(batch.tok_center).to(device),
                    torch.from_numpy(batch.tok_slot).to(device),
                    torch.from_numpy(batch.tok_feats).to(device),
                    torch.from_numpy(batch.play_previews).to(device),
                    torch.from_numpy(batch.action_mask).to(device),
                )
                next_v_tac_cpu = next_v_tac.cpu()
                next_v_mac_cpu = next_v_mac.cpu()
                next_is_macro_cpu = torch.from_numpy(batch.is_macro.copy())

            t_roll = time.perf_counter() - t_roll_start

            advantages, returns = compute_two_timescale_gae(
                buf.rewards,
                buf.dones,
                buf.is_macro,
                buf.v_tac,
                buf.v_mac,
                next_v_tac_cpu,
                next_v_mac_cpu,
                next_is_macro_cpu,
                gamma=cfg.gamma,
                lam_tac=cfg.lam_tac,
                lam_mac=cfg.lam_mac,
            )

            reward_np = buf.rewards.numpy()
            macro_np = buf.is_macro.numpy()
            advantage_np = advantages.numpy()
            return_np = returns.numpy()
            phase_np = np.argmax(buf.global_feats[..., :7].numpy(), axis=-1)
            boss_np = buf.global_feats[..., 13].numpy() > 0.5
            token_lengths = buf.tok_valid.sum(dim=-1).long() + 1
            boundary_tensor = torch.tensor(TOKEN_LENGTH_BUCKETS, dtype=torch.int64)
            token_bucket_indices = torch.bucketize(token_lengths, boundary_tensor)
            required_bucket_lengths = boundary_tensor[token_bucket_indices]
            if bool(getattr(raw_model, "dynamic_tokens", False)):
                used_bucket_lengths = required_bucket_lengths
            else:
                used_bucket_lengths = torch.full_like(
                    required_bucket_lengths,
                    MAX_TOKENS + 1,
                )
            token_histogram = torch.bincount(
                token_bucket_indices.flatten(),
                minlength=len(TOKEN_LENGTH_BUCKETS),
            )
            token_packing_metrics = {
                "token_active_mean": float(token_lengths.float().mean()),
                "token_active_p95": float(torch.quantile(token_lengths.float(), 0.95)),
                "token_active_max": float(token_lengths.max()),
                "token_required_bucket_mean": float(required_bucket_lengths.float().mean()),
                "token_required_bucket_max": float(required_bucket_lengths.max()),
                "token_bucket_mean": float(used_bucket_lengths.float().mean()),
                "token_bucket_max": float(used_bucket_lengths.max()),
            }
            token_packing_metrics.update(
                {
                    f"token_bucket_{bucket}_count": float(count)
                    for bucket, count in zip(
                        TOKEN_LENGTH_BUCKETS,
                        token_histogram.tolist(),
                        strict=True,
                    )
                }
            )
            predicted_value_np = np.where(
                macro_np,
                buf.v_mac.numpy(),
                buf.v_tac.numpy(),
            )
            deck_np = np.argmax(buf.global_feats[..., 256:272].numpy(), axis=-1)
            stake_np = np.clip(
                np.rint(buf.global_feats[..., 233].numpy() * 8.0).astype(np.int64),
                1,
                8,
            )
            ante_np = np.rint(buf.global_feats[..., 8].numpy() * 8.0).astype(np.int64)
            ante_bucket_np = np.where(
                ante_np <= 2,
                0,
                np.where(ante_np <= 5, 1, np.where(ante_np <= 8, 2, 3)),
            )

            diagnostic_flat: dict[str, float] = {}
            diagnostic_flat.update(distribution_metrics(reward_np, "reward"))
            diagnostic_flat.update(
                distribution_metrics(reward_np, "tactical_reward", mask=~macro_np)
            )
            diagnostic_flat.update(
                distribution_metrics(reward_np, "macro_reward", mask=macro_np)
            )
            diagnostic_flat.update(
                distribution_metrics(reward_np, "raw_milestone_reward")
            )
            diagnostic_flat.update(distribution_metrics(advantage_np, "advantage"))
            diagnostic_flat.update(distribution_metrics(return_np, "gae_return"))
            diagnostic_flat.update(
                distribution_metrics(advantage_np, "advantage_tactical", mask=~macro_np)
            )
            diagnostic_flat.update(
                distribution_metrics(advantage_np, "advantage_macro", mask=macro_np)
            )
            diagnostic_flat.update(
                distribution_metrics(return_np, "gae_return_tactical", mask=~macro_np)
            )
            diagnostic_flat.update(
                distribution_metrics(return_np, "gae_return_macro", mask=macro_np)
            )
            value_metrics = value_calibration_metrics(predicted_value_np, return_np)
            value_tac_metrics = value_calibration_metrics(
                buf.v_tac.numpy()[~macro_np],
                return_np[~macro_np],
                prefix="value_tactical",
            )
            value_mac_metrics = value_calibration_metrics(
                buf.v_mac.numpy()[macro_np],
                return_np[macro_np],
                prefix="value_macro",
            )
            diagnostic_flat.update(value_metrics)
            transition_flat, transition_nested = transition_metrics(
                reward_np,
                phase_np,
                macro_np,
                boss_mask=boss_np,
                advantages=advantage_np,
                returns=return_np,
                deck_indices=deck_np,
                stake_indices=stake_np,
                ante_buckets=ante_bucket_np,
            )
            diagnostic_flat.update(transition_flat)
            episode_flat, episode_nested = episode_metrics(episode_records)
            diagnostic_flat.update(episode_flat)
            diagnostic_nested = {
                "advantage": {
                    "all": distribution_metrics(advantage_np, "all"),
                    "tactical": distribution_metrics(
                        advantage_np, "all", mask=~macro_np
                    ),
                    "macro": distribution_metrics(advantage_np, "all", mask=macro_np),
                },
                "gae_return": {
                    "all": distribution_metrics(return_np, "all"),
                    "tactical": distribution_metrics(return_np, "all", mask=~macro_np),
                    "macro": distribution_metrics(return_np, "all", mask=macro_np),
                },
                "value_calibration": value_metrics,
                "value_calibration_tactical": value_tac_metrics,
                "value_calibration_macro": value_mac_metrics,
                "raw_milestone_reward": {
                    "all": distribution_metrics(reward_np, "all"),
                    "tactical": distribution_metrics(
                        reward_np, "all", mask=~macro_np
                    ),
                    "macro": distribution_metrics(reward_np, "all", mask=macro_np),
                },
                "reward": transition_nested,
                "episodes": episode_nested,
            }

            t_upd_start = time.perf_counter()
            update_lr_warmup_fraction = set_learning_rates()
            stats = ppo_update(
                model, opt_muon, opt_adam, ema, buf, advantages, returns, cfg, device
            )
            t_upd = time.perf_counter() - t_upd_start
            warmup_updates_done = min(
                cfg.lr_warmup_updates,
                warmup_updates_done + 1,
            )

            global_step += steps_per_update
            update_idx += 1
            sps = steps_per_update / max(1e-6, t_roll + t_upd)

            rec: dict[str, float] = {
                "update": float(update_idx),
                "step": float(global_step),
                "sps": float(sps),
                "t_roll": float(t_roll),
                "t_upd": float(t_upd),
                **token_packing_metrics,
                "ep_count": float(len(ep_wins)),
                "train_win_rate": float(np.mean(ep_wins)) if ep_wins else 0.0,
                "train_mean_ante": float(np.mean(ep_antes)) if ep_antes else 0.0,
                "train_mean_rounds": float(np.mean(ep_rounds)) if ep_rounds else 0.0,
                "train_mean_final_score": float(np.mean(ep_scores)) if ep_scores else 0.0,
                "train_max_score_observed": float(max_score_observed),
                "lr_muon": float(opt_muon.param_groups[0]["lr"]),
                "lr_adam": float(opt_adam.param_groups[0]["lr"]),
                "lr_scale": float(lr_scale),
                "lr_warmup_fraction": float(update_lr_warmup_fraction),
                "lr_warmup_updates_done": float(warmup_updates_done),
                **stats,
                **diagnostic_flat,
            }
            if loop_metric_count > 0:
                rec.update(
                    {
                        key: value / loop_metric_count
                        for key, value in loop_metric_sums.items()
                    }
                )
            if bp_buf is not None:
                rec["practice_count"] = float(len(practice_wins))
                rec["practice_win_rate"] = float(np.mean(practice_wins)) if practice_wins else 0.0
                rec.update(bp_buf.stats())

            eval_per_deck: dict[str, dict[str, float]] = {}
            eval_diagnostic: dict[str, Any] | None = None
            if not stop_requested and cfg.eval_every > 0 and update_idx % cfg.eval_every == 0:
                eval_stake = cfg.eval_stake if cfg.eval_stake is not None else cfg.stakes[0]
                if cfg.eval_all_decks and len(cfg.back_keys) > 1:
                    all_wins = 0
                    all_total = 0
                    all_antes: list[float] = []
                    all_rounds: list[float] = []
                    all_max_ante = 1
                    for bk in cfg.back_keys:
                        ev_b = evaluate_model(
                            ema.module,
                            split="DEV-500",
                            limit=cfg.eval_seeds,
                            back=bk,
                            stake=eval_stake,
                            batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                            num_threads=cfg.num_threads,
                            max_free_moves=cfg.max_free_moves,
                            max_steps=cfg.eval_max_steps,
                            endless=cfg.eval_endless,
                            zero_previews=cfg.zero_previews,
                            device=device,
                        )
                        all_wins += ev_b.win_ci.wins
                        all_total += ev_b.n_seeds
                        all_antes.append(ev_b.mean_ante)
                        all_rounds.append(ev_b.mean_rounds)
                        all_max_ante = max(all_max_ante, ev_b.max_ante)
                        deck_name = bk.removeprefix("b_")
                        eval_per_deck[deck_name] = {
                            "win_rate": ev_b.win_ci.rate,
                            "win_ci_low": ev_b.win_ci.low,
                            "win_ci_high": ev_b.win_ci.high,
                            "wins": float(ev_b.win_ci.wins),
                            "n_seeds": float(ev_b.n_seeds),
                            "mean_ante": ev_b.mean_ante,
                            "max_ante": float(ev_b.max_ante),
                            "mean_rounds": ev_b.mean_rounds,
                        }
                        print(
                            f"    [EVAL {deck_name}] {ev_b.win_ci.format_pct()} "
                            f"mean_ante={ev_b.mean_ante:.2f} max_ante={ev_b.max_ante} "
                            f"rounds={ev_b.mean_rounds:.2f}",
                            flush=True,
                        )
                    eval_wr = all_wins / max(1, all_total)
                    eval_ante = float(np.mean(all_antes))
                    eval_rounds = float(np.mean(all_rounds))
                    print(
                        f"  [EVAL EMA DEV-500 {len(cfg.back_keys)}decks S{eval_stake} "
                        f"n={all_total}] win={100 * eval_wr:.2f}% ({all_wins}/{all_total}) "
                        f"mean_ante={eval_ante:.2f} max_ante={all_max_ante} "
                        f"rounds={eval_rounds:.2f}",
                        flush=True,
                    )
                else:
                    ev = evaluate_model(
                        ema.module,
                        split="DEV-500",
                        limit=cfg.eval_seeds,
                        back=cfg.back_keys[0],
                        stake=eval_stake,
                        batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
                        num_threads=cfg.num_threads,
                        max_free_moves=cfg.max_free_moves,
                        max_steps=cfg.eval_max_steps,
                        endless=cfg.eval_endless,
                        zero_previews=cfg.zero_previews,
                        device=device,
                    )
                    eval_wr = ev.win_ci.rate
                    eval_ante = ev.mean_ante
                    eval_rounds = ev.mean_rounds
                    print(
                        f"  [EVAL EMA DEV-500 {cfg.back_keys[0]} S{eval_stake} n={ev.n_seeds}] "
                        f"win={ev.win_ci.format_pct()} "
                        f"mean_ante={ev.mean_ante:.2f} max_ante={ev.max_ante} "
                        f"rounds={ev.mean_rounds:.2f}",
                        flush=True,
                    )

                rec["eval_win_rate"] = eval_wr
                rec["eval_mean_ante"] = eval_ante
                rec["eval_mean_rounds"] = eval_rounds
                for deck_name, deck_metrics in eval_per_deck.items():
                    for metric_name, value in deck_metrics.items():
                        rec[f"eval_deck_{deck_name}_{metric_name}"] = float(value)
                eval_diagnostic = {
                    "split": "DEV-500",
                    "stake": float(eval_stake),
                    "n_decks": float(len(eval_per_deck)),
                    "aggregate": {
                        "win_rate": float(eval_wr),
                        "mean_ante": float(eval_ante),
                        "mean_rounds": float(eval_rounds),
                    },
                    "per_deck": eval_per_deck,
                }

                improved = _evaluation_improved(
                    eval_win_rate=eval_wr,
                    eval_mean_ante=eval_ante,
                    best_win_rate=best_win_rate,
                    best_mean_ante=best_eval_ante,
                    endless=cfg.endless,
                )
                if improved:
                    best_win_rate = eval_wr
                    best_eval_ante = eval_ante
                    evals_since_improve = 0
                    _save_ckpt(
                        run_dir / "best.pt",
                        model,
                        ema,
                        opt_muon,
                        opt_adam,
                        global_step,
                        update_idx,
                        best_win_rate,
                        mcfg,
                        run_dir=run_dir,
                        best_eval_ante=best_eval_ante,
                        evals_since_improve=evals_since_improve,
                        lr_scale=lr_scale,
                        warmup_updates_done=warmup_updates_done,
                    )
                else:
                    evals_since_improve += 1
                    if (
                        cfg.lr_plateau_patience > 0
                        and evals_since_improve >= cfg.lr_plateau_patience
                        and lr_scale > cfg.lr_min_scale + 1e-9
                    ):
                        lr_scale = max(cfg.lr_min_scale, lr_scale * 0.5)
                        evals_since_improve = 0
                        set_learning_rates()
                        print(
                            f"  [LR PLATEAU] Halving LR -> scale={lr_scale:.3f} "
                            f"(muon={cfg.lr_muon * lr_scale:.2e}, "
                            f"adam={cfg.lr_adam * lr_scale:.2e})",
                            flush=True,
                        )

                if cfg.save_eval_checkpoints:
                    _save_ckpt(
                        run_dir / f"eval-step-{global_step:012d}.pt",
                        model,
                        ema,
                        opt_muon,
                        opt_adam,
                        global_step,
                        update_idx,
                        best_win_rate,
                        mcfg,
                        run_dir=run_dir,
                        best_eval_ante=best_eval_ante,
                        evals_since_improve=evals_since_improve,
                        lr_scale=lr_scale,
                        warmup_updates_done=warmup_updates_done,
                    )

            if cfg.save_every > 0 and update_idx % cfg.save_every == 0:
                _save_ckpt(
                    run_dir / "latest.pt",
                    model,
                    ema,
                    opt_muon,
                    opt_adam,
                    global_step,
                    update_idx,
                    best_win_rate,
                    mcfg,
                    run_dir=run_dir,
                    best_eval_ante=best_eval_ante,
                    evals_since_improve=evals_since_improve,
                    lr_scale=lr_scale,
                    warmup_updates_done=warmup_updates_done,
                )

            if cfg.log_every > 0 and update_idx % cfg.log_every == 0:
                bp_str = ""
                if bp_buf is not None:
                    bp_str = (
                        f" | bp={int(rec['bp_size'])} "
                        f"p_win={100 * rec['practice_win_rate']:.1f}%"
                        f"(n={int(rec['practice_count'])})"
                    )
                print(
                    f"upd={update_idx:5d} step={global_step:10,d} sps={sps:6,.0f} "
                    f"(roll={t_roll:.2f}s upd={t_upd:.2f}s) | "
                    f"ante={rec['train_mean_ante']:.2f} rnd={rec['train_mean_rounds']:.2f} "
                    f"win={100 * rec['train_win_rate']:.1f}% (n={int(rec['ep_count'])}) | "
                    f"pg={stats['pg_loss']:+.4f} vf={stats['v_loss']:.3f} "
                    f"ret={rec['gae_return_mean']:+.3f} adv={rec['advantage_std']:.3f} "
                    f"val_ece={rec['value_ece']:.3f} "
                    f"kl={stats['approx_kl']:.4f} "
                    f"ent=({stats['ent_tac']:.2f}/{stats['ent_mac']:.2f}){bp_str}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                diagnostic_payload = {
                    "update": update_idx,
                    "step": global_step,
                    "optimization": {
                        "pg_loss": stats["pg_loss"],
                        "value_loss": stats["v_loss"],
                        "approx_kl": stats["approx_kl"],
                        "clip_frac": stats["clip_frac"],
                        "early_stop": stats["early_stop"],
                    },
                    "evaluation": eval_diagnostic,
                    **diagnostic_nested,
                }
                with diagnostics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(json_safe(diagnostic_payload), sort_keys=True) + "\n")
            last_metrics = rec

        _save_ckpt(
            run_dir / "latest.pt",
            model,
            ema,
            opt_muon,
            opt_adam,
            global_step,
            update_idx,
            best_win_rate,
            mcfg,
            run_dir=run_dir,
            best_eval_ante=best_eval_ante,
            evals_since_improve=evals_since_improve,
            lr_scale=lr_scale,
            warmup_updates_done=warmup_updates_done,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return last_metrics


def _save_ckpt(
    path: Path,
    model: Any,
    ema: ModelEMA,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    global_step: int,
    update_idx: int,
    best_win_rate: float,
    mcfg: ModelConfig,
    *,
    run_dir: Path | None = None,
    best_eval_ante: float = -1.0,
    evals_since_improve: int = 0,
    lr_scale: float = 1.0,
    warmup_updates_done: int = 0,
) -> None:
    raw_model = _unwrap_model(model)
    experiment_config = getattr(raw_model, "experiment_config", None)
    checkpoint_extra = {"experiment_config": experiment_config} if experiment_config else {}
    _atomic_torch_save(
        {
            "model": raw_model.state_dict(),
            "ema": ema.module.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "global_step": global_step,
            "update_idx": update_idx,
            "ema_updates": ema.num_updates,
            "best_win_rate": best_win_rate,
            "best_eval_ante": best_eval_ante,
            "evals_since_improve": evals_since_improve,
            "lr_scale": lr_scale,
            "warmup_updates_done": warmup_updates_done,
            "model_config": asdict(mcfg),
            "model_class": type(raw_model).__name__,
            "run_dir": str(run_dir.resolve()) if run_dir is not None else None,
            "resume_semantics": (
                "policy, EMA, optimizers, step, evaluation, plateau and LR-warmup state restored; "
                "environment trajectories and boss-practice buffer are resampled"
            ),
            **checkpoint_extra,
        },
        path,
    )


ALL_BACK_KEYS: tuple[str, ...] = (
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
)


def _parse_backs(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_BACK_KEYS
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_stakes(raw: str) -> tuple[int, ...]:
    if raw.strip().lower() == "all":
        return (1, 2, 3, 4, 5, 6, 7, 8)
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def build_train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Balatro Entity Transformer with SMDP PPO.")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument(
        "--backs",
        default="b_red",
        help="Comma-separated back keys or 'all'; each episode samples one randomly when multiple",
    )
    p.add_argument("--stakes", default="1", help="Comma-separated stakes 1..8 or 'all'")
    p.add_argument("--max-steps-per-ep", type=int, default=2500)
    p.add_argument("--max-free-moves", type=int, default=6)
    p.add_argument("--total-steps", type=int, default=1_048_576)
    p.add_argument("--minibatch-size", type=int, default=2048)
    p.add_argument("--microbatch-size", type=int, default=512)
    p.add_argument(
        "--microbatch-sizes",
        default=None,
        help="Comma-separated per-token-bucket microbatch sizes; omitted uses --microbatch-size",
    )
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam-tac", type=float, default=0.95)
    p.add_argument("--lam-mac", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--d-subset", type=int, default=64)
    p.add_argument("--lr-muon", type=float, default=1.0e-3)
    p.add_argument("--lr-adam", type=float, default=5.0e-4)
    p.add_argument("--lr-warmup-updates", type=int, default=0)
    p.add_argument("--vf-coef", type=float, default=1.0)
    p.add_argument("--ent-tac", type=float, default=0.003)
    p.add_argument("--ent-mac", type=float, default=0.005)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument(
        "--reward-mode",
        choices=("milestone", "win_only", "endless"),
        default="milestone",
    )
    p.add_argument("--endless", action="store_true")
    p.add_argument("--eval-endless", action="store_true")
    p.add_argument("--eval-max-steps", type=int, default=2500)
    p.add_argument("--zero-previews", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--run-dir", default="runs/default")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-seeds", type=int, default=64)
    p.add_argument("--eval-batch-envs", type=int, default=64)
    p.add_argument("--eval-stake", type=int, default=None)
    p.add_argument("--eval-all-decks", action="store_true")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--save-eval-checkpoints", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--boss-practice-prob", type=float, default=0.0)
    p.add_argument("--boss-practice-min-ante", type=int, default=5)
    p.add_argument("--boss-practice-capacity", type=int, default=4096)
    p.add_argument("--boss-practice-warmup", type=int, default=128)
    p.add_argument("--boss-practice-max-replays", type=int, default=12)
    p.add_argument("--boss-practice-capture-prob", type=float, default=0.35)
    p.add_argument("--lr-plateau-patience", type=int, default=0)
    p.add_argument("--lr-min-scale", type=float, default=0.125)
    return p


def train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Map every CLI training control to ``TrainConfig`` without hidden defaults."""
    return TrainConfig(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        rollout_steps=args.rollout_steps,
        back_keys=_parse_backs(args.backs),
        stakes=_parse_stakes(args.stakes),
        max_steps_per_ep=args.max_steps_per_ep,
        max_free_moves=args.max_free_moves,
        total_steps=args.total_steps,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        microbatch_sizes_by_token_bucket=(
            tuple(
                int(value)
                for value in getattr(args, "microbatch_sizes", "").split(",")
                if value.strip()
            )
            if getattr(args, "microbatch_sizes", None)
            else ()
        ),
        ppo_epochs=args.ppo_epochs,
        gamma=args.gamma,
        lam_tac=args.lam_tac,
        lam_mac=args.lam_mac,
        clip_eps=args.clip_eps,
        target_kl=args.target_kl,
        max_grad_norm=args.max_grad_norm,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        d_subset=args.d_subset,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        lr_warmup_updates=getattr(args, "lr_warmup_updates", 0),
        vf_coef=args.vf_coef,
        ent_coef_tac=args.ent_tac,
        ent_coef_mac=args.ent_mac,
        ema_decay=args.ema_decay,
        reward_mode=args.reward_mode,
        endless=getattr(args, "endless", False),
        zero_previews=args.zero_previews,
        compile=args.compile,
        run_dir=args.run_dir,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        eval_batch_envs=args.eval_batch_envs,
        eval_stake=args.eval_stake,
        eval_all_decks=args.eval_all_decks,
        eval_endless=getattr(args, "eval_endless", False),
        eval_max_steps=getattr(args, "eval_max_steps", 2500),
        save_every=args.save_every,
        save_eval_checkpoints=args.save_eval_checkpoints,
        seed=args.seed,
        resume=args.resume,
        init_checkpoint=getattr(args, "init_checkpoint", None),
        boss_practice_prob=args.boss_practice_prob,
        boss_practice_min_ante=args.boss_practice_min_ante,
        boss_practice_capacity=args.boss_practice_capacity,
        boss_practice_warmup=args.boss_practice_warmup,
        boss_practice_max_replays=args.boss_practice_max_replays,
        boss_practice_capture_prob=args.boss_practice_capture_prob,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_min_scale=args.lr_min_scale,
    )


def main() -> None:
    cfg = train_config_from_args(build_train_parser().parse_args())
    train(cfg)


if __name__ == "__main__":
    main()
