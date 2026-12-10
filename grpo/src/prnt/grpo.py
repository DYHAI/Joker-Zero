"""Trajectory-level Group Relative Policy Optimization (GRPO) for Balatro.

Each prompt is a fixed ``(deck, seed, White Stake)`` run.  A group contains
``group_size`` independent stochastic play-throughs from that exact state.  At
episode end, final run progress is scored and normalized within the group.  The
resulting group-relative scalar is used for every action in that trajectory.

There is no value critic, GAE, or bootstrap step.  The Entity Transformer policy
is optimized with the standard clipped relative-policy objective.
"""

from __future__ import annotations

import hashlib
import json
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
    FastBalatroVecEnv,
)
from prnt.evaluate import evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.ppo import ModelEMA, build_muon_adamw_optimizers
from prnt.seeds import BALATRO_SEED_ALPHABET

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


@dataclass(frozen=True)
class GRPOConfig:
    # Grouped environment
    decks: tuple[str, ...] = ALL_BACK_KEYS
    group_size: int = 8
    stake: int = 1
    max_steps_per_ep: int = 2500
    max_free_moves: int = 6
    num_threads: int = 16
    zero_previews: bool = False
    seed: int = 42

    # Group-relative run score.  A win always outranks a loss, while non-winning
    # groups still receive useful progress signal during the cold-start stage.
    win_weight: float = 32.0
    rounds_weight: float = 1.0
    ante_weight: float = 0.25
    advantage_clip: float = 5.0

    # Model
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    d_subset: int = 64

    # GRPO update
    total_decisions: int = 20_000_000
    grpo_epochs: int = 2
    minibatch_size: int = 4096
    microbatch_size: int = 512
    clip_eps: float = 0.2
    ent_coef: float = 0.003
    target_kl: float = 0.04
    max_grad_norm: float = 1.0
    lr_muon: float = 5.0e-4
    lr_adam: float = 2.5e-4
    ema_decay: float = 0.995

    # Evaluation, logging, and checkpoints
    run_dir: str = "runs/grpo-white-all"
    eval_every: int = 5
    eval_seeds: int = 8
    eval_batch_envs: int = 16
    save_every: int = 1
    resume: str | None = None
    stop_file: str | None = None
    compile: bool = False


class EpisodeRolloutBuffer:
    """CPU storage for one synchronous cycle of complete grouped trajectories."""

    def __init__(
        self,
        max_steps: int,
        num_envs: int,
        *,
        preview_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.max_steps = max_steps
        self.num_envs = num_envs
        shape = (max_steps, num_envs)

        self.global_feats = torch.zeros((*shape, D_GLOBAL), dtype=torch.float32)
        self.tok_valid = torch.zeros((*shape, MAX_TOKENS), dtype=torch.bool)
        self.tok_kind = torch.zeros((*shape, MAX_TOKENS), dtype=torch.int16)
        self.tok_center = torch.zeros((*shape, MAX_TOKENS), dtype=torch.int16)
        self.tok_slot = torch.full((*shape, MAX_TOKENS), -1, dtype=torch.int16)
        self.tok_feats = torch.zeros((*shape, MAX_TOKENS, D_TOKEN), dtype=torch.float32)
        self.play_previews = torch.zeros(
            (*shape, NUM_SUBSETS, D_PREVIEW), dtype=preview_dtype
        )
        self.action_mask = torch.zeros((*shape, ACTION_DIM), dtype=torch.bool)
        self.actions = torch.zeros(shape, dtype=torch.int64)
        self.log_probs = torch.zeros(shape, dtype=torch.float32)
        self.valid = torch.zeros(shape, dtype=torch.bool)

    def store(self, t: int, active: np.ndarray, batch: Any) -> None:
        """Copy the current observation rows for active envs into time row ``t``."""
        if not bool(active.any()):
            return
        for name in (
            "global_feats",
            "tok_valid",
            "tok_kind",
            "tok_center",
            "tok_slot",
            "tok_feats",
            "play_previews",
            "action_mask",
        ):
            destination = getattr(self, name)
            source = torch.from_numpy(
                np.asarray(getattr(batch, name)[active])
            )
            if source.dtype != destination.dtype:
                source = source.to(destination.dtype)
            destination[t, active] = source
        self.valid[t, active] = True


def episode_score(
    *,
    won: bool,
    ante: float,
    rounds: float,
    win_weight: float,
    rounds_weight: float,
    ante_weight: float,
) -> float:
    """Final-run score used only for group-relative ranking."""
    return float(
        win_weight * float(won)
        + rounds_weight * float(rounds)
        + ante_weight * max(0.0, float(ante) - 1.0)
    )


def group_relative_advantages(
    scores: torch.Tensor,
    group_size: int,
    *,
    clip: float = 5.0,
) -> torch.Tensor:
    """Normalize scores inside each fixed-initial-state group."""
    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if group_size < 2:
        raise ValueError("group_size must be >= 2")
    if scores.numel() % group_size != 0:
        raise ValueError("number of scores must be divisible by group_size")

    grouped = scores.reshape(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
    advantages = ((grouped - mean) / std).clamp(-clip, clip)
    return advantages.reshape(-1)


def _unwrap_model(model: Any) -> BalatroEntityNet:
    return getattr(model, "_orig_mod", model)


def _policy_logits(
    model: Any,
    global_feats: torch.Tensor,
    tok_valid: torch.Tensor,
    tok_kind: torch.Tensor,
    tok_center: torch.Tensor,
    tok_slot: torch.Tensor,
    tok_feats: torch.Tensor,
    play_previews: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    logits, _, _, _, _ = model(
        global_feats,
        tok_valid,
        tok_kind,
        tok_center,
        tok_slot,
        tok_feats,
        play_previews,
        action_mask,
    )
    return logits


def _check_group_initial_states(env: FastBalatroVecEnv, group_size: int) -> None:
    for start in range(0, env.num_envs, group_size):
        hashes = {env.state_hash(i) for i in range(start, start + group_size)}
        if len(hashes) != 1:
            raise RuntimeError(
                f"GRPO group {start // group_size} did not reset to one identical initial state"
            )


def grpo_update(
    model: Any,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    ema: ModelEMA,
    buf: EpisodeRolloutBuffer,
    advantages_by_env: torch.Tensor,
    cfg: GRPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """Apply the value-free clipped GRPO objective to one grouped episode cycle."""
    raw_model = _unwrap_model(model)
    t_steps, n_envs = buf.valid.shape
    flat_valid = buf.valid.reshape(-1)
    flat_indices = torch.nonzero(flat_valid, as_tuple=False).squeeze(1)
    if flat_indices.numel() == 0:
        raise RuntimeError("GRPO rollout contains no decisions")

    lengths = buf.valid.sum(dim=0).float()
    if bool((lengths <= 0).any()):
        raise RuntimeError("every grouped environment must contribute at least one decision")

    flat_global = buf.global_feats.reshape(t_steps * n_envs, D_GLOBAL)
    flat_tok_valid = buf.tok_valid.reshape(t_steps * n_envs, MAX_TOKENS)
    flat_tok_kind = buf.tok_kind.reshape(t_steps * n_envs, MAX_TOKENS)
    flat_tok_center = buf.tok_center.reshape(t_steps * n_envs, MAX_TOKENS)
    flat_tok_slot = buf.tok_slot.reshape(t_steps * n_envs, MAX_TOKENS)
    flat_tok_feats = buf.tok_feats.reshape(t_steps * n_envs, MAX_TOKENS, D_TOKEN)
    flat_previews = buf.play_previews.reshape(t_steps * n_envs, NUM_SUBSETS, D_PREVIEW)
    flat_masks = buf.action_mask.reshape(t_steps * n_envs, ACTION_DIM)
    flat_actions = buf.actions.reshape(-1)
    flat_old_log_probs = buf.log_probs.reshape(-1)

    # Env index doubles as trajectory id because each env contributes one run per cycle.
    flat_traj_ids = torch.arange(n_envs, dtype=torch.int64).repeat(t_steps)
    traj_ids = flat_traj_ids[flat_indices]
    actions = flat_actions[flat_indices]
    old_log_probs = flat_old_log_probs[flat_indices]
    advantages = advantages_by_env[traj_ids]
    # Standard trajectory-level GRPO averages over all actions in each run, then
    # equally over runs.  These weights implement that without padding.
    token_weights = 1.0 / lengths[traj_ids]

    pg_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    clip_fracs: list[float] = []
    early_stopped = False
    total_tokens = int(flat_indices.numel())
    mb = min(cfg.minibatch_size, total_tokens)
    micro = min(cfg.microbatch_size, mb)

    model.train()
    for _epoch in range(cfg.grpo_epochs):
        perm = torch.randperm(total_tokens)
        for start in range(0, total_tokens, mb):
            mb_idx = perm[start : start + mb]
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            mb_pg = 0.0
            mb_ent = 0.0
            mb_kl = 0.0
            mb_clip = 0.0

            for m_start in range(0, mb_idx.numel(), micro):
                sel = mb_idx[m_start : m_start + micro]
                flat_sel = flat_indices[sel]
                w = token_weights[sel].to(device)
                w_sum = w.sum().clamp_min(1e-8)

                g = flat_global[flat_sel].to(device)
                tv = flat_tok_valid[flat_sel].to(device)
                tk = flat_tok_kind[flat_sel].to(device)
                tc = flat_tok_center[flat_sel].to(device)
                ts = flat_tok_slot[flat_sel].to(device)
                tf = flat_tok_feats[flat_sel].to(device)
                pr = flat_previews[flat_sel].to(device)
                mk = flat_masks[flat_sel].to(device)
                act = actions[sel].to(device)
                old_lp = old_log_probs[sel].to(device)
                adv = advantages[sel].to(device)

                logits = _policy_logits(model, g, tv, tk, tc, ts, tf, pr, mk)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                new_lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
                entropy = -(probs * log_probs.clamp_min(-100.0)).sum(dim=-1)

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                surrogate = torch.minimum(
                    ratio * adv,
                    ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv,
                )

                weighted_pg = ((-surrogate) * w).sum() / w_sum
                weighted_entropy = (entropy * w).sum() / w_sum
                loss = weighted_pg - cfg.ent_coef * weighted_entropy
                loss.backward()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio)
                    mb_pg += float(weighted_pg.item()) * int(sel.numel())
                    mb_ent += float(weighted_entropy.item()) * int(sel.numel())
                    mb_kl += float(approx_kl.mean().item()) * int(sel.numel())
                    clipped = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                    mb_clip += float(clipped.item()) * int(sel.numel())

            denominator = int(mb_idx.numel())
            approx_kl = mb_kl / denominator
            if cfg.target_kl > 0.0 and approx_kl > 1.5 * cfg.target_kl:
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                early_stopped = True
                break

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.max_grad_norm)
            opt_muon.step()
            opt_adam.step()
            ema.update(raw_model)

            pg_losses.append(mb_pg / denominator)
            entropies.append(mb_ent / denominator)
            kls.append(approx_kl)
            clip_fracs.append(mb_clip / denominator)

        if early_stopped:
            break

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "early_stop": 1.0 if early_stopped else 0.0,
    }


def _training_seed(cycle: int) -> str:
    """Return a deterministic 8-character seed disjoint by construction from fixed splits."""
    digest = hashlib.sha256(f"balatro-ai:grpo-train:v1:{cycle}".encode()).digest()
    value = int.from_bytes(digest[:8], "big")
    chars: list[str] = []
    for _ in range(8):
        value, remainder = divmod(value, len(BALATRO_SEED_ALPHABET))
        chars.append(BALATRO_SEED_ALPHABET[remainder])
    return "".join(chars)


def _save_checkpoint(
    path: Path,
    model: Any,
    ema: ModelEMA,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    *,
    global_decisions: int,
    update_idx: int,
    best_win_rate: float,
    mcfg: ModelConfig,
    cfg: GRPOConfig,
) -> None:
    checkpoint = {
        "algorithm": "GRPO",
        "model": _unwrap_model(model).state_dict(),
        "ema": ema.module.state_dict(),
        "opt_muon": opt_muon.state_dict(),
        "opt_adam": opt_adam.state_dict(),
        "global_step": global_decisions,
        "update_idx": update_idx,
        "ema_updates": ema.num_updates,
        "best_win_rate": best_win_rate,
        "model_config": asdict(mcfg),
        "grpo_config": asdict(cfg),
    }
    torch.save(checkpoint, path)


def _load_resume(
    path: str,
    model: BalatroEntityNet,
    ema: ModelEMA,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, float]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(
        {key.removeprefix("_orig_mod."): value for key, value in checkpoint["model"].items()}
    )
    ema.module.load_state_dict(
        {key.removeprefix("_orig_mod."): value for key, value in checkpoint["ema"].items()}
    )
    opt_muon.load_state_dict(checkpoint["opt_muon"])
    opt_adam.load_state_dict(checkpoint["opt_adam"])
    ema.num_updates = int(checkpoint.get("ema_updates", checkpoint.get("update_idx", 0)))
    return (
        int(checkpoint.get("global_step", 0)),
        int(checkpoint.get("update_idx", 0)),
        float(checkpoint.get("best_win_rate", -1.0)),
    )


def _evaluate_all_decks(
    model: BalatroEntityNet,
    cfg: GRPOConfig,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    per_deck: dict[str, dict[str, float]] = {}
    total_wins = 0
    total_games = 0
    all_antes: list[float] = []
    all_rounds: list[float] = []
    max_ante = 1

    for deck in cfg.decks:
        result = evaluate_model(
            model,
            split="DEV-500",
            limit=cfg.eval_seeds,
            back=deck,
            stake=cfg.stake,
            batch_envs=min(cfg.eval_batch_envs, cfg.eval_seeds),
            num_threads=cfg.num_threads,
            max_free_moves=cfg.max_free_moves,
            zero_previews=cfg.zero_previews,
            device=device,
        )
        per_deck[deck] = {
            "wins": float(result.win_ci.wins),
            "games": float(result.n_seeds),
            "win_rate": float(result.win_ci.rate),
            "mean_ante": float(result.mean_ante),
            "mean_rounds": float(result.mean_rounds),
            "max_ante": float(result.max_ante),
        }
        total_wins += result.win_ci.wins
        total_games += result.n_seeds
        all_antes.append(result.mean_ante)
        all_rounds.append(result.mean_rounds)
        max_ante = max(max_ante, result.max_ante)

    aggregate = {
        "wins": float(total_wins),
        "games": float(total_games),
        "win_rate": total_wins / max(1, total_games),
        "mean_ante": float(np.mean(all_antes)),
        "mean_rounds": float(np.mean(all_rounds)),
        "max_ante": float(max_ante),
    }
    return per_deck, aggregate


def train(cfg: GRPOConfig) -> dict[str, float]:
    """Train all requested decks on White Stake with trajectory-level GRPO."""
    if cfg.group_size < 2:
        raise ValueError("group_size must be >= 2")
    if not cfg.decks:
        raise ValueError("at least one deck is required")
    unknown = sorted(set(cfg.decks).difference(ALL_BACK_KEYS))
    if unknown:
        raise ValueError(f"unknown decks: {unknown}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")

    mcfg = ModelConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        d_subset=cfg.d_subset,
        value_min=-0.5,
        value_max=8.2,
    )
    raw_model = BalatroEntityNet(mcfg).to(device)
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        raw_model, lr_muon=cfg.lr_muon, lr_adam=cfg.lr_adam
    )
    ema = ModelEMA(raw_model, decay=cfg.ema_decay)

    global_decisions = 0
    update_idx = 0
    best_win_rate = -1.0
    best_mean_rounds = -1.0
    if cfg.resume:
        global_decisions, update_idx, best_win_rate = _load_resume(
            cfg.resume, raw_model, ema, opt_muon, opt_adam, device
        )

    model: Any = torch.compile(raw_model) if cfg.compile else raw_model
    num_envs = len(cfg.decks) * cfg.group_size
    back_assignments = [deck for deck in cfg.decks for _ in range(cfg.group_size)]
    env = FastBalatroVecEnv(
        num_envs=num_envs,
        back_keys=list(cfg.decks),
        stakes=[cfg.stake],
        seed=cfg.seed,
        num_threads=cfg.num_threads,
        max_steps=cfg.max_steps_per_ep,
        max_free_moves=cfg.max_free_moves,
        reward_mode="milestone",
        zero_previews=cfg.zero_previews,
        auto_reset=False,
    )
    buf = EpisodeRolloutBuffer(cfg.max_steps_per_ep, num_envs)

    metrics_path = run_dir / "metrics.jsonl"
    eval_history_path = run_dir / "evaluations.jsonl"
    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\n[signal] Received {signum}; finishing this grouped episode cycle "
                "before saving a clean checkpoint...",
                flush=True,
            )

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    n_params = sum(parameter.numel() for parameter in raw_model.parameters())
    print(
        f"Training GRPO ({n_params:,} actor params) on {device} | decks={len(cfg.decks)} "
        f"group={cfg.group_size} envs={num_envs} stake={cfg.stake} "
        f"max_steps={cfg.max_steps_per_ep}",
        flush=True,
    )

    last_metrics: dict[str, float] = {}
    try:
        while global_decisions < cfg.total_decisions and not stop_requested:
            if cfg.stop_file and Path(cfg.stop_file).exists():
                print(f"Stop file found: {cfg.stop_file}", flush=True)
                break

            cycle = update_idx
            seed = _training_seed(cycle)
            batch = env.reset(
                seeds=[seed] * num_envs,
                backs=back_assignments,
                stakes=[cfg.stake] * num_envs,
            )
            _check_group_initial_states(env, cfg.group_size)

            buf.valid.zero_()
            active = np.ones(num_envs, dtype=np.bool_)
            finished = np.zeros(num_envs, dtype=np.bool_)
            won = np.zeros(num_envs, dtype=np.bool_)
            ante = np.ones(num_envs, dtype=np.float32)
            rounds = np.zeros(num_envs, dtype=np.float32)
            episode_returns = np.zeros(num_envs, dtype=np.float32)
            t_collect_start = time.perf_counter()
            used_steps = 0

            model.eval()
            with torch.inference_mode():
                for t in range(cfg.max_steps_per_ep):
                    active_idx = np.flatnonzero(active)
                    if active_idx.size == 0:
                        break
                    if not bool(batch.action_mask[active_idx].any(axis=1).all()):
                        raise RuntimeError(f"empty action mask at grouped collection step {t}")

                    buf.store(t, active, batch)
                    g = torch.from_numpy(batch.global_feats[active_idx]).to(device)
                    tv = torch.from_numpy(batch.tok_valid[active_idx]).to(device)
                    tk = torch.from_numpy(batch.tok_kind[active_idx]).to(device)
                    tc = torch.from_numpy(batch.tok_center[active_idx]).to(device)
                    ts = torch.from_numpy(batch.tok_slot[active_idx]).to(device)
                    tf = torch.from_numpy(batch.tok_feats[active_idx]).to(device)
                    pr = torch.from_numpy(batch.play_previews[active_idx]).to(device)
                    mk = torch.from_numpy(batch.action_mask[active_idx]).to(device)

                    logits = _policy_logits(model, g, tv, tk, tc, ts, tf, pr, mk)
                    log_probs = F.log_softmax(logits, dim=-1)
                    action_t = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
                    action_lp = log_probs.gather(-1, action_t.unsqueeze(-1)).squeeze(-1)
                    actions = np.zeros(num_envs, dtype=np.int64)
                    actions[active_idx] = action_t.cpu().numpy()
                    if not bool(batch.action_mask[active_idx, actions[active_idx]].all()):
                        raise RuntimeError("sampled an illegal action despite action masking")

                    buf.actions[t, active_idx] = action_t.cpu()
                    buf.log_probs[t, active_idx] = action_lp.cpu()
                    batch = env.step(actions)
                    episode_returns[active_idx] += batch.rewards[active_idx]
                    newly_done = active & (batch.terminated | batch.truncated)
                    if bool(newly_done.any()):
                        done_idx = np.flatnonzero(newly_done)
                        finished[done_idx] = True
                        won[done_idx] = batch.ep_won[done_idx]
                        ante[done_idx] = batch.ep_ante[done_idx]
                        rounds[done_idx] = batch.ep_rounds[done_idx]
                    active &= ~newly_done
                    used_steps = t + 1

            if not bool(finished.all()):
                raise RuntimeError(
                    f"grouped cycle ended with {int((~finished).sum())} unfinished environments"
                )

            t_collect = time.perf_counter() - t_collect_start
            scores = torch.tensor(
                [
                    episode_score(
                        won=bool(won[i]),
                        ante=float(ante[i]),
                        rounds=float(rounds[i]),
                        win_weight=cfg.win_weight,
                        rounds_weight=cfg.rounds_weight,
                        ante_weight=cfg.ante_weight,
                    )
                    for i in range(num_envs)
                ],
                dtype=torch.float32,
            )
            advantages = group_relative_advantages(
                scores, cfg.group_size, clip=cfg.advantage_clip
            )

            t_update_start = time.perf_counter()
            update_stats = grpo_update(
                model, opt_muon, opt_adam, ema, buf, advantages, cfg, device
            )
            t_update = time.perf_counter() - t_update_start

            decisions = int(buf.valid.sum().item())
            global_decisions += decisions
            update_idx += 1
            sps = decisions / max(1e-6, t_collect + t_update)

            per_deck_train: dict[str, dict[str, float]] = {}
            for deck_idx, deck in enumerate(cfg.decks):
                lo = deck_idx * cfg.group_size
                hi = lo + cfg.group_size
                per_deck_train[deck] = {
                    "win_rate": float(won[lo:hi].mean()),
                    "mean_ante": float(ante[lo:hi].mean()),
                    "mean_rounds": float(rounds[lo:hi].mean()),
                }

            rec: dict[str, Any] = {
                "update": float(update_idx),
                "global_decisions": float(global_decisions),
                "train_seed": seed,
                "env_steps_longest": float(used_steps),
                "decisions": float(decisions),
                "sps": float(sps),
                "t_collect": float(t_collect),
                "t_update": float(t_update),
                "episodes": float(num_envs),
                "train_win_rate": float(won.mean()),
                "train_mean_ante": float(ante.mean()),
                "train_mean_rounds": float(rounds.mean()),
                "train_mean_env_return": float(episode_returns.mean()),
                "advantage_mean": float(advantages.mean()),
                "advantage_std": float(advantages.std(unbiased=False)),
                "zero_advantage_groups": float(
                    (advantages.reshape(-1, cfg.group_size).std(dim=1, unbiased=False) < 1e-7)
                    .sum()
                    .item()
                ),
                **update_stats,
            }
            rec["per_deck_train"] = per_deck_train

            if cfg.eval_every > 0 and update_idx % cfg.eval_every == 0 and not stop_requested:
                per_deck_eval, eval_agg = _evaluate_all_decks(ema.module, cfg, device)
                rec["eval"] = eval_agg
                rec["per_deck_eval"] = per_deck_eval
                eval_record = {
                    "update": update_idx,
                    "global_decisions": global_decisions,
                    "aggregate": eval_agg,
                    "per_deck": per_deck_eval,
                }
                with eval_history_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(eval_record) + "\n")
                improved = (eval_agg["win_rate"] > best_win_rate) or (
                    eval_agg["win_rate"] == best_win_rate
                    and eval_agg["mean_rounds"] > best_mean_rounds
                )
                if improved:
                    best_win_rate = eval_agg["win_rate"]
                    best_mean_rounds = eval_agg["mean_rounds"]
                    _save_checkpoint(
                        run_dir / "best.pt",
                        model,
                        ema,
                        opt_muon,
                        opt_adam,
                        global_decisions=global_decisions,
                        update_idx=update_idx,
                        best_win_rate=best_win_rate,
                        mcfg=mcfg,
                        cfg=cfg,
                    )
                print(
                    f"  [EVAL EMA dev n={int(eval_agg['games'])}] "
                    f"win={100 * eval_agg['win_rate']:.1f}% "
                    f"ante={eval_agg['mean_ante']:.2f} rounds={eval_agg['mean_rounds']:.2f} "
                    f"best={100 * best_win_rate:.1f}%",
                    flush=True,
                )

            if cfg.save_every > 0 and update_idx % cfg.save_every == 0:
                _save_checkpoint(
                    run_dir / "latest.pt",
                    model,
                    ema,
                    opt_muon,
                    opt_adam,
                    global_decisions=global_decisions,
                    update_idx=update_idx,
                    best_win_rate=best_win_rate,
                    mcfg=mcfg,
                    cfg=cfg,
                )

            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec) + "\n")

            deck_win_rates = [values["win_rate"] for values in per_deck_train.values()]
            print(
                f"cycle={update_idx:5d} seed={seed} decisions={global_decisions:10,d} "
                f"sps={sps:6,.0f} (roll={t_collect:.1f}s upd={t_update:.1f}s) | "
                f"win={100 * rec['train_win_rate']:.1f}% "
                f"deck_win_range={100 * min(deck_win_rates):.0f}-"
                f"{100 * max(deck_win_rates):.0f}% "
                f"ante={rec['train_mean_ante']:.2f} rnd={rec['train_mean_rounds']:.2f} | "
                f"pg={rec['pg_loss']:+.4f} kl={rec['approx_kl']:.4f} "
                f"ent={rec['entropy']:.2f} zero_group={int(rec['zero_advantage_groups'])}",
                flush=True,
            )
            last_metrics = {
                key: float(value)
                for key, value in rec.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }

        _save_checkpoint(
            run_dir / "latest.pt",
            model,
            ema,
            opt_muon,
            opt_adam,
            global_decisions=global_decisions,
            update_idx=update_idx,
            best_win_rate=best_win_rate,
            mcfg=mcfg,
            cfg=cfg,
        )
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        signal.signal(signal.SIGINT, previous_sigint)

    return last_metrics
