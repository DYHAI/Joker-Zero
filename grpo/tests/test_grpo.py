from __future__ import annotations

import torch

from prnt.env import FastBalatroVecEnv
from prnt.grpo import (
    EpisodeRolloutBuffer,
    _training_seed,
    episode_score,
    group_relative_advantages,
)


def test_group_relative_advantages_are_per_group() -> None:
    scores = torch.tensor([0.0, 1.0, 2.0, 10.0, 10.0, 10.0], dtype=torch.float32)
    advantages = group_relative_advantages(scores, 3)
    assert torch.allclose(advantages[:3].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(advantages[3:].mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[2] > advantages[0]
    assert advantages[3] == 0.0


def test_win_always_outranks_non_winning_progress() -> None:
    best_loss = episode_score(
        won=False,
        ante=8.0,
        rounds=24.0,
        win_weight=32.0,
        rounds_weight=1.0,
        ante_weight=0.25,
    )
    worst_win = episode_score(
        won=True,
        ante=8.0,
        rounds=24.0,
        win_weight=32.0,
        rounds_weight=1.0,
        ante_weight=0.25,
    )
    assert worst_win > best_loss


def test_training_seeds_are_deterministic_and_diverse() -> None:
    seeds = [_training_seed(index) for index in range(32)]
    assert seeds == [_training_seed(index) for index in range(32)]
    assert len(set(seeds)) == len(seeds)
    assert all(len(seed) == 8 for seed in seeds)
    assert all("0" not in seed for seed in seeds)


def test_rollout_buffer_casts_float32_previews_to_bfloat16() -> None:
    env = FastBalatroVecEnv(num_envs=2, num_threads=1, auto_reset=False)
    batch = env.reset(seeds=["AB12CD34", "AB12CD34"], backs=["b_red", "b_red"], stakes=[1, 1])
    buf = EpisodeRolloutBuffer(max_steps=1, num_envs=2)

    buf.store(0, torch.tensor([True, False]).numpy(), batch)

    assert buf.valid[0].tolist() == [True, False]
    assert buf.play_previews.dtype == torch.bfloat16
    assert torch.equal(buf.play_previews[0, 0], torch.from_numpy(batch.play_previews[0]))
