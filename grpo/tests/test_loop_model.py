"""Tests for parameter-identical adaptive latent recurrence."""

from __future__ import annotations

import torch

from prnt.env import ACTION_DIM, FastBalatroVecEnv
from prnt.loop_model import LoopBalatroEntityNet, LoopConfig
from prnt.model import BalatroEntityNet, ModelConfig


def _batch(device: torch.device, num_envs: int = 4) -> tuple[torch.Tensor, ...]:
    env = FastBalatroVecEnv(num_envs=num_envs, num_threads=2, seed=7)
    batch = env.reset()
    return (
        torch.from_numpy(batch.global_feats).to(device),
        torch.from_numpy(batch.tok_valid).to(device),
        torch.from_numpy(batch.tok_kind).to(device),
        torch.from_numpy(batch.tok_center).to(device),
        torch.from_numpy(batch.tok_slot).to(device),
        torch.from_numpy(batch.tok_feats).to(device),
        torch.from_numpy(batch.play_previews).to(device),
        torch.from_numpy(batch.action_mask).to(device),
    )


def test_loop_model_has_identical_parameters_and_one_loop_path() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=64, n_layers=4, n_heads=4, d_ff=128, d_subset=32)
    baseline = BalatroEntityNet(cfg).to(device).eval()
    looped = LoopBalatroEntityNet(cfg, LoopConfig(min_loops=1, max_loops=4)).to(device).eval()
    looped.load_state_dict(baseline.state_dict())

    baseline_sd = baseline.state_dict()
    looped_sd = looped.state_dict()
    assert baseline_sd.keys() == looped_sd.keys()
    assert all(baseline_sd[key].shape == looped_sd[key].shape for key in baseline_sd)
    assert sum(p.numel() for p in baseline.parameters()) == sum(
        p.numel() for p in looped.parameters()
    )

    batch = _batch(device)
    with torch.inference_mode():
        expected = baseline(*batch)
        actual = looped.forward_adaptive(*batch, min_loops=1, max_loops=1)
    for expected_tensor, actual_tensor in zip(expected, actual, strict=True):
        assert torch.allclose(actual_tensor, expected_tensor, atol=2e-5, rtol=2e-5)
    assert looped.last_loop_stats["loop_mean"] == 1.0
    assert looped.last_loop_stats["loop_1"] == 1.0


def test_adaptive_loop_count_is_bounded_and_backpropagates() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=64, n_layers=4, n_heads=4, d_ff=128, d_subset=32)
    model = LoopBalatroEntityNet(
        cfg,
        LoopConfig(
            min_loops=1,
            max_loops=4,
            kl_threshold=1.0e-3,
            entropy_threshold=0.10,
        ),
    ).to(device)
    batch = _batch(device)

    model.eval()
    with torch.inference_mode():
        forced = model.forward_adaptive(*batch, min_loops=2, max_loops=2)
    assert forced[0].shape == (4, ACTION_DIM)
    assert model.last_loop_stats["loop_mean"] == 2.0
    assert model.last_loop_stats["loop_min"] == 2.0
    assert model.last_loop_stats["loop_max"] == 2.0

    with torch.inference_mode():
        adaptive = model.forward_adaptive(*batch)
    assert adaptive[0].shape == (4, ACTION_DIM)
    assert 1.0 <= model.last_loop_stats["loop_mean"] <= 4.0
    assert 1.0 <= model.last_loop_stats["loop_min"] <= model.last_loop_stats["loop_max"] <= 4.0

    model.train()
    logits, v_tac, v_mac, v_tac_logits, v_mac_logits = model(*batch)
    loss = (
        torch.logsumexp(logits, dim=-1).mean()
        + v_tac.mean()
        + v_mac.mean()
        + v_tac_logits.mean() * 0.0
        + v_mac_logits.mean() * 0.0
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)


def test_loop_checkpoint_reload_preserves_outputs() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=32, n_layers=4, n_heads=2, d_ff=64, d_subset=16)
    loop_cfg = LoopConfig(min_loops=1, max_loops=3)
    model = LoopBalatroEntityNet(cfg, loop_cfg).to(device).eval()
    clone = LoopBalatroEntityNet(cfg, loop_cfg).to(device).eval()
    clone.load_state_dict(model.state_dict())
    batch = _batch(device)

    with torch.inference_mode():
        expected = model.forward_adaptive(*batch, min_loops=3, max_loops=3)
        actual = clone.forward_adaptive(*batch, min_loops=3, max_loops=3)
    for expected_tensor, actual_tensor in zip(expected, actual, strict=True):
        assert torch.allclose(actual_tensor, expected_tensor, atol=1e-6, rtol=1e-6)


def test_fixed_two_loop_forward_and_metadata() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=32, n_layers=4, n_heads=2, d_ff=64, d_subset=16)
    model = LoopBalatroEntityNet(
        cfg,
        LoopConfig(min_loops=2, max_loops=2),
    ).to(device).eval()
    batch = _batch(device)

    with torch.inference_mode():
        output = model(*batch)
    assert output[0].shape == (4, ACTION_DIM)
    assert model.is_fixed_depth
    assert model.last_loop_stats["loop_mean"] == 2.0
    assert model.last_loop_stats["loop_2"] == 1.0
    assert model.experiment_config["architecture"] == "fixed_latent_recurrence"
    assert model.experiment_config["fixed_loops"] == 2
