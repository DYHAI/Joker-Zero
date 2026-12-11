"""Tests for the Entity Transformer, two-timescale GAE, Muon+AdamW, PPO update, and evaluation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import prnt.train as train_module
from prnt.env import (
    ACT_ENTITY_ACTION_START,
    ACTION_DIM,
    KIND_HAND,
    MAX_TOKENS,
    NUM_ENTITY_ACTION_TYPES,
    FastBalatroVecEnv,
)
from prnt.evaluate import FastEvalResult, evaluate_model
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.ppo import (
    ModelEMA,
    build_muon_adamw_optimizers,
    compute_two_timescale_gae,
)
from prnt.seeds import wilson_ci
from prnt.train import (
    RolloutBuffer,
    TrainConfig,
    _token_bucket_microbatches,
    ppo_update,
    train,
    validate_train_config,
)


def test_train_config_validation_rejects_inconsistent_schedules() -> None:
    validate_train_config(TrainConfig())
    with pytest.raises(ValueError, match="positive multiple"):
        validate_train_config(replace(TrainConfig(), total_steps=1_000_000))
    with pytest.raises(ValueError, match="PPO epochs"):
        validate_train_config(replace(TrainConfig(), ppo_epochs=0))
    with pytest.raises(ValueError, match="supported decks"):
        validate_train_config(replace(TrainConfig(), back_keys=("b_unknown",)))
    with pytest.raises(ValueError, match="one entry per token length bucket"):
        validate_train_config(replace(TrainConfig(), microbatch_sizes_by_token_bucket=(128,)))
    with pytest.raises(ValueError, match="lr_warmup_updates"):
        validate_train_config(replace(TrainConfig(), lr_warmup_updates=-1))


def test_entity_action_logits_use_action_major_rust_layout() -> None:
    token_major = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    flattened = BalatroEntityNet._flatten_entity_action_logits(token_major)
    assert flattened.shape == (2, 12)
    for batch in range(2):
        for action_type in range(4):
            for token_index in range(3):
                assert (
                    flattened[batch, action_type * 3 + token_index]
                    == token_major[batch, token_index, action_type]
                )


def test_entity_action_head_is_wired_to_rust_action_ids() -> None:
    class MarkerHead(torch.nn.Module):
        def forward(self, values: torch.Tensor) -> torch.Tensor:
            tokens = values.shape[1]
            token_ids = torch.arange(tokens, device=values.device).view(1, tokens, 1)
            action_ids = torch.arange(
                NUM_ENTITY_ACTION_TYPES,
                device=values.device,
            ).view(1, 1, -1)
            return (token_ids * NUM_ENTITY_ACTION_TYPES + action_ids).expand(
                values.shape[0],
                -1,
                -1,
            )

    model = BalatroEntityNet(
        ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32)
    ).eval()
    env = FastBalatroVecEnv(num_envs=2, num_threads=1, seed=3)
    batch = env.reset()
    model.entity_action_head = MarkerHead()
    with torch.no_grad():
        cls, ent = model.encode(
            torch.from_numpy(batch.global_feats),
            torch.from_numpy(batch.tok_valid),
            torch.from_numpy(batch.tok_kind),
            torch.from_numpy(batch.tok_center),
            torch.from_numpy(batch.tok_slot),
            torch.from_numpy(batch.tok_feats),
        )
        logits, _, _, _, _ = model._apply_heads(
            cls,
            ent,
            torch.from_numpy(batch.tok_valid),
            torch.from_numpy(batch.tok_kind),
            torch.from_numpy(batch.play_previews),
            torch.ones((2, ACTION_DIM), dtype=torch.bool),
        )
    entity_logits = logits[
        :,
        ACT_ENTITY_ACTION_START : ACT_ENTITY_ACTION_START
        + NUM_ENTITY_ACTION_TYPES * MAX_TOKENS,
    ]
    expected = (
        torch.arange(MAX_TOKENS).view(MAX_TOKENS, 1) * NUM_ENTITY_ACTION_TYPES
        + torch.arange(NUM_ENTITY_ACTION_TYPES).view(1, NUM_ENTITY_ACTION_TYPES)
    ).transpose(0, 1).float()
    assert torch.equal(entity_logits, expected.unsqueeze(0).expand(2, -1, -1).reshape(2, -1))


def test_token_bucket_microbatches_group_before_slicing() -> None:
    indices = torch.tensor([0, 1, 2, 3, 4, 5])
    buckets = torch.tensor([0, 1, 0, 2, 1, 0])
    sizes = (2, 1, 2) + (8,) * 11
    chunks = _token_bucket_microbatches(indices, buckets, sizes)
    assert [chunk.tolist() for chunk in chunks] == [[0, 2], [5], [1], [4], [3]]


def test_ppo_update_handles_mixed_dynamic_buckets() -> None:
    device = torch.device("cpu")
    model = BalatroEntityNet(
        ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_subset=16)
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        model,
        lr_muon=1e-4,
        lr_adam=1e-4,
    )
    ema = ModelEMA(model, decay=0.99)
    lengths = (11, 15, 23, 47, 95, 127)
    buf = RolloutBuffer(1, len(lengths), pin_memory=False)
    buf.global_feats[0, :, 0] = 1.0
    for env_index, active in enumerate(lengths):
        buf.tok_valid[0, env_index, :active] = True
        buf.tok_kind[0, env_index, :active] = KIND_HAND
        buf.tok_center[0, env_index, :active] = 1
        buf.tok_slot[0, env_index, :active] = torch.arange(active)
        buf.action_mask[0, env_index, 0] = True

    cfg = TrainConfig(
        minibatch_size=len(lengths),
        microbatch_size=6,
        microbatch_sizes_by_token_bucket=(1,) * 14,
        ppo_epochs=1,
        target_kl=0.0,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
    )
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        torch.zeros((1, len(lengths))),
        torch.zeros((1, len(lengths))),
        cfg,
        device,
    )
    assert stats["microbatch_effective_min"] == 1
    assert stats["microbatch_effective_mean"] == 1


def test_two_timescale_smdp_gae_skips_in_blind_decay() -> None:
    """Shop decision before a 20-step blind must see win reward with zero tactical decay."""
    t_steps = 22
    # Step 0: Shop (macro)
    # Steps 1..20: Playing blind (tactical, 20 steps), winning +4.0 on step 20
    # Step 21: RoundEval / Shop (macro, done)
    rewards = torch.zeros((t_steps, 1))
    rewards[20, 0] = 4.0  # Blind won inside tactical chain!
    dones = torch.zeros((t_steps, 1), dtype=torch.bool)
    dones[21, 0] = True
    is_macro = torch.zeros((t_steps, 1), dtype=torch.bool)
    is_macro[0, 0] = True
    is_macro[21, 0] = True

    v_tac = torch.zeros((t_steps, 1))
    v_mac = torch.zeros((t_steps, 1))
    next_v_tac = torch.zeros(1)
    next_v_mac = torch.zeros(1)
    next_is_macro = torch.zeros(1, dtype=torch.bool)

    adv, ret = compute_two_timescale_gae(
        rewards,
        dones,
        is_macro,
        v_tac,
        v_mac,
        next_v_tac,
        next_v_mac,
        next_is_macro,
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
    )

    # Under standard single-timescale GAE, step 0 would get 4.0 * 0.95^20 = 1.43.
    # Under Two-Timescale SMDP GAE, step 0 gets the FULL +4.0 accumulated into R_0
    assert abs(float(adv[0, 0]) - 4.0) < 1e-5
    assert abs(float(ret[0, 0]) - 4.0) < 1e-5
    # Tactical step 20 gets +4.0 directly; step 19 gets 4.0 * 0.95.
    assert abs(float(adv[20, 0]) - 4.0) < 1e-5
    assert abs(float(adv[19, 0]) - 3.8) < 1e-5


def test_tactical_gae_cuts_and_bootstraps_at_macro_boundary() -> None:
    """Tactical GAE inside blind 1 must bootstrap from the shop's v_mac, not leak blind 2's GAE."""
    # Step 0: Tactical (final play of blind 1, earns +0.02)
    # Step 1: Macro (Shop, v_mac = 1.5)
    # Step 2: Tactical (blind 2, earns +4.0, done)
    rewards = torch.tensor([[0.02], [0.0], [4.0]])
    dones = torch.tensor([[False], [False], [True]])
    is_macro = torch.tensor([[False], [True], [False]])
    v_tac = torch.tensor([[0.5], [0.0], [1.0]])
    v_mac = torch.tensor([[0.0], [1.5], [0.0]])

    adv, ret = compute_two_timescale_gae(
        rewards,
        dones,
        is_macro,
        v_tac,
        v_mac,
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1, dtype=torch.bool),
        gamma=1.0,
        lam_tac=0.95,
        lam_mac=0.95,
    )

    # Step 0 bootstraps cleanly from v_mac[1] = 1.5 -> delta = 0.02 + 1.5 - 0.5 = 1.02
    assert abs(float(adv[0, 0]) - 1.02) < 1e-5
    assert abs(float(ret[0, 0]) - 1.52) < 1e-5
    # Macro step 1 accumulates blind 2's +4.0 -> adv = 4.0 - 1.5 = 2.5
    assert abs(float(adv[1, 0]) - 2.5) < 1e-5


def test_two_timescale_gae_isolates_consecutive_episodes() -> None:
    rewards = torch.tensor([[1.0], [2.0], [100.0], [3.0]])
    dones = torch.tensor([[False], [True], [False], [True]])
    is_macro = torch.tensor([[False], [True], [False], [False]])
    zeros = torch.zeros_like(rewards)

    adv, ret = compute_two_timescale_gae(
        rewards,
        dones,
        is_macro,
        zeros,
        zeros,
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1, dtype=torch.bool),
    )

    expected = torch.tensor([1.0, 2.0, 102.85, 3.0])
    assert torch.allclose(adv[:, 0], expected)
    assert torch.allclose(ret[:, 0], expected)


def test_entity_net_forward_masking_and_muon_split() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_subset=32)
    model = BalatroEntityNet(cfg).to(device)

    env = FastBalatroVecEnv(num_envs=4, num_threads=2, seed=0)
    batch = env.reset()

    g = torch.from_numpy(batch.global_feats).to(device)
    tv = torch.from_numpy(batch.tok_valid).to(device)
    tk = torch.from_numpy(batch.tok_kind).to(device)
    tc = torch.from_numpy(batch.tok_center).to(device)
    ts = torch.from_numpy(batch.tok_slot).to(device)
    tf = torch.from_numpy(batch.tok_feats).to(device)
    pr = torch.from_numpy(batch.play_previews).to(device)
    mk = torch.from_numpy(batch.action_mask).to(device)

    logits, v_tac, v_mac, vt_log, vm_log = model(g, tv, tk, tc, ts, tf, pr, mk)
    assert logits.shape == (4, ACTION_DIM)
    assert logits.dtype == torch.float32
    assert v_tac.shape == (4,)
    assert v_mac.shape == (4,)
    assert torch.all(torch.isfinite(logits))

    # Verify HL-Gauss critic init bias centers E[V_tac] and E[V_mac] near 0.0 (not +3.85).
    assert abs(float(v_tac.mean().item())) < 0.05
    assert abs(float(v_mac.mean().item())) < 0.05

    assert torch.allclose(model.meta_head[-1].bias[7:9], torch.full((2,), -2.0, device=device))

    probs = F.softmax(logits, dim=-1)
    # Illegal actions must have strictly zero probability.
    assert float(probs[~mk].max().item()) == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4, device=device), atol=1e-5)

    # Verify Muon + AdamW partition covers 100% of parameters without overlap.
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    assert opt_adam.param_groups[0]["eps"] == 1e-8
    m_ids = {id(p) for grp in opt_muon.param_groups for p in grp["params"]}
    a_ids = {id(p) for grp in opt_adam.param_groups for p in grp["params"]}
    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert m_ids.isdisjoint(a_ids)
    assert m_ids | a_ids == all_ids
    assert len(m_ids) > 0
    muon_names = {
        name
        for name, parameter in model.named_parameters()
        if id(parameter) in m_ids
    }
    assert muon_names
    assert all(
        name.startswith("blocks.")
        and name.endswith((".qkv.weight", ".proj.weight", ".fc1.weight", ".fc2.weight"))
        for name in muon_names
    )

    # Verify ModelEMA warmup discards step-0 init rapidly instead of clinging to cold init.
    tiny = torch.nn.Linear(4, 2, bias=False)
    torch.nn.init.zeros_(tiny.weight)
    ema_test = ModelEMA(tiny, decay=0.995)
    with torch.no_grad():
        tiny.weight.fill_(1.0)
    for _ in range(10):
        ema_test.update(tiny)
    assert float(ema_test.module.weight.mean().item()) > 0.8

    # Verify HL-Gauss loss + backward + optimizer + EMA step cleanly.
    ema = ModelEMA(model, decay=0.99)
    loss = model.hl_gauss_loss(vt_log, torch.ones(4, device=device)).mean() + logits.sum() * 0.0
    loss.backward()
    opt_muon.step()
    opt_adam.step()
    ema.update(model)


def test_hl_gauss_critic_init_centered_at_zero() -> None:
    """HL-Gauss critic heads must initialize near E[V] ≈ 0.0 for milestone & win-only ranges."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = FastBalatroVecEnv(num_envs=8, num_threads=2, seed=1)
    batch = env.reset()
    g = torch.from_numpy(batch.global_feats).to(device)
    tv = torch.from_numpy(batch.tok_valid).to(device)
    tk = torch.from_numpy(batch.tok_kind).to(device)
    tc = torch.from_numpy(batch.tok_center).to(device)
    ts = torch.from_numpy(batch.tok_slot).to(device)
    tf = torch.from_numpy(batch.tok_feats).to(device)
    pr = torch.from_numpy(batch.play_previews).to(device)
    mk = torch.from_numpy(batch.action_mask).to(device)

    for v_min, v_max in ((-0.5, 8.2), (-0.2, 1.2)):
        cfg = ModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            d_subset=32,
            value_min=v_min,
            value_max=v_max,
        )
        model = BalatroEntityNet(cfg).to(device).eval()
        with torch.inference_mode():
            _, v_tac, v_mac, _, _ = model(g, tv, tk, tc, ts, tf, pr, mk)
        assert abs(float(v_tac.mean().item())) < 0.05
        assert abs(float(v_mac.mean().item())) < 0.05


def test_smoke_train_and_evaluate(tmp_path: Path) -> None:
    """Run 2 end-to-end PPO updates + EMA checkpoint + batched DEV-500 evaluation."""
    cfg = TrainConfig(
        num_envs=16,
        num_threads=2,
        rollout_steps=32,
        total_steps=1024,  # 2 updates of B=512
        minibatch_size=256,
        ppo_epochs=2,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "smoke_run"),
        log_every=1,
        eval_every=2,
        eval_seeds=8,
        save_every=2,
    )
    metrics = train(cfg)
    assert metrics["step"] == 1024.0
    assert metrics["train_max_score_observed"] >= 0.0
    assert metrics["train_mean_final_score"] >= 0.0
    assert (tmp_path / "smoke_run" / "latest.pt").exists()
    assert (tmp_path / "smoke_run" / "metrics.jsonl").exists()

    # Load saved EMA weights and verify batched evaluation runs cleanly.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(tmp_path / "smoke_run" / "latest.pt", map_location=device, weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["ema"])
    ev = evaluate_model(model, split="DEV-500", limit=8, batch_envs=8, num_threads=2, device=device)
    assert ev.n_seeds == 8
    assert ev.mean_ante >= 1.0


def test_eval_all_decks_is_written_to_metrics_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_evaluate(_model: object, **kwargs: object) -> FastEvalResult:
        back = str(kwargs["back"])
        wins, ante, rounds, max_ante = (
            (2, 2.5, 3.5, 4) if back == "b_red" else (1, 1.5, 2.5, 3)
        )
        return FastEvalResult(
            split="DEV-500",
            n_seeds=4,
            win_ci=wilson_ci(wins, 4),
            mean_ante=ante,
            max_ante=max_ante,
            mean_rounds=rounds,
            outcomes=tuple([back == "b_red"] * wins + [False] * (4 - wins)),
        )

    monkeypatch.setattr(train_module, "evaluate_model", fake_evaluate)
    cfg = TrainConfig(
        num_envs=4,
        num_threads=1,
        rollout_steps=8,
        total_steps=32,
        back_keys=("b_red", "b_blue"),
        stakes=(1,),
        minibatch_size=16,
        microbatch_size=8,
        ppo_epochs=1,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        run_dir=str(tmp_path / "all_decks_eval"),
        eval_every=1,
        eval_seeds=4,
        eval_batch_envs=2,
        eval_stake=1,
        eval_all_decks=True,
        save_every=0,
        compile=False,
    )
    train(cfg)

    metrics = json.loads(
        (tmp_path / "all_decks_eval" / "metrics.jsonl").read_text().splitlines()[0]
    )
    assert metrics["eval_deck_red_win_rate"] == pytest.approx(0.5)
    assert metrics["eval_deck_red_mean_ante"] == pytest.approx(2.5)
    assert metrics["eval_deck_blue_win_rate"] == pytest.approx(0.25)
    assert metrics["eval_deck_blue_mean_rounds"] == pytest.approx(2.5)

    diagnostics = json.loads(
        (tmp_path / "all_decks_eval" / "diagnostics.jsonl").read_text().splitlines()[0]
    )
    evaluation = diagnostics["evaluation"]
    assert evaluation["split"] == "DEV-500"
    assert evaluation["stake"] == 1.0
    assert evaluation["n_decks"] == 2.0
    assert evaluation["per_deck"]["red"]["wins"] == 2.0
    assert evaluation["per_deck"]["blue"]["mean_ante"] == pytest.approx(1.5)


def test_stage_lr_warmup_is_linear_and_recorded(tmp_path: Path) -> None:
    cfg = TrainConfig(
        num_envs=4,
        num_threads=1,
        rollout_steps=8,
        total_steps=128,
        minibatch_size=16,
        microbatch_size=8,
        ppo_epochs=1,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        lr_muon=1e-3,
        lr_adam=5e-4,
        lr_warmup_updates=2,
        run_dir=str(tmp_path / "warmup"),
        eval_every=0,
        save_every=1,
        log_every=1,
    )
    train(cfg)
    rows = [
        json.loads(line)
        for line in (tmp_path / "warmup" / "metrics.jsonl").read_text().splitlines()
    ]
    assert rows[0]["lr_muon"] == 0.0
    assert rows[0]["lr_adam"] == 0.0
    assert rows[0]["lr_warmup_fraction"] == 0.0
    assert rows[0]["lr_warmup_updates_done"] == 1.0
    assert rows[1]["lr_muon"] == pytest.approx(5e-4)
    assert rows[1]["lr_adam"] == pytest.approx(2.5e-4)
    assert rows[1]["lr_warmup_fraction"] == pytest.approx(0.5)
    assert rows[1]["lr_warmup_updates_done"] == 2.0
    assert rows[2]["lr_muon"] == pytest.approx(1e-3)
    assert rows[2]["lr_adam"] == pytest.approx(5e-4)
    assert rows[2]["lr_warmup_fraction"] == 1.0
    checkpoint = torch.load(
        tmp_path / "warmup" / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["warmup_updates_done"] == 2


def test_fixed_lr_resume_ignores_saved_plateau_scale(tmp_path: Path) -> None:
    base = TrainConfig(
        num_envs=8,
        num_threads=2,
        rollout_steps=32,
        total_steps=256,
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        run_dir=str(tmp_path / "fixed_lr"),
        eval_every=0,
        save_every=1,
        lr_muon=2.0e-3,
        lr_adam=1.0e-3,
        lr_plateau_patience=0,
    )
    train(base)
    checkpoint_path = tmp_path / "fixed_lr" / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["lr_scale"] = 0.25
    torch.save(checkpoint, checkpoint_path)

    resumed = train(replace(base, total_steps=512, resume=str(checkpoint_path)))
    assert resumed["step"] == 512.0
    assert resumed["lr_muon"] == 2.0e-3
