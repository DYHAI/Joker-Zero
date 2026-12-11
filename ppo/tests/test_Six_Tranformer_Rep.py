"""Tests for Six_Tranformer_Rep conditioning, semantics, diagnostics, and checkpoints."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from prnt.checkpoint_compat import experiment_metadata_compatible
from prnt.diagnostics import (
    distribution_metrics,
    episode_metrics,
    transition_metrics,
    value_calibration_metrics,
)
from prnt.env import (
    ACT_SELECT_BLIND,
    ACTION_DIM,
    CARD_FEATURE_PERISHABLE,
    CARD_FEATURE_PERISHABLE_TALLY,
    CONTENT_ROWS,
    D_DECK_FEATURE,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    DECK_FEATURE_START,
    GLOBAL_CORE_FEATURES,
    HELD_TAG_FEATURE_START,
    KIND_HAND,
    KIND_JOKER,
    KIND_PACK_CARD,
    KIND_VOUCHER,
    MAX_TOKENS,
    NUM_BASE_CARDS,
    NUM_DECK_TOKENS,
    NUM_HELD_TAG_FEATURES,
    NUM_TAGS,
    FastBalatroVecEnv,
    load_center_keys,
)
from prnt.live_steam import load_policy
from prnt.llm6_arch.model import HAND_TYPE
from prnt.model import NUM_KINDS, ModelConfig
from prnt.ppo import ModelEMA, build_muon_adamw_optimizers
from prnt.replay import CpuModelCache
from prnt.Six_Tranformer_Rep.curriculum import (
    PRNT_LR_SCHEDULE,
    STAGE_BUDGET,
    TOTAL_BUDGET,
    curriculum_schedule,
    gold_mixed_stakes,
    stage_config,
    stage_run_dir,
    stake_mixed_stakes,
    validate_schedule,
)
from prnt.Six_Tranformer_Rep.model import (
    CARD_FEATURE_NAMES,
    CARD_RESTRICTION_EFFECT,
    CONVERSION_CONSUMABLE_KEYS,
    CONVERSION_EFFECT,
    COPY_EFFECT,
    COPY_JOKER_KEYS,
    ECONOMY_JOKER_KEYS,
    ENHANCEMENT_EFFECT,
    ENHANCEMENT_GATE_EFFECT,
    ENHANCEMENT_GATE_JOKER_KEYS,
    GLOBAL_CONTEXT_FEATURE_NAMES,
    JOKER_PRESENT_EFFECT,
    JOKER_TYPE,
    MODIFICATION_CONSUMABLE_KEYS,
    MODIFICATION_EFFECT,
    ODDS_JOKER_KEYS,
    PERISHABLE_EFFECT,
    PERISHABLE_URGENCY_EFFECT,
    RANDOMIZATION_CENTER_KEYS,
    RANDOMIZATION_EFFECT,
    RETRIGGER_EFFECT,
    RETRIGGER_JOKER_KEYS,
    RULE_BENDING_EFFECT,
    RULE_BENDING_JOKER_KEYS,
    SEMANTIC_EFFECT_DIM,
    SEMANTIC_EFFECT_NAMES,
    SHOP_HAND_SYNERGY_EFFECT,
    SHOP_JOKER_SYNERGY_EFFECT,
    SHOP_TYPE,
    STATIC_SCORING_EFFECT,
    SixTransformerRepNet,
)
from prnt.train import (
    ALL_BACK_KEYS,
    _atomic_torch_save,
    _save_ckpt,
    _truncate_jsonl_to_step,
    _validate_resume_metadata,
    build_train_parser,
    train_config_from_args,
)
from prnt.train_loop import build_train_loop_parser, loop_config_from_args


def _batch(device: torch.device, num_envs: int = 4) -> tuple[torch.Tensor, ...]:
    env = FastBalatroVecEnv(num_envs=num_envs, num_threads=2, seed=9)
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


def _small_model(device: torch.device) -> tuple[SixTransformerRepNet, ModelConfig]:
    cfg = ModelConfig(d_model=64, n_layers=6, n_heads=4, d_ff=168, d_subset=32)
    return SixTransformerRepNet(cfg).to(device), cfg


def test_semantic_model_forward_backward_condition_and_metadata() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = _small_model(device)
    batch = _batch(device)
    outputs = model(*batch)
    logits, v_tac, v_mac, v_tac_logits, v_mac_logits = outputs

    assert logits.shape == (4, ACTION_DIM)
    assert v_tac.shape == v_mac.shape == (4,)
    assert v_tac_logits.shape == v_mac_logits.shape == (4, cfg.num_value_bins)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)

    with torch.no_grad():
        condition_scale = model.blocks[0].film(model.condition_shift.repeat(4, 1))
        assert bool((condition_scale == 0).all())

    loss = (
        torch.logsumexp(logits, dim=-1).mean()
        + v_tac.mean()
        + v_mac.mean()
    )
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(gradient).all()) for gradient in grads)

    metadata = model.experiment_config
    assert metadata["model_class"] == "SixTransformerRepNet"
    assert metadata["release_version"] == 11
    assert (
        metadata["architecture"]
        == "six_transformer_rep_lossless_public_context_fixed_loop"
    )
    assert metadata["conditioning"]["stake_embedding"] == 8
    assert metadata["conditioning"]["deck_embedding"] == 16
    assert metadata["semantic_relations"]["effect_dim"] == SEMANTIC_EFFECT_DIM
    assert SEMANTIC_EFFECT_DIM == len(SEMANTIC_EFFECT_NAMES) == 28
    assert len(CARD_FEATURE_NAMES) == D_TOKEN == 88
    assert len(set(CARD_FEATURE_NAMES)) == len(CARD_FEATURE_NAMES)
    assert {
        "face_down",
        "sellable",
        "selected_for_target",
        "rank",
        "suit",
        "enhancement",
        "foil",
        "holographic",
        "polychrome",
        "negative",
        "seal",
        "debuffed",
        "eternal",
        "perishable",
        "rental",
        "pinned",
        "cost",
        "sell_cost",
        "held_h_size",
        "held_d_size",
        "hands_played_at_create",
        "couponed",
        "perma_debuff",
        "queue_negative_removal",
        "burnt_hand_progress",
        "invis_rounds",
        "caino_xmult_delta",
        "yorick_discards_progress",
        "loyalty_remaining",
        "base_xmult_delta",
        "runtime_tally_value",
        "rank_onehot_0",
        "suit_onehot_hearts",
        "enhancement_onehot_bonus",
        "seal_onehot_gold",
    } <= set(CARD_FEATURE_NAMES)
    assert metadata["observation_schema"]["token_features"] == D_TOKEN
    assert metadata["observation_schema"]["card_feature_names"] == list(CARD_FEATURE_NAMES)
    assert metadata["observation_schema"]["global_features"] == D_GLOBAL == 2284
    assert metadata["observation_schema"]["action_dim"] == ACTION_DIM == 4090
    assert metadata["implementation_revision"] == 6
    assert metadata["observation_schema"]["version"] == 11
    assert metadata["observation_schema"]["token_packing"]["enabled"] is True
    assert metadata["observation_schema"]["token_packing"]["length_buckets"][-1] == 256
    assert metadata["observation_schema"]["max_entity_tokens"] == 255
    assert metadata["observation_schema"]["entity_pool"] == {
        "mode": "shared_dynamic",
        "preallocated_zone_slices": False,
        "packing": "active entities packed contiguously by kind",
        "semantic_type_source": "tok_kind",
    }
    assert (
        metadata["observation_schema"]["entity_action_layout"]["kind"]
        == "shared_action_type_x_global_token_pointer"
    )
    assert "active tokens first" in metadata["observation_schema"]["token_packing"]["strategy"]
    assert model.dynamic_tokens is True
    assert metadata["observation_schema"]["global_core_features"] == GLOBAL_CORE_FEATURES
    assert len(GLOBAL_CONTEXT_FEATURE_NAMES) == GLOBAL_CORE_FEATURES - 272
    assert metadata["semantic_relations"]["hand_order_bias"] == "none"
    assert metadata["semantic_relations"]["joker_order_bias"] == "retained"
    assert metadata["loop_config"]["core_loops"] == 2
    assert metadata["loop_config"]["block_passes"] == 10
    assert {"tarot", "planet", "spectral", "shop_joker_synergy"} <= set(
        SEMANTIC_EFFECT_NAMES
    )


def test_loop_executes_prelude_and_coda_once_and_core_twice() -> None:
    model, _ = _small_model(torch.device("cpu"))
    calls = [0] * len(model.blocks)
    hooks = [
        block.register_forward_hook(
            lambda _module, _args, _output, index=index: calls.__setitem__(
                index, calls[index] + 1
            )
        )
        for index, block in enumerate(model.blocks)
    ]
    try:
        with torch.no_grad():
            model(*_batch(torch.device("cpu"), num_envs=2))
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [1, 2, 2, 2, 2, 1]
    assert sum(calls) == model.experiment_config["loop_config"]["block_passes"] == 10


def test_effect_tags_and_face_down_zero_leakage() -> None:
    device = torch.device("cpu")
    model, _ = _small_model(device)
    semantics = model.semantic_center_effects
    center_keys = load_center_keys()
    row_by_key = {key: index + 1 for index, key in enumerate(center_keys)}
    assert len(center_keys) + 1 == CONTENT_ROWS
    assert len(row_by_key) == len(center_keys)
    for key in ECONOMY_JOKER_KEYS:
        assert semantics[row_by_key[key], 4] == 1.0
    for key in COPY_JOKER_KEYS:
        assert semantics[row_by_key[key], 5] == 1.0
    assert "j_selzer" in RETRIGGER_JOKER_KEYS
    for key in RETRIGGER_JOKER_KEYS:
        assert semantics[row_by_key[key], RETRIGGER_EFFECT] == 1.0
    assert {
        key
        for key, row in row_by_key.items()
        if semantics[row, RETRIGGER_EFFECT] == 1.0
    } == RETRIGGER_JOKER_KEYS
    assert {
        key for key, row in row_by_key.items() if semantics[row, COPY_EFFECT] == 1.0
    } == COPY_JOKER_KEYS
    for key in ODDS_JOKER_KEYS:
        assert semantics[row_by_key[key], RANDOMIZATION_EFFECT] == 1.0
    for key in ENHANCEMENT_GATE_JOKER_KEYS:
        assert semantics[row_by_key[key], ENHANCEMENT_GATE_EFFECT] == 1.0
    assert {
        key
        for key, row in row_by_key.items()
        if semantics[row, RANDOMIZATION_EFFECT] == 1.0
    } == RANDOMIZATION_CENTER_KEYS
    assert {
        key
        for key, row in row_by_key.items()
        if semantics[row, ENHANCEMENT_GATE_EFFECT] == 1.0
    } == ENHANCEMENT_GATE_JOKER_KEYS

    content = model.content_table.cpu()
    assert torch.equal(
        semantics[:, JOKER_PRESENT_EFFECT], content[:, 0]
    )
    assert bool((semantics[:, RANDOMIZATION_EFFECT] >= content[:, 31]).all())
    assert torch.equal(
        semantics[:, ENHANCEMENT_GATE_EFFECT], content[:, 30]
    )
    assert semantics[:, STATIC_SCORING_EFFECT].sum() > 0

    tok_valid = torch.ones((1, MAX_TOKENS), dtype=torch.bool)
    tok_center = torch.ones((1, MAX_TOKENS), dtype=torch.int16)
    tok_feats = torch.zeros((1, MAX_TOKENS, D_TOKEN), dtype=torch.float32)
    tok_center[0, 0] = 0
    tok_feats[0, 0, 10:22] = 1.0
    effects = model._effect_features(tok_valid, tok_center, tok_feats)
    assert effects.shape == (1, MAX_TOKENS + 1, SEMANTIC_EFFECT_DIM)
    assert bool((effects[0, 0] == 0).all())
    assert bool((effects[0, 1] == 0).all())


def test_semantic_effect_columns_match_card_semantics() -> None:
    model, _ = _small_model(torch.device("cpu"))
    semantics = model.semantic_center_effects
    row_by_key = {
        key: index + 1 for index, key in enumerate(load_center_keys())
    }

    for key in MODIFICATION_CONSUMABLE_KEYS:
        assert semantics[row_by_key[key], MODIFICATION_EFFECT] == 1.0
        assert semantics[row_by_key[key], CONVERSION_EFFECT] == 0.0
    for key in CONVERSION_CONSUMABLE_KEYS:
        assert semantics[row_by_key[key], CONVERSION_EFFECT] == 1.0
        assert semantics[row_by_key[key], MODIFICATION_EFFECT] == 0.0
    for key in RULE_BENDING_JOKER_KEYS:
        assert semantics[row_by_key[key], RULE_BENDING_EFFECT] == 1.0
    assert semantics[row_by_key["j_blueprint"], COPY_EFFECT] == 1.0
    assert semantics[row_by_key["j_brainstorm"], COPY_EFFECT] == 1.0
    assert semantics[row_by_key["j_sixth_sense"], RULE_BENDING_EFFECT] == 0.0

    tok_valid = torch.zeros((1, MAX_TOKENS), dtype=torch.bool)
    tok_center = torch.zeros((1, MAX_TOKENS), dtype=torch.int16)
    tok_feats = torch.zeros((1, MAX_TOKENS, D_TOKEN), dtype=torch.float32)
    tok_valid[0, 0] = True
    tok_center[0, 0] = row_by_key["c_magician"]
    tok_feats[0, 0, 10] = 1.0  # Stone enhancement.
    tok_feats[0, 0, 12] = 1.0  # Foil edition.
    tok_feats[0, 0, 16] = 1.0  # Gold seal.
    tok_feats[0, 0, 17] = 1.0  # Debuffed.
    tok_feats[0, 0, 18:21] = 1.0  # Eternal, perishable, rental.
    effects = model._effect_features(tok_valid, tok_center, tok_feats)[0, 1]
    assert effects[ENHANCEMENT_EFFECT] == 1.0
    assert effects[JOKER_PRESENT_EFFECT] == 0.0
    assert effects[CARD_RESTRICTION_EFFECT] == 1.0


def test_perishable_presence_and_remaining_rounds_are_separate() -> None:
    model, _ = _small_model(torch.device("cpu"))
    row_by_key = {
        key: index + 1 for index, key in enumerate(load_center_keys())
    }
    tok_valid = torch.ones((1, MAX_TOKENS), dtype=torch.bool)
    tok_center = torch.full((1, MAX_TOKENS), row_by_key["j_joker"], dtype=torch.int16)
    tok_feats = torch.zeros((1, MAX_TOKENS, D_TOKEN), dtype=torch.float32)
    tok_feats[0, 0, CARD_FEATURE_PERISHABLE] = 1.0
    tok_feats[0, 0, CARD_FEATURE_PERISHABLE_TALLY] = 0.6

    effects = model._effect_features(tok_valid, tok_center, tok_feats)[0, 1]
    assert effects[PERISHABLE_EFFECT] == 1.0
    assert effects[PERISHABLE_URGENCY_EFFECT] == 0.0

    tok_feats[0, 0, CARD_FEATURE_PERISHABLE_TALLY] = 0.2
    urgent = model._effect_features(tok_valid, tok_center, tok_feats)[0, 1]
    assert urgent[PERISHABLE_EFFECT] == 1.0
    assert urgent[PERISHABLE_URGENCY_EFFECT] == 1.0

    tok_feats[0, 0, CARD_FEATURE_PERISHABLE_TALLY] = 0.0
    expired = model._effect_features(tok_valid, tok_center, tok_feats)[0, 1]
    assert expired[PERISHABLE_EFFECT] == 1.0
    assert expired[PERISHABLE_URGENCY_EFFECT] == 1.0

    tok_feats[0, 0, CARD_FEATURE_PERISHABLE] = 0.0
    absent = model._effect_features(tok_valid, tok_center, tok_feats)[0, 1]
    assert absent[PERISHABLE_EFFECT] == 0.0
    assert absent[PERISHABLE_URGENCY_EFFECT] == 0.0


def test_every_observation_channel_reaches_the_model() -> None:
    model, _ = _small_model(torch.device("cpu"))
    env = FastBalatroVecEnv(num_envs=2, num_threads=1, seed=9)
    batch = env.reset()
    select_blind = int(np.flatnonzero(batch.action_mask[0])[0])
    batch = env.step(np.full(2, select_blind, dtype=np.int64))
    args = [
        torch.from_numpy(batch.global_feats),
        torch.from_numpy(batch.tok_valid),
        torch.from_numpy(batch.tok_kind),
        torch.from_numpy(batch.tok_center),
        torch.from_numpy(batch.tok_slot),
        torch.from_numpy(batch.tok_feats),
        torch.from_numpy(batch.play_previews),
        torch.from_numpy(batch.action_mask),
    ]
    assert bool(args[1].any())
    args[0] = args[0].clone().requires_grad_(True)
    args[5] = args[5].clone().requires_grad_(True)
    args[6] = args[6].clone().requires_grad_(True)

    logits, v_tac, v_mac, _, _ = model(*args)
    loss = (
        torch.logsumexp(logits, dim=-1).mean()
        + v_tac.mean()
        + v_mac.mean()
    )
    loss.backward()

    assert args[0].shape[-1] == D_GLOBAL
    assert args[5].shape[-1] == D_TOKEN
    assert args[6].shape[-1] == D_PREVIEW
    assert bool((args[0].grad[:, :GLOBAL_CORE_FEATURES].abs().sum(dim=0) > 0).all())
    deck_end = DECK_FEATURE_START + NUM_DECK_TOKENS * D_DECK_FEATURE
    deck_values = args[0][:, DECK_FEATURE_START:deck_end].view(
        -1, NUM_DECK_TOKENS, D_DECK_FEATURE
    )
    deck_grads = args[0].grad[:, DECK_FEATURE_START:deck_end].view(
        -1, NUM_DECK_TOKENS, D_DECK_FEATURE
    )
    valid_deck_grads = deck_grads[deck_values[..., 0] > 0.5].abs().sum(dim=0)
    assert valid_deck_grads.shape == (D_DECK_FEATURE,)
    assert bool((valid_deck_grads > 0).all())
    assert HELD_TAG_FEATURE_START + NUM_HELD_TAG_FEATURES == D_GLOBAL
    valid_token_grads = args[5].grad[args[1]].abs().sum(dim=0)
    assert valid_token_grads.shape == (D_TOKEN,)
    assert bool((valid_token_grads > 0).all())
    assert bool((args[6].grad.abs().sum(dim=(0, 1)) > 0).all())


def test_shop_synergy_uses_signatures_and_ignores_invalid_tokens() -> None:
    model, _ = _small_model(torch.device("cpu"))
    joker_slot = 1
    shop_slot = 2
    invalid_shop_slot = shop_slot + 1
    types = torch.full((1, MAX_TOKENS + 1), 8, dtype=torch.long)
    types[0, 0] = 0
    types[0, joker_slot] = JOKER_TYPE
    types[0, shop_slot] = SHOP_TYPE

    effects = torch.zeros((1, MAX_TOKENS + 1, SEMANTIC_EFFECT_DIM), dtype=torch.float32)
    effects[0, joker_slot, JOKER_PRESENT_EFFECT] = 1.0
    effects[0, shop_slot, JOKER_PRESENT_EFFECT] = 1.0
    valid_seq = torch.zeros((1, MAX_TOKENS + 1), dtype=torch.bool)
    valid_seq[0, 0] = True
    valid_seq[0, joker_slot] = True
    valid_seq[0, shop_slot] = True
    scored = model._add_context_synergy(effects, valid_seq, types)
    assert scored[0, shop_slot, SHOP_JOKER_SYNERGY_EFFECT] == 0.0

    effects[0, joker_slot, RETRIGGER_EFFECT] = 1.0
    effects[0, shop_slot, RETRIGGER_EFFECT] = 1.0
    matched = model._add_context_synergy(effects, valid_seq, types)
    assert matched[0, shop_slot, SHOP_JOKER_SYNERGY_EFFECT] == 1.0

    effects[0, invalid_shop_slot, RETRIGGER_EFFECT] = 1.0
    invalid = model._add_context_synergy(effects, valid_seq, types)
    assert invalid[0, invalid_shop_slot, SHOP_JOKER_SYNERGY_EFFECT] == 0.0
    assert invalid[0, invalid_shop_slot, SHOP_HAND_SYNERGY_EFFECT] == 0.0


def test_layer_specific_attention_bias_preserves_joker_order_not_hand_order() -> None:
    model, cfg = _small_model(torch.device("cpu"))
    block = model.blocks[0]
    assert not hasattr(model, "hand_rel_bias")
    assert not hasattr(model, "joker_rel_bias")
    assert bool((model._build_structural_bias(torch.device("cpu"), torch.float32) == 0).all())
    with torch.no_grad():
        block.joker_rel_bias.fill_(1.0)
        block.type_relation_bias.fill_(0.0)
    base_bias = torch.zeros((2, 1, MAX_TOKENS + 1, MAX_TOKENS + 1), dtype=torch.float32)
    effects = torch.zeros((2, MAX_TOKENS + 1, SEMANTIC_EFFECT_DIM), dtype=torch.float32)
    types = torch.full((2, MAX_TOKENS + 1), 8, dtype=torch.long)
    types[:, 0] = 0
    types[:, 1:3] = JOKER_TYPE
    types[:, 3] = HAND_TYPE
    joker_slots = torch.full((2, MAX_TOKENS + 1), -1, dtype=torch.long)
    joker_slots[:, 1] = 0
    joker_slots[:, 2] = 1
    bias = block.attention_bias(
        base_bias,
        types,
        effects,
        torch.float32,
        joker_slots,
    )
    assert bias.shape == (2, cfg.n_heads, MAX_TOKENS + 1, MAX_TOKENS + 1)
    assert bool((bias[:, :, 1, 2] == 1).all())
    assert bool((bias[:, :, 1, 1] == 1).all())
    assert bool((bias[:, :, 3, 1] == 0).all())

    with torch.no_grad():
        model.blocks[1].type_relation_bias.fill_(0.75)
    bias_layer2 = model.blocks[1].attention_bias(
        base_bias,
        types,
        effects,
        torch.float32,
        joker_slots,
    )
    assert not torch.equal(bias, bias_layer2)

    # The embedding also removes Hand slot identity while retaining Joker slot identity.
    args = _batch(torch.device("cpu"), num_envs=2)
    with torch.no_grad():
        reference_x, reference_bias = model._embed_inputs(*args[:6])
        changed_slots = args[4].clone()
        hand_mask = args[2] == KIND_HAND
        changed_slots[hand_mask] = changed_slots[hand_mask].flip(0)
        changed_x, changed_bias = model._embed_inputs(
            args[0], args[1], args[2], args[3], changed_slots, args[5]
        )
    assert torch.equal(reference_x, changed_x)
    assert torch.equal(reference_bias, changed_bias)

    joker_valid = args[1].clone()
    joker_valid[0, 0] = True
    joker_kind = args[2].clone()
    joker_kind[0, 0] = KIND_JOKER
    joker_slots = args[4].clone()
    joker_slots[0, 0] = 0
    with torch.no_grad():
        joker_x, _ = model._embed_inputs(
            args[0], joker_valid, joker_kind, args[3], joker_slots, args[5]
        )
        changed_kind_x, _ = model._embed_inputs(
            args[0],
            args[1],
            (args[2] + 1).remainder(NUM_KINDS),
            args[3],
            args[4],
            args[5],
        )
        changed_center_x, _ = model._embed_inputs(
            args[0],
            args[1],
            args[2],
            (args[3] + 1).remainder(CONTENT_ROWS),
            args[4],
            args[5],
        )
    assert not torch.equal(reference_x, joker_x)
    assert not torch.equal(reference_x, changed_kind_x)
    assert not torch.equal(reference_x, changed_center_x)


def test_shared_pool_hand_slots_do_not_receive_joker_order_bias() -> None:
    model, _ = _small_model(torch.device("cpu"))
    model.eval()
    env = FastBalatroVecEnv(
        num_envs=1,
        num_threads=1,
        auto_reset=False,
    )
    batch = env.reset(seeds=["HANDORDER"])
    batch = env.step(np.asarray([ACT_SELECT_BLIND], dtype=np.int64))
    args = list(
        torch.from_numpy(value)
        for value in (
            batch.global_feats,
            batch.tok_valid,
            batch.tok_kind,
            batch.tok_center,
            batch.tok_slot,
            batch.tok_feats,
            batch.play_previews,
            batch.action_mask,
        )
    )
    hand_mask = args[1] & (args[2] == KIND_HAND)
    assert bool(hand_mask.any())
    changed = list(args)
    changed[4] = args[4].clone()
    changed[4][hand_mask] = changed[4][hand_mask].flip(0)
    with torch.no_grad():
        reference = model(*args)
        altered = model(*changed)
    for ref_value, alt_value in zip(reference, altered, strict=True):
        torch.testing.assert_close(ref_value, alt_value, rtol=0, atol=0)


def test_diagnostics_cover_rewards_advantages_value_and_episode_slices() -> None:
    rewards = np.asarray([0.0, 0.1, 0.0, 0.15], dtype=np.float32)
    phases = np.asarray([1, 1, 3, 2])
    macro = np.asarray([False, False, True, True])
    flat, nested = transition_metrics(
        rewards,
        phases,
        macro,
        boss_mask=np.asarray([False, False, False, True]),
        advantages=np.asarray([-0.2, 0.2, 0.1, -0.1]),
        returns=np.asarray([0.1, 0.2, 0.3, 0.4]),
        deck_indices=np.asarray([0, 0, 1, 1]),
        stake_indices=np.asarray([7, 7, 7, 7]),
        ante_buckets=np.asarray([0, 0, 2, 2]),
    )
    assert flat["reward_tactical_count"] == 2.0
    assert flat["tactical_reward_count"] == 2.0
    assert flat["macro_reward_count"] == 2.0
    assert np.isclose(nested["phase"]["play"]["reward_mean"], 0.05)
    assert nested["boss"]["boss"]["transitions"] == 1
    assert np.isclose(nested["phase"]["play"]["advantage"]["advantage_mean"], 0.0)
    assert nested["stake"]["orange"]["transitions"] == 4
    assert nested["deck"]["red"]["transitions"] == 2

    advantage = np.asarray([-1.0, 0.0, 1.0, 2.0])
    stats = distribution_metrics(advantage, "adv")
    assert stats["adv_count"] == 4.0
    assert stats["adv_positive_frac"] == 0.5
    calibration = value_calibration_metrics([0.0, 1.0, 2.0], [0.1, 0.9, 2.2])
    assert calibration["value_rmse"] > 0.0
    assert calibration["value_mae"] > 0.0
    assert abs(calibration["value_bias"]) < 0.1

    records = [
        {
            "won": False,
            "ante": 6.0,
            "rounds": 18.0,
            "raw_return": 1.8,
            "tactical_return": 1.0,
            "macro_return": 0.8,
            "deck": 0,
            "stake": 7,
            "ante_bucket": 2,
            "phase": 1,
            "boss": 1,
            "failure_reason": "boss_at_ante_6",
        },
        {
            "won": True,
            "ante": 8.0,
            "rounds": 24.0,
            "raw_return": 5.5,
            "tactical_return": 3.0,
            "macro_return": 2.5,
            "deck": 1,
            "stake": 7,
            "ante_bucket": 2,
            "phase": 2,
            "boss": 0,
            "failure_reason": "",
        },
    ]
    episode_flat, episode_nested = episode_metrics(records)
    assert episode_flat["deck_red_win_rate"] == 0.0
    assert episode_flat["stake_orange_count"] == 2.0
    assert episode_flat["boss_boss_win_rate"] == 0.0
    assert episode_flat["phase_play_count"] == 1.0
    assert episode_nested["failure"]["boss_at_ante_6"]["loss_share"] == 1.0
    assert "boss_at_ante_6" in episode_nested["failure_by_stake"]["orange"]
    assert "boss_at_ante_6" in episode_nested["failure_by_phase"]["play"]


def test_curriculum_budget_and_checkpoint_loader(tmp_path: Path) -> None:
    validate_schedule()
    assert gold_mixed_stakes().count(8) == 63
    assert len(gold_mixed_stakes()) == 70
    assert gold_mixed_stakes()[:7] == (1, 2, 3, 4, 5, 6, 7)
    assert stage_config(1, tmp_path, seed=42).total_steps == STAGE_BUDGET
    assert stage_config(8, tmp_path, seed=42).total_steps == TOTAL_BUDGET
    assert stage_run_dir(tmp_path, 8).name == "08-gold"
    for stage in range(1, 9):
        cfg = stage_config(stage, tmp_path, seed=42)
        expected_step = stage * STAGE_BUDGET if stage < 8 else TOTAL_BUDGET
        assert cfg.total_steps == expected_step
        assert cfg.back_keys == ALL_BACK_KEYS
        assert len(cfg.back_keys) == 15
        assert cfg.eval_all_decks
        assert cfg.boss_practice_prob == 0.0
        assert cfg.lr_plateau_patience == 0
        assert cfg.lr_warmup_updates == 10
        expected_lr = PRNT_LR_SCHEDULE[stage - 1]
        assert (cfg.lr_muon, cfg.lr_adam) == expected_lr
        assert cfg.stakes == stake_mixed_stakes(stage)
        if stage > 1:
            assert cfg.stakes.count(stage) * 10 == len(cfg.stakes) * 9
            assert all(cfg.stakes.count(easier) == 1 for easier in range(1, stage))
    assert stage_config(1, tmp_path, seed=42).lr_muon == 1.0e-3
    assert stage_config(1, tmp_path, seed=42).lr_adam == 5.0e-4
    stage_one = stage_config(1, tmp_path, seed=42)
    assert stage_one.microbatch_size == 896
    assert stage_one.microbatch_sizes_by_token_bucket[-1] == 80
    assert stage_one.microbatch_sizes_by_token_bucket[8] == 512
    assert stage_one.save_every == 50
    assert (
        stage_config(8, tmp_path, seed=42).total_steps
        - stage_config(7, tmp_path, seed=42).total_steps
        == 160_000_000
    )
    schedule = curriculum_schedule(tmp_path)
    assert schedule["from_scratch"] is True
    assert schedule["total_budget"] == TOTAL_BUDGET
    for stage, cfg in enumerate(schedule["stages"], start=1):
        assert cfg["run_dir"] == str(stage_run_dir(tmp_path, stage))

    model, cfg = _small_model(torch.device("cpu"))
    checkpoint = tmp_path / "semantic.pt"
    torch.save(
        {
            "ema": model.state_dict(),
            "model": model.state_dict(),
            "model_config": vars(cfg),
            "experiment_config": model.experiment_config,
            "global_step": 0,
        },
        checkpoint,
    )
    loaded, meta = load_policy(checkpoint, device="cpu")
    assert isinstance(loaded, SixTransformerRepNet)
    assert meta["experiment_config"]["model_class"] == "SixTransformerRepNet"


def test_training_clis_expose_all_config_controls(tmp_path: Path) -> None:
    args = build_train_parser().parse_args(
        [
            "--backs",
            "all",
            "--stakes",
            "1,8",
            "--max-steps-per-ep",
            "1234",
            "--max-free-moves",
            "4",
            "--gamma",
            "0.99",
            "--lam-tac",
            "0.91",
            "--lam-mac",
            "0.81",
            "--clip-eps",
            "0.15",
            "--target-kl",
            "0.02",
            "--max-grad-norm",
            "0.5",
            "--n-heads",
            "4",
            "--d-ff",
            "672",
            "--d-subset",
            "32",
            "--log-every",
            "7",
        ]
    )
    cfg = train_config_from_args(args)
    assert cfg.back_keys == ALL_BACK_KEYS
    assert cfg.stakes == (1, 8)
    assert (cfg.max_steps_per_ep, cfg.max_free_moves) == (1234, 4)
    assert (cfg.gamma, cfg.lam_tac, cfg.lam_mac) == (0.99, 0.91, 0.81)
    assert (cfg.clip_eps, cfg.target_kl, cfg.max_grad_norm) == (0.15, 0.02, 0.5)
    assert (cfg.n_heads, cfg.d_ff, cfg.d_subset) == (4, 672, 32)
    assert cfg.log_every == 7

    loop_args = build_train_loop_parser().parse_args(
        [
            "--total-steps",
            "100",
            "--run-dir",
            str(tmp_path / "loop"),
            "--resume",
            str(tmp_path / "start.pt"),
            "--n-heads",
            "4",
            "--d-ff",
            "672",
            "--d-subset",
            "32",
            "--gamma",
            "0.98",
            "--max-steps-per-ep",
            "999",
            "--log-every",
            "3",
            "--min-loops",
            "2",
            "--max-loops",
            "4",
        ]
    )
    loop_train_cfg = train_config_from_args(loop_args)
    loop_cfg = loop_config_from_args(loop_args)
    assert (loop_train_cfg.n_heads, loop_train_cfg.d_ff, loop_train_cfg.d_subset) == (
        4,
        672,
        32,
    )
    assert loop_train_cfg.gamma == 0.98
    assert loop_train_cfg.max_steps_per_ep == 999
    assert loop_train_cfg.log_every == 3
    assert (loop_cfg.min_loops, loop_cfg.max_loops) == (2, 4)


def test_atomic_checkpoint_failure_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"previous checkpoint")

    def fail_save(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated disk failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(RuntimeError, match="simulated disk failure"):
        _atomic_torch_save({"value": 1}, checkpoint)

    assert checkpoint.read_bytes() == b"previous checkpoint"
    assert list(tmp_path.glob(".latest.pt.*.tmp")) == []


def test_resume_truncates_metrics_after_checkpoint_and_keeps_backup(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    rows = [
        {"step": 40_000, "update": 1},
        {"step": 80_000, "update": 2},
        {"step": 120_000, "update": 3},
        {"step": 80_000, "update": 2},
    ]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    _truncate_jsonl_to_step(metrics, 80_000)

    kept = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
    assert kept == rows[:2]
    backup = tmp_path / "metrics.before-step-000000080000.jsonl"
    assert len(backup.read_text(encoding="utf-8").splitlines()) == len(rows)


def test_checkpoint_roundtrips_best_plateau_and_resume_contract(tmp_path: Path) -> None:
    model, cfg = _small_model(torch.device("cpu"))
    ema = ModelEMA(model, decay=0.995)
    opt_muon, opt_adam = build_muon_adamw_optimizers(
        model,
        lr_muon=2.0e-4,
        lr_adam=1.0e-4,
    )
    muon_ids = {id(p) for group in opt_muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in opt_adam.param_groups for p in group["params"]}
    for name, parameter in model.named_parameters():
        if any(
            marker in name
            for marker in (
                ".film.weight",
                ".semantic_q.weight",
                ".semantic_k.weight",
                ".attn_gate",
                ".joker_rel_bias",
            )
        ):
            assert id(parameter) in adam_ids
        if name.endswith((".qkv.weight", ".proj.weight", ".gate_up.weight", ".down.weight")):
            assert id(parameter) in muon_ids
    checkpoint = tmp_path / "latest.pt"
    _save_ckpt(
        checkpoint,
        model,
        ema,
        opt_muon,
        opt_adam,
        global_step=12_345,
        update_idx=7,
        best_win_rate=0.625,
        mcfg=cfg,
        run_dir=tmp_path,
        best_eval_ante=6.75,
        evals_since_improve=3,
        lr_scale=0.25,
    )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["best_win_rate"] == 0.625
    assert payload["best_eval_ante"] == 6.75
    assert payload["evals_since_improve"] == 3
    assert payload["lr_scale"] == 0.25
    assert payload["model_class"] == "SixTransformerRepNet"
    assert payload["run_dir"] == str(tmp_path.resolve())
    assert "environment trajectories" in payload["resume_semantics"]
    _validate_resume_metadata(payload, model, cfg)

    wrong_class = dict(payload)
    wrong_class["model_class"] = "LLMStableLoopNet"
    with pytest.raises(ValueError, match="model_class mismatch"):
        _validate_resume_metadata(wrong_class, model, cfg)

    wrong_config = dict(payload)
    wrong_config["model_config"] = dict(payload["model_config"], d_model=128)
    with pytest.raises(ValueError, match="model_config does not match"):
        _validate_resume_metadata(wrong_config, model, cfg)


def test_v11_schema_rejects_old_checkpoint() -> None:
    model, _ = _small_model(torch.device("cpu"))
    expected = model.experiment_config
    saved = deepcopy(expected)
    saved["implementation_revision"] = 3
    saved["observation_schema"]["version"] = 7
    saved["observation_schema"]["action_dim"] = 1445
    saved["observation_schema"]["entity_pool"]["preallocated_zone_slices"] = True

    assert not experiment_metadata_compatible(saved, expected)

    incompatible = deepcopy(saved)
    incompatible["observation_schema"]["entity_pool"]["mode"] = "fixed_zones"
    assert not experiment_metadata_compatible(incompatible, expected)


def test_default_deck_index_uses_embedding_fallback() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = _batch(torch.device("cpu"), num_envs=2)
    global_feats = args[0].clone()
    global_feats[:, 256:272] = 0.0
    _, _, condition, _ = model._embed_with_semantics(
        global_feats,
        args[1],
        args[2],
        args[3],
        args[4],
        args[5],
    )

    stake_idx = (torch.round(global_feats[:, 233] * 8.0).long() - 1).clamp(0, 7)
    fallback_idx = torch.full((2,), 15, dtype=torch.long)
    expected = (
        model.stake_adapter(model.stake_emb(stake_idx))
        + model.deck_adapter(model.deck_emb(fallback_idx))
        + model.condition_shift
    )
    assert torch.equal(condition, expected)


def test_blind_select_categories_reach_condition_embedding() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = _batch(torch.device("cpu"), num_envs=2)
    with torch.no_grad():
        for linear in (model.blind_select_adapter[0], model.blind_select_adapter[2]):
            linear.weight.copy_(torch.eye(model.cfg.d_model))
            linear.bias.zero_()
        _, _, reference, _ = model._embed_with_semantics(*args[:6])

        changed_choices = args[0].clone()
        changed_choices[:, 312] = 0.5
        changed_choices[:, 313] = 0.25
        changed_choices[:, 314] = 0.75
        _, _, changed, _ = model._embed_with_semantics(
            changed_choices,
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )
        tagged = args[0].clone()
        tagged[:, HELD_TAG_FEATURE_START] = 0.5
        _, _, tagged_condition, _ = model._embed_with_semantics(
            tagged,
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )
        ordered_tags = args[0].clone()
        ordered_tags[:, HELD_TAG_FEATURE_START] = 1.0 / NUM_TAGS
        ordered_tags[:, HELD_TAG_FEATURE_START + 1] = 2.0 / NUM_TAGS
        swapped_tags = ordered_tags.clone()
        swapped_tags[:, HELD_TAG_FEATURE_START] = 2.0 / NUM_TAGS
        swapped_tags[:, HELD_TAG_FEATURE_START + 1] = 1.0 / NUM_TAGS
        _, _, ordered_condition, _ = model._embed_with_semantics(
            ordered_tags,
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )
        _, _, swapped_condition, _ = model._embed_with_semantics(
            swapped_tags,
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )
    assert not torch.equal(reference, changed)
    assert not torch.equal(reference, tagged_condition)
    assert not torch.equal(ordered_condition, swapped_condition)


def test_empty_sets_and_single_item_batches_are_finite() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = list(_batch(torch.device("cpu"), num_envs=1))
    args[1].zero_()
    args[2].zero_()
    args[3].zero_()
    args[4].fill_(-1)
    args[5].zero_()
    args[6].zero_()
    args[7].zero_()
    args[7][0, 0] = True
    args[0][:, DECK_FEATURE_START:] = 0.0

    outputs = model(*args)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)


def test_dynamic_token_packing_matches_full_sequence_outputs() -> None:
    model, _ = _small_model(torch.device("cpu"))
    packed = deepcopy(model)
    packed.dynamic_tokens = True
    full = deepcopy(model)
    full.dynamic_tokens = False
    args = _batch(torch.device("cpu"), num_envs=2)
    tok_valid = args[1].clone()
    tok_valid[:, ::7] = False
    args = (args[0], tok_valid, *args[2:])

    packed.eval()
    full.eval()
    with torch.no_grad():
        packed_outputs = packed(*args)
        full_outputs = full(*args)
    for packed_value, full_value in zip(packed_outputs, full_outputs, strict=True):
        torch.testing.assert_close(packed_value, full_value, rtol=1e-5, atol=1e-6)


def test_dynamic_token_packing_preserves_action_slot_mapping() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = list(_batch(torch.device("cpu"), num_envs=1))
    selected = torch.tensor([0, 2, 3, 10, 20, 30])
    args[1].zero_()
    args[1][0, selected] = True
    args[2].zero_()
    args[2][0, [0, 3]] = KIND_JOKER
    args[2][0, [2, 10]] = KIND_HAND
    args[2][0, 20] = KIND_VOUCHER
    args[2][0, 30] = KIND_PACK_CARD
    args[3].zero_()
    args[4].fill_(-1)
    args[4][0, 0] = 0
    args[4][0, 3] = 1
    args[5].zero_()

    embedded = model._embed_with_semantics(*args[:6])
    packed = model._compact_embedded(*embedded, args[1], args[2], args[4])
    gather_index, compact_valid = packed[-2:]

    assert gather_index[0, 0].item() == 0
    assert torch.equal(gather_index[0, 1 : selected.numel() + 1], selected + 1)
    assert compact_valid[0, : selected.numel() + 1].all()

    mapped = gather_index.float().unsqueeze(-1).expand(-1, -1, 4)
    _, entity = model._scatter_compact_entities(mapped, gather_index, compact_valid)
    torch.testing.assert_close(
        entity[0, selected, 0],
        gather_index[0, 1 : selected.numel() + 1].float(),
    )


def test_full_deck_and_tag_capacity_is_finite() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = list(_batch(torch.device("cpu"), num_envs=1))
    args[1].fill_(True)
    args[2].zero_()
    args[3].fill_(1)
    args[4].fill_(0)
    args[5].zero_()
    args[6].zero_()
    args[7].zero_()
    args[7][0, 0] = True

    deck = args[0][:, DECK_FEATURE_START:HELD_TAG_FEATURE_START].view(
        NUM_DECK_TOKENS, D_DECK_FEATURE
    )
    deck[:, 0] = 1.0
    deck[:, 1] = torch.linspace(1.0 / NUM_BASE_CARDS, 1.0, NUM_DECK_TOKENS)
    deck[:, 2] = 0.5
    args[0][:, HELD_TAG_FEATURE_START:] = 1.0 / NUM_TAGS

    outputs = model(*args)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)


def test_all_illegal_action_mask_stays_finite() -> None:
    model, _ = _small_model(torch.device("cpu"))
    args = list(_batch(torch.device("cpu"), num_envs=1))
    args[7].zero_()
    logits, v_tac, v_mac, v_tac_logits, v_mac_logits = model(*args)
    assert all(
        bool(torch.isfinite(output).all())
        for output in (logits, v_tac, v_mac, v_tac_logits, v_mac_logits)
    )


def test_training_policy_and_both_cpu_loaders_are_equivalent(tmp_path: Path) -> None:
    model, cfg = _small_model(torch.device("cpu"))
    model.eval()
    args = _batch(torch.device("cpu"), num_envs=2)
    with torch.no_grad():
        expected = model(*args)

    checkpoint = tmp_path / "semantic.pt"
    state = model.state_dict()
    torch.save(
        {
            "ema": state,
            "model": state,
            "model_config": vars(cfg),
            "experiment_config": model.experiment_config,
            "global_step": 100,
            "update_idx": 2,
        },
        checkpoint,
    )
    loaded, meta = load_policy(checkpoint, device="cpu")
    cached = CpuModelCache(max_models=1).load(checkpoint)
    assert meta["weight_source"] == "ema"
    with torch.no_grad():
        loaded_outputs = loaded(*args)
        cached_outputs = cached(*args)
    for expected_tensor, loaded_tensor, cached_tensor in zip(
        expected, loaded_outputs, cached_outputs, strict=True
    ):
        assert torch.equal(expected_tensor, loaded_tensor)
        assert torch.equal(expected_tensor, cached_tensor)


@pytest.mark.parametrize(
    ("section", "field", "bad_value", "expected_error"),
    [
        ("architecture", None, "legacy_semantic_schema", ValueError),
        ("loop_config", "core_loops", 1, ValueError),
        ("conditioning", "stake_embedding", 9, ValueError),
        ("observation_schema", "token_features", 41, ValueError),
        (
            "semantic_relations",
            "effect_names",
            ["scoring", *SEMANTIC_EFFECT_NAMES[1:]],
            ValueError,
        ),
        ("semantic_relations", "latent_dim", 4, RuntimeError),
    ],
)
def test_policy_loaders_reject_incompatible_schema(
    tmp_path: Path,
    section: str,
    field: str | None,
    bad_value: object,
    expected_error: type[Exception],
) -> None:
    model, cfg = _small_model(torch.device("cpu"))
    payload = {
        "ema": model.state_dict(),
        "model": model.state_dict(),
        "model_config": vars(cfg),
        "experiment_config": deepcopy(model.experiment_config),
        "model_class": "SixTransformerRepNet",
        "global_step": 100,
        "update_idx": 2,
    }
    if field is None:
        payload["experiment_config"][section] = bad_value
    else:
        payload["experiment_config"][section][field] = bad_value

    checkpoint = tmp_path / f"bad-{section}-{field}.pt"
    torch.save(payload, checkpoint)
    match = section if expected_error is ValueError else "size mismatch"
    with pytest.raises(expected_error, match=match):
        load_policy(checkpoint, device="cpu")
    with pytest.raises(expected_error, match=match):
        CpuModelCache(max_models=1).load(checkpoint)


def test_policy_loaders_reject_top_level_model_class_mismatch(tmp_path: Path) -> None:
    model, cfg = _small_model(torch.device("cpu"))
    payload = {
        "ema": model.state_dict(),
        "model": model.state_dict(),
        "model_config": vars(cfg),
        "experiment_config": model.experiment_config,
        "model_class": "LLMStableLoopNet",
    }
    checkpoint = tmp_path / "wrong-top-level-class.pt"
    torch.save(payload, checkpoint)
    for loader in (load_policy, CpuModelCache(max_models=1).load):
        with pytest.raises(ValueError, match="model_class"):
            loader(checkpoint)


def test_production_parameter_budget_is_frozen() -> None:
    model = SixTransformerRepNet()
    assert sum(parameter.numel() for parameter in model.parameters()) == 7_921_368
