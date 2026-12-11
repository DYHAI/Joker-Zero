"""Six-layer Entity Transformer with lossless public context and effect semantics.

This architecture keeps the six-block recurrent layout and adds four structural changes:

- Separate stake and deck embeddings inject run context through FiLM.
- Boss and visible center-context embeddings give categorical IDs a non-ordinal representation.
- Every layer learns source/target entity-type relations and token-dependent effect relations.
- Static and dynamic card effects are represented explicitly. Face-down cards have an all-zero
  effect row while retaining only publicly visible prefix features.

Hand tokens are not assigned relative-position attention bias, treating the hand as a set.
Joker relative-position bias is retained because Blueprint/Brainstorm and trigger order matter.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    BLIND_SELECT_FEATURE_START,
    CARD_FEATURE_NAMES,
    CARD_FEATURE_PERISHABLE,
    CARD_FEATURE_PERISHABLE_TALLY,
    CONTENT_ROWS,
    D_DECK_FEATURE,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    DECK_FEATURE_NAMES,
    DECK_FEATURE_START,
    GLOBAL_CONTEXT_FEATURE_NAMES,
    GLOBAL_CORE_FEATURES,
    HELD_TAG_FEATURE_START,
    KIND_BOOSTER,
    KIND_CONSUMABLE,
    KIND_HAND,
    KIND_JOKER,
    KIND_PACK_CARD,
    KIND_SHOP_CARD,
    KIND_VOUCHER,
    MAX_BOOSTER_TOKENS,
    MAX_CONSUMABLE_TOKENS,
    MAX_HAND_TOKENS,
    MAX_JOKER_TOKENS,
    MAX_PACK_TOKENS,
    MAX_SHOP_CARD_TOKENS,
    MAX_TOKENS,
    MAX_VOUCHER_TOKENS,
    NUM_BASE_CARDS,
    NUM_BLINDS,
    NUM_CENTERS,
    NUM_CHALLENGES,
    NUM_DECK_TOKENS,
    NUM_ENTITY_ACTION_TYPES,
    NUM_HELD_TAG_FEATURES,
    NUM_TAGS,
    PLAYER_VIEW_AUDIT_FEATURE_START,
    TOKEN_LENGTH_BUCKETS,
    load_center_keys,
    load_content_table,
    token_length_bucket,
)
from prnt.llm6_arch.model import (
    BOOSTER_TYPE,
    CONSUMABLE_TYPE,
    FALLBACK_TYPE,
    GLOBAL_TYPE,
    HAND_TYPE,
    JOKER_TYPE,
    NUM_ENTITY_TYPES,
    PACK_TYPE,
    SHOP_TYPE,
    VOUCHER_TYPE,
    RMSNorm,
)
from prnt.model import NUM_KINDS, NUM_SLOTS, BalatroEntityNet, ModelConfig

NUM_STAKES = 8
NUM_DECKS_WITH_FALLBACK = 16
SEMANTIC_EFFECT_DIM = 28
OBSERVATION_SCHEMA_VERSION = 11
MODEL_RELEASE_VERSION = 11
if len(CARD_FEATURE_NAMES) != D_TOKEN:
    raise RuntimeError(
        f"card feature schema has {len(CARD_FEATURE_NAMES)} names, Rust emits {D_TOKEN}"
    )

if len(GLOBAL_CONTEXT_FEATURE_NAMES) != GLOBAL_CORE_FEATURES - 272:
    raise RuntimeError(
        "global context schema mismatch: "
        f"{len(GLOBAL_CONTEXT_FEATURE_NAMES)} names for "
        f"{GLOBAL_CORE_FEATURES - 272} appended features"
    )

if len(DECK_FEATURE_NAMES) != D_DECK_FEATURE:
    raise RuntimeError(f"deck feature schema has {len(DECK_FEATURE_NAMES)} names")

JOKER_PRESENT_EFFECT = 0
STATIC_SCORING_EFFECT = 1
XMULT_EFFECT = 2
RETRIGGER_EFFECT = 3
ECONOMY_EFFECT = 4
COPY_EFFECT = 5
DECK_MANIPULATION_EFFECT = 6
HAND_SIZE_EFFECT = 7
CARD_RESTRICTION_EFFECT = 8
ENHANCEMENT_EFFECT = 9
SEAL_EFFECT = 10
EDITION_EFFECT = 11
RENTAL_EFFECT = 12
PERISHABLE_EFFECT = 13
ETERNAL_EFFECT = 14
CONSUMABLE_EFFECT = 15
TAROT_EFFECT = 16
PLANET_EFFECT = 17
SPECTRAL_EFFECT = 18
MODIFICATION_EFFECT = 19
CONVERSION_EFFECT = 20
RANDOMIZATION_EFFECT = 21
RULE_BENDING_EFFECT = 22
SHOP_JOKER_SYNERGY_EFFECT = 23
SHOP_HAND_SYNERGY_EFFECT = 24
NEEDS_HAND_TARGETS_EFFECT = 25
ENHANCEMENT_GATE_EFFECT = 26
PERISHABLE_URGENCY_EFFECT = 27

SEMANTIC_EFFECT_NAMES: tuple[str, ...] = (
    "joker_present",
    "static_scoring",
    "xmult",
    "retrigger",
    "economy",
    "copy",
    "deck_manipulation",
    "hand_size",
    "card_restriction",
    "enhancement",
    "seal",
    "edition",
    "rental",
    "perishable",
    "eternal",
    "consumable",
    "tarot",
    "planet",
    "spectral",
    "modification",
    "conversion",
    "randomization",
    "rule_bending",
    "shop_joker_synergy",
    "shop_hand_synergy",
    "needs_hand_targets",
    "enhancement_gate",
    "perishable_urgency",
)

# Stable Balatro keys are deliberately used instead of row indices. ``jackdaw_data::CENTERS``
# is generated data and its order is not a public semantic contract.
RETRIGGER_JOKER_KEYS = frozenset(
    {
        "j_mime",
        "j_dusk",
        "j_hack",
        "j_sock_and_buskin",
        "j_hanging_chad",
        # jackdaw_data uses the upstream Balatro key spelling "selzer".
        "j_selzer",
    }
)
ECONOMY_JOKER_KEYS = frozenset(
    {
        "j_credit_card",
        "j_business",
        "j_egg",
        "j_rocket",
        "j_midas_mask",
        "j_gift",
        "j_reserved_parking",
        "j_to_the_moon",
        "j_golden",
        "j_bull",
        "j_trading",
        "j_ticket",
    }
)
COPY_JOKER_KEYS = frozenset({"j_blueprint", "j_brainstorm"})
DECK_MANIPULATION_JOKER_KEYS = frozenset(
    {"j_dna", "j_vampire", "j_hologram", "j_certificate"}
)
HAND_SIZE_JOKER_KEYS = frozenset({"j_juggler", "j_troubadour", "j_stuntman"})
RULE_BENDING_JOKER_KEYS = frozenset(
    {"j_four_fingers", "j_splash", "j_shortcut", "j_smeared", "j_pareidolia"}
)
MODIFICATION_CONSUMABLE_KEYS = frozenset(
    {
        "c_magician",
        "c_empress",
        "c_heirophant",
        "c_lovers",
        "c_chariot",
        "c_justice",
        "c_strength",
        "c_death",
        "c_devil",
        "c_tower",
    }
)
CONVERSION_CONSUMABLE_KEYS = frozenset({"c_star", "c_moon", "c_sun", "c_world"})
ODDS_JOKER_KEYS = frozenset(
    {
        "j_8_ball",
        "j_business",
        "j_space",
        "j_gros_michel",
        "j_cavendish",
        "j_bloodstone",
        "j_reserved_parking",
        "j_hallucination",
    }
)
RANDOMIZATION_CENTER_KEYS = ODDS_JOKER_KEYS | frozenset(
    {
        "j_oops",
        "j_misprint",
        "j_chaos",
        "j_idol",
        "j_mail",
        "j_ancient",
        "j_castle",
        "j_certificate",
        "m_lucky",
        "m_glass",
        "c_wheel_of_fortune",
    }
)
ENHANCEMENT_GATE_JOKER_KEYS = frozenset(
    {"j_steel_joker", "j_stone", "j_lucky_cat", "j_ticket", "j_glass"}
)

# Shop compatibility uses effect signatures rather than raw scoring strength. Otherwise almost
# every scoring Joker appears compatible with every scoring shop card.
SEMANTIC_SIGNATURE_INDICES = (
    RETRIGGER_EFFECT,
    ECONOMY_EFFECT,
    COPY_EFFECT,
    DECK_MANIPULATION_EFFECT,
    HAND_SIZE_EFFECT,
    CARD_RESTRICTION_EFFECT,
    ENHANCEMENT_EFFECT,
    SEAL_EFFECT,
    EDITION_EFFECT,
    RENTAL_EFFECT,
    PERISHABLE_EFFECT,
    ETERNAL_EFFECT,
    CONSUMABLE_EFFECT,
    TAROT_EFFECT,
    PLANET_EFFECT,
    SPECTRAL_EFFECT,
    MODIFICATION_EFFECT,
    CONVERSION_EFFECT,
    RANDOMIZATION_EFFECT,
    RULE_BENDING_EFFECT,
    NEEDS_HAND_TARGETS_EFFECT,
    ENHANCEMENT_GATE_EFFECT,
    PERISHABLE_URGENCY_EFFECT,
)


def _validate_model_config(cfg: ModelConfig) -> None:
    if cfg.n_layers != 6:
        raise ValueError("SixTransformerRepNet requires exactly six transformer blocks")


class SemanticTransformerBlock(nn.Module):
    """Stable block with per-layer regional, effect, and run-condition attention modulation."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        semantic_dim: int = 8,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if semantic_dim < 1:
            raise ValueError("semantic_dim must be positive")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.semantic_dim = semantic_dim

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_gate = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

        # Layer-specific structural priors. Hand relative position is deliberately absent.
        self.type_relation_bias = nn.Parameter(
            torch.zeros(n_heads, NUM_ENTITY_TYPES, NUM_ENTITY_TYPES)
        )
        self.joker_rel_bias = nn.Parameter(torch.zeros(n_heads, 2 * MAX_JOKER_TOKENS - 1))
        self.semantic_q = nn.Linear(SEMANTIC_EFFECT_DIM, n_heads * semantic_dim, bias=False)
        self.semantic_k = nn.Linear(SEMANTIC_EFFECT_DIM, n_heads * semantic_dim, bias=False)

        # Zero initialization makes both FiLM paths exact identities at step zero.
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2))
        nn.init.normal_(self.gate_up.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2))
        nn.init.normal_(self.semantic_q.weight, std=0.02)
        nn.init.normal_(self.semantic_k.weight, std=0.02)
        nn.init.zeros_(self.attn_gate)

    def attention_bias(
        self,
        base_bias: torch.Tensor,
        entity_type_ids: torch.Tensor,
        semantic_effects: torch.Tensor,
        dtype: torch.dtype,
        joker_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build `(B|1, H, S, S)` regional plus token-effect attention bias."""
        batch, seq, _ = semantic_effects.shape
        if entity_type_ids.ndim == 1:
            typed = self.type_relation_bias[
                :, entity_type_ids[:, None], entity_type_ids[None, :]
            ].unsqueeze(0)
        else:
            left = entity_type_ids[:, :, None].expand(batch, seq, seq)
            right = entity_type_ids[:, None, :].expand(batch, seq, seq)
            typed = self.type_relation_bias[:, left, right].permute(1, 0, 2, 3)
        typed = typed.to(dtype)

        semantic = semantic_effects.to(dtype=self.semantic_q.weight.dtype)
        q = self.semantic_q(semantic).view(batch, seq, self.n_heads, self.semantic_dim)
        k = self.semantic_k(semantic).view(batch, seq, self.n_heads, self.semantic_dim)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        effect_bias = torch.einsum("bhid,bhjd->bhij", q, k)
        effect_bias = torch.tanh(effect_bias / math.sqrt(self.semantic_dim)).to(dtype)

        if joker_slots is None:
            joker_bias = torch.zeros(
                (1, self.n_heads, seq, seq), device=base_bias.device, dtype=dtype
            )
        else:
            joker_slots = joker_slots.long()
            valid = joker_slots >= 0
            relative = (
                joker_slots[:, :, None] - joker_slots[:, None, :] + (MAX_JOKER_TOKENS - 1)
            ).clamp(0, 2 * MAX_JOKER_TOKENS - 2)
            joker_bias = (
                self.joker_rel_bias[:, relative.reshape(-1)]
                .transpose(0, 1)
                .reshape(batch, seq, seq, self.n_heads)
                .permute(0, 3, 1, 2)
                .to(dtype)
            )
            joker_valid = (valid[:, :, None] & valid[:, None, :]).unsqueeze(1)
            joker_bias = joker_bias.masked_fill(~joker_valid, 0.0)
        return base_bias + typed + joker_bias + effect_bias

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        *,
        condition: torch.Tensor,
        entity_type_ids: torch.Tensor,
        semantic_effects: torch.Tensor,
        joker_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq, dim = x.shape
        scale, shift = self.film(condition).to(x.dtype).chunk(2, dim=-1)
        global_token = x[:, :1] * (1.0 + scale[:, None, :]) + shift[:, None, :]
        x = torch.cat([global_token, x[:, 1:]], dim=1)
        layer_bias = self.attention_bias(
            attn_bias,
            entity_type_ids,
            semantic_effects,
            x.dtype,
            joker_slots=joker_slots,
        )

        hidden = self.norm1(x)
        qkv = self.qkv(hidden).view(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=layer_bias)
        gate = torch.sigmoid(self.attn_gate).unsqueeze(0).unsqueeze(-2)
        attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq, dim)
        x = x + self.proj(attended)

        hidden = self.norm2(x)
        gate, value = self.gate_up(hidden).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class SixTransformerRepNet(BalatroEntityNet):
    """Six-block recurrent Entity Transformer conditioned on stake, deck, and card effects."""

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        *,
        core_loops: int = 2,
        injection_scale: float = 0.5,
        semantic_dim: int = 8,
        dynamic_tokens: bool = True,
        token_bucket_override: int | None = None,
    ) -> None:
        resolved = cfg or ModelConfig(n_layers=6, n_heads=4, d_ff=672)
        _validate_model_config(resolved)
        if core_loops < 1:
            raise ValueError("core_loops must be >= 1")
        if injection_scale < 0.0:
            raise ValueError("injection_scale must be non-negative")

        super().__init__(resolved)
        self.core_loops = core_loops
        self.injection_scale = injection_scale
        self.semantic_dim = semantic_dim
        self.dynamic_tokens = dynamic_tokens
        self.token_bucket_override = token_bucket_override
        self._init_semantic_modules(self.cfg.d_model)

    def _init_semantic_modules(self, d: int) -> None:
        """Initialize the representation, conditioning, and action modules shared by variants."""
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_CORE_FEATURES, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.deck_base_emb = nn.Embedding(NUM_BASE_CARDS + 1, d)
        self.deck_slot_proj = nn.Sequential(
            nn.Linear(D_DECK_FEATURE, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.deck_summary_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.in_norm = RMSNorm(d)
        self.blocks = nn.ModuleList(
            [
                SemanticTransformerBlock(
                    d,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    semantic_dim=self.semantic_dim,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(d)

        self.stake_emb = nn.Embedding(NUM_STAKES, d)
        self.deck_emb = nn.Embedding(NUM_DECKS_WITH_FALLBACK, d)
        self.boss_emb = nn.Embedding(NUM_BLINDS + 1, d)
        self.blind_state_emb = nn.Embedding(7, d)
        self.tag_emb = nn.Embedding(NUM_TAGS + 1, d)
        self.hand_type_emb = nn.Embedding(13, d)
        self.challenge_emb = nn.Embedding(NUM_CHALLENGES + 1, d)
        self.blind_slot_pos_emb = nn.Embedding(3, d)
        self.held_tag_pos_emb = nn.Embedding(NUM_HELD_TAG_FEATURES, d)
        self.stake_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.deck_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.boss_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.center_context_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.blind_select_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.run_semantics_adapter = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.blind_slot_proj = nn.Sequential(
            nn.Linear(5 * d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.held_tag_slot_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.stake_adapter[-1].weight)
        nn.init.zeros_(self.stake_adapter[-1].bias)
        nn.init.zeros_(self.deck_adapter[-1].weight)
        nn.init.zeros_(self.deck_adapter[-1].bias)
        nn.init.zeros_(self.boss_adapter[-1].weight)
        nn.init.zeros_(self.boss_adapter[-1].bias)
        nn.init.zeros_(self.center_context_adapter[-1].weight)
        nn.init.zeros_(self.center_context_adapter[-1].bias)
        nn.init.zeros_(self.blind_select_adapter[-1].weight)
        nn.init.zeros_(self.blind_select_adapter[-1].bias)
        nn.init.zeros_(self.run_semantics_adapter[-1].weight)
        nn.init.zeros_(self.run_semantics_adapter[-1].bias)
        self.condition_shift = nn.Parameter(torch.zeros(d))

        self.register_buffer(
            "kind_entity_type_ids",
            self._make_kind_entity_type_ids(),
            persistent=False,
        )
        self.register_buffer(
            "semantic_center_effects",
            self._make_semantic_center_effects(),
            persistent=False,
        )

    @staticmethod
    def _make_kind_entity_type_ids() -> torch.Tensor:
        types = torch.full((NUM_KINDS,), FALLBACK_TYPE, dtype=torch.long)
        types[KIND_HAND] = HAND_TYPE
        types[KIND_JOKER] = JOKER_TYPE
        types[KIND_CONSUMABLE] = CONSUMABLE_TYPE
        types[KIND_SHOP_CARD] = SHOP_TYPE
        types[KIND_VOUCHER] = VOUCHER_TYPE
        types[KIND_BOOSTER] = BOOSTER_TYPE
        types[KIND_PACK_CARD] = PACK_TYPE
        return types

    @staticmethod
    def _make_semantic_center_effects() -> torch.Tensor:
        """Build effect tags from the public static table and stable center keys."""
        content = torch.from_numpy(load_content_table().copy())
        effects = torch.zeros((CONTENT_ROWS, SEMANTIC_EFFECT_DIM), dtype=torch.float32)
        if content.shape[0] != CONTENT_ROWS:
            raise ValueError("content table row count changed")

        center_keys = load_center_keys()
        key_to_row = {key: index + 1 for index, key in enumerate(center_keys)}

        joker_set = content[:, 0] > 0.5
        effects[:, JOKER_PRESENT_EFFECT] = joker_set.float()
        effects[:, STATIC_SCORING_EFFECT] = (
            content[:, 18:21].abs().sum(dim=1) + content[:, 22].abs() > 0
        ).float()
        effects[:, XMULT_EFFECT] = (content[:, 21].abs() > 0).float()
        effects[:, HAND_SIZE_EFFECT] = (content[:, 23].abs() > 0).float()
        effects[:, CARD_RESTRICTION_EFFECT] = (
            (content[:, 25].abs() + content[:, 26].abs()) > 0
        ).float()
        effects[:, CONSUMABLE_EFFECT] = (content[:, 12] > 0.5).float()
        effects[:, TAROT_EFFECT] = content[:, 1]
        effects[:, PLANET_EFFECT] = content[:, 2]
        effects[:, SPECTRAL_EFFECT] = content[:, 3]
        effects[:, RANDOMIZATION_EFFECT] = (content[:, 31] > 0.5).float()
        effects[:, NEEDS_HAND_TARGETS_EFFECT] = (
            (content[:, 25] + content[:, 26]) > 0
        ).float()
        effects[:, ENHANCEMENT_GATE_EFFECT] = (content[:, 30] > 0.5).float()

        def tag(center_keys_set: frozenset[str], effect_index: int) -> None:
            missing = center_keys_set.difference(key_to_row)
            if missing:
                raise ValueError(
                    f"unknown center keys for effect {SEMANTIC_EFFECT_NAMES[effect_index]}: "
                    f"{sorted(missing)}"
                )
            rows = torch.tensor(
                sorted(key_to_row[key] for key in center_keys_set),
                dtype=torch.long,
            )
            effects[rows, effect_index] = 1.0

        tag(RETRIGGER_JOKER_KEYS, RETRIGGER_EFFECT)
        tag(ECONOMY_JOKER_KEYS, ECONOMY_EFFECT)
        tag(COPY_JOKER_KEYS, COPY_EFFECT)
        tag(DECK_MANIPULATION_JOKER_KEYS, DECK_MANIPULATION_EFFECT)
        tag(HAND_SIZE_JOKER_KEYS, HAND_SIZE_EFFECT)
        tag(MODIFICATION_CONSUMABLE_KEYS, MODIFICATION_EFFECT)
        tag(CONVERSION_CONSUMABLE_KEYS, CONVERSION_EFFECT)
        tag(RULE_BENDING_JOKER_KEYS, RULE_BENDING_EFFECT)
        tag(RANDOMIZATION_CENTER_KEYS, RANDOMIZATION_EFFECT)
        return effects

    @property
    def experiment_config(self) -> dict[str, Any]:
        return {
            "architecture": "six_transformer_rep_lossless_public_context_fixed_loop",
            "release_version": MODEL_RELEASE_VERSION,
            "implementation_revision": 6,
            "model_class": type(self).__name__,
            "model_config": asdict(self.cfg),
            "observation_schema": {
                "version": OBSERVATION_SCHEMA_VERSION,
                "action_dim": ACTION_DIM,
                "entity_action_layout": {
                    "kind": "shared_action_type_x_global_token_pointer",
                    "entity_action_types": NUM_ENTITY_ACTION_TYPES,
                    "token_indices": MAX_TOKENS,
                    "token_index_semantics": "runtime packed entity position",
                },
                "global_features": D_GLOBAL,
                "global_core_features": GLOBAL_CORE_FEATURES,
                "global_context_start": 272,
                "global_context_feature_names": list(GLOBAL_CONTEXT_FEATURE_NAMES),
                "deck_set": {
                    "start": DECK_FEATURE_START,
                    "tokens": NUM_DECK_TOKENS,
                    "feature_names": list(DECK_FEATURE_NAMES),
                    "fusion": "permutation-invariant masked pooled set encoder",
                },
                "held_tag_order": {
                    "start": HELD_TAG_FEATURE_START,
                    "features": NUM_HELD_TAG_FEATURES,
                },
                "token_features": D_TOKEN,
                "max_entity_tokens": MAX_TOKENS,
                "entity_pool": {
                    "mode": "shared_dynamic",
                    "preallocated_zone_slices": False,
                    "packing": "active entities packed contiguously by kind",
                    "semantic_type_source": "tok_kind",
                },
                "token_packing": {
                    "enabled": self.dynamic_tokens,
                    "strategy": (
                        "active tokens first, padded to the next compile-friendly bucket"
                        if self.dynamic_tokens
                        else "fixed global + entity sequence; inactive keys masked in place"
                    ),
                    "length_buckets": (
                        list(TOKEN_LENGTH_BUCKETS)
                        if self.dynamic_tokens
                        else [MAX_TOKENS + 1]
                    ),
                },
                "legacy_zone_sizes": {
                    "hand": MAX_HAND_TOKENS,
                    "joker": MAX_JOKER_TOKENS,
                    "consumable": MAX_CONSUMABLE_TOKENS,
                    "shop_card": MAX_SHOP_CARD_TOKENS,
                    "voucher": MAX_VOUCHER_TOKENS,
                    "booster": MAX_BOOSTER_TOKENS,
                    "pack": MAX_PACK_TOKENS,
                },
                "preview_features": D_PREVIEW,
                "card_feature_names": list(CARD_FEATURE_NAMES),
                "perishable": {
                    "presence_feature": CARD_FEATURE_PERISHABLE,
                    "remaining_feature": CARD_FEATURE_PERISHABLE_TALLY,
                    "face_down_policy": "zeroed",
                },
            },
            "loop_config": {
                "prelude_blocks": 1,
                "core_blocks": 4,
                "core_loops": self.core_loops,
                "coda_blocks": 1,
                "block_passes": 1 + 4 * self.core_loops + 1,
                "injection_scale": self.injection_scale,
            },
            "conditioning": {
                "stake_embedding": NUM_STAKES,
                "deck_embedding": NUM_DECKS_WITH_FALLBACK,
                "boss_embedding": NUM_BLINDS + 1,
                "center_context_embedding": NUM_CENTERS + 1,
                "blind_state_embedding": 7,
                "tag_embedding": NUM_TAGS + 1,
                "hand_type_embedding": 13,
                "challenge_embedding": NUM_CHALLENGES + 1,
                "blind_slot_position_embedding": 3,
                "held_tag_position_embedding": NUM_HELD_TAG_FEATURES,
                "stake_adapter": "separate MLP, zero-initialized output",
                "deck_adapter": "separate MLP, zero-initialized output",
                "boss_adapter": "separate MLP, zero-initialized output",
                "center_context_adapter": "shared center/content input, zero-initialized output",
                "blind_select_adapter": "three blind choices, states, tags, orbital hands",
                "run_semantics_adapter": "challenge category and most-played hand",
                "blind_slot_fusion": "per-slot nonlinear encoder before slot sum",
                "held_tag_fusion": "position-aware nonlinear encoder preserving trigger order",
                "film": "global token + every transformer block, zero-initialized",
                "raw_stake_scalar_retained": True,
                "raw_deck_one_hot_retained": True,
                "raw_boss_id_retained": True,
                "raw_target_and_last_center_ids_retained": True,
            },
            "joker_relative_bias": {
                "layout": "runtime Joker slots from tok_slot",
                "offsets": 2 * MAX_JOKER_TOKENS - 1,
            },
            "semantic_relations": {
                "effect_dim": SEMANTIC_EFFECT_DIM,
                "latent_dim": self.semantic_dim,
                "effect_names": list(SEMANTIC_EFFECT_NAMES),
                "region_bias": "per-layer source_type x target_type x head",
                "effect_bias": "per-layer token Q/K effect interaction",
                "shop_synergy": "explicit semantic overlap with owned Jokers and Hand",
                "static_effect_source": "stable center keys validated against CENTERS",
                "hand_order_bias": "none",
                "joker_order_bias": "retained",
                "face_down_effects": "zeroed",
            },
            "loop_version": 1,
        }

    def _run_conditioned_blocks(
        self,
        x: torch.Tensor,
        base_bias: torch.Tensor,
        condition: torch.Tensor,
        semantic_effects: torch.Tensor,
        entity_type_ids: torch.Tensor,
        joker_slots: torch.Tensor,
        blocks: list[nn.Module],
    ) -> torch.Tensor:
        use_bf16 = self.cfg.use_bf16_trunk and x.device.type == "cuda"
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for block in blocks:
                x = block(
                    x,
                    base_bias,
                    condition=condition,
                    entity_type_ids=entity_type_ids,
                    semantic_effects=semantic_effects,
                    joker_slots=joker_slots,
                )
        return x

    def _effect_features(
        self,
        tok_valid: torch.Tensor,
        tok_center: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> torch.Tensor:
        center_idx = tok_center.long().clamp(0, CONTENT_ROWS - 1)
        static = self.semantic_center_effects[center_idx].to(tok_feats.dtype)

        # Dynamic card modifiers are public observation features. They are only admitted for
        # face-up cards (center row > 0), preserving zero leakage on face-down cards.
        dynamic = torch.zeros_like(static)
        dynamic[..., ENHANCEMENT_EFFECT] = (tok_feats[..., 10:12] > 0).any(
            dim=-1
        ).to(tok_feats.dtype)
        dynamic[..., SEAL_EFFECT] = (tok_feats[..., 16] > 0).to(tok_feats.dtype)
        dynamic[..., EDITION_EFFECT] = (tok_feats[..., 12:16].sum(dim=-1) > 0).to(
            tok_feats.dtype
        )
        dynamic[..., RENTAL_EFFECT] = tok_feats[..., 20]
        dynamic[..., PERISHABLE_EFFECT] = tok_feats[..., CARD_FEATURE_PERISHABLE]
        dynamic[..., PERISHABLE_URGENCY_EFFECT] = (
            tok_feats[..., CARD_FEATURE_PERISHABLE]
            * (tok_feats[..., CARD_FEATURE_PERISHABLE_TALLY] <= 0.2).to(tok_feats.dtype)
        )
        dynamic[..., ETERNAL_EFFECT] = tok_feats[..., 18]
        dynamic[..., CARD_RESTRICTION_EFFECT] = torch.maximum(
            dynamic[..., CARD_RESTRICTION_EFFECT].clone(),
            tok_feats[..., 17],
        )

        face_up = (tok_valid & (center_idx > 0)).unsqueeze(-1)
        effects = torch.where(
            face_up,
            (static + dynamic).clamp(max=1.0),
            torch.zeros_like(static),
        )
        return torch.cat([torch.zeros_like(effects[:, :1]), effects], dim=1)

    def _add_context_synergy(
        self,
        effects: torch.Tensor,
        valid_seq: torch.Tensor,
        entity_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Encode shop-card compatibility with the visible current Joker/Hand build."""
        present = effects[..., list(SEMANTIC_SIGNATURE_INDICES)] > 0
        intersection = (present[:, :, None, :] & present[:, None, :, :]).sum(dim=-1)
        union = (present[:, :, None, :] | present[:, None, :, :]).sum(dim=-1)
        similarity = intersection.to(effects.dtype) / union.clamp_min(1).to(effects.dtype)
        # Operate on the already compacted execution sequence. This keeps small token buckets
        # small even though the model reserves 255 semantic entity slots.
        types = entity_type_ids.unsqueeze(1)
        valid = valid_seq.unsqueeze(1)
        joker_context = valid & (types == JOKER_TYPE)
        hand_context = valid & (types == HAND_TYPE)
        source_types = entity_type_ids.unsqueeze(1)
        shop_source = (
            (
                (source_types == SHOP_TYPE)
                | (source_types == VOUCHER_TYPE)
                | (source_types == BOOSTER_TYPE)
                | (source_types == PACK_TYPE)
            )
            & valid
        ).squeeze(1)

        def context_similarity(context: torch.Tensor) -> torch.Tensor:
            has_context = context.any(dim=-1)
            masked = similarity.masked_fill(~context, float("-inf")).amax(dim=-1)
            return torch.where(has_context, masked, torch.zeros_like(masked))

        joker_similarity = context_similarity(joker_context) * shop_source
        hand_similarity = context_similarity(hand_context) * shop_source
        effects = effects.clone()
        effects[..., SHOP_JOKER_SYNERGY_EFFECT] = joker_similarity.to(effects.dtype)
        effects[..., SHOP_HAND_SYNERGY_EFFECT] = hand_similarity.to(effects.dtype)
        return effects

    def _embed_inputs(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed entities with slot identity only in zones whose order is semantically real."""
        batch = global_feats.shape[0]
        device = global_feats.device
        use_bf16 = self.cfg.use_bf16_trunk and device.type == "cuda"

        center_idx = tok_center.long().clamp(0, CONTENT_ROWS - 1)
        kind_idx = tok_kind.long().clamp(0, NUM_KINDS - 1)
        slot_idx = (tok_slot.long() + 1).clamp(0, NUM_SLOTS - 1)
        # Hand is an unordered set. Keep Joker slots because Blueprint/Brainstorm and trigger
        # order matter; all other zones already arrive with slot_pos=-1.
        slot_idx = torch.where(tok_kind == KIND_HAND, torch.zeros_like(slot_idx), slot_idx)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            content_vec = self.content_table[center_idx]
            entity_input = (
                self.kind_emb(kind_idx)
                + self.center_emb(center_idx)
                + self.content_proj(content_vec)
                + self.slot_emb(slot_idx)
                + self.feat_proj(tok_feats)
            )
            deck_flat = global_feats[
                :, DECK_FEATURE_START : DECK_FEATURE_START
                + NUM_DECK_TOKENS * D_DECK_FEATURE
            ].view(batch, NUM_DECK_TOKENS, D_DECK_FEATURE)
            deck_valid = deck_flat[..., 0] > 0.5
            deck_base_idx = (
                torch.round(deck_flat[..., 1] * NUM_BASE_CARDS).long() - 1
            ).clamp(0, NUM_BASE_CARDS)
            deck_center_idx = (
                torch.round(deck_flat[..., 2] * NUM_CENTERS).long() - 1
            ).clamp(0, NUM_CENTERS)
            deck_slots = (
                self.deck_slot_proj(deck_flat)
                + self.deck_base_emb(deck_base_idx)
                + self.center_emb(deck_center_idx)
                + self.content_proj(self.content_table[deck_center_idx])
            )
            deck_summary = (deck_slots * deck_valid.unsqueeze(-1)).sum(dim=1)
            global_input = (
                self.global_proj(global_feats[:, :GLOBAL_CORE_FEATURES])
                + self.deck_summary_proj(deck_summary)
            ).unsqueeze(1)
            x = self.in_norm(torch.cat([global_input, entity_input], dim=1))

            attn_bias = self._build_structural_bias(device, x.dtype)
            valid_seq = torch.cat(
                [torch.ones((batch, 1), device=device, dtype=torch.bool), tok_valid],
                dim=1,
            )
            pad_bias = torch.zeros(
                (batch, 1, 1, MAX_TOKENS + 1),
                device=device,
                dtype=x.dtype,
            )
            pad_bias = pad_bias.masked_fill(~valid_seq[:, None, None, :], float("-inf"))
        return x, attn_bias + pad_bias

    def _embed_with_semantics(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = global_feats.shape[0]
        device = global_feats.device
        x, base_bias = self._embed_inputs(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        stake_idx = torch.round(global_feats[:, 233].float() * 8.0).long() - 1
        stake_idx = stake_idx.clamp(0, NUM_STAKES - 1)
        deck_one_hot = global_feats[:, 256:272]
        fallback_idx = torch.full(
            (global_feats.shape[0],),
            NUM_DECKS_WITH_FALLBACK - 1,
            dtype=torch.long,
            device=global_feats.device,
        )
        deck_idx = torch.where(
            deck_one_hot.abs().sum(dim=-1) > 0.5,
            deck_one_hot.argmax(dim=-1),
            fallback_idx,
        )
        boss_idx = torch.round(global_feats[:, 46] * NUM_BLINDS).long() - 1
        boss_idx = torch.where(
            boss_idx >= 0,
            boss_idx,
            torch.full_like(boss_idx, NUM_BLINDS),
        ).clamp(0, NUM_BLINDS)
        center_ids = torch.stack(
            [
                torch.round(global_feats[:, 44] * NUM_CENTERS).long() - 1,
                torch.round(global_feats[:, 45] * NUM_CENTERS).long() - 1,
            ],
            dim=1,
        ).clamp(0, NUM_CENTERS)
        center_context = (
            self.center_emb(center_ids).sum(dim=1)
            + self.content_proj(self.content_table[center_ids]).sum(dim=1)
        )
        choice_idx = (
            torch.round(
                global_feats[
                    :,
                    BLIND_SELECT_FEATURE_START : BLIND_SELECT_FEATURE_START + 3,
                ]
                * NUM_BLINDS
            ).long()
            - 1
        )
        choice_idx = torch.where(
            choice_idx >= 0,
            choice_idx,
            torch.full_like(choice_idx, NUM_BLINDS),
        ).clamp(0, NUM_BLINDS)
        state_idx = (
            torch.round(
                global_feats[
                    :,
                    BLIND_SELECT_FEATURE_START + 3 : BLIND_SELECT_FEATURE_START + 6,
                ]
                * 6.0
            ).long()
            - 1
        )
        state_idx = torch.where(
            state_idx >= 0,
            state_idx,
            torch.full_like(state_idx, 6),
        ).clamp(0, 6)
        tag_idx = (
            torch.round(
                global_feats[
                    :,
                    BLIND_SELECT_FEATURE_START + 9 : BLIND_SELECT_FEATURE_START + 12,
                ]
                * NUM_TAGS
            ).long()
            - 1
        )
        tag_idx = torch.where(
            tag_idx >= 0,
            tag_idx,
            torch.full_like(tag_idx, NUM_TAGS),
        ).clamp(0, NUM_TAGS)
        orbital_idx = (
            torch.round(
                global_feats[
                    :,
                    BLIND_SELECT_FEATURE_START + 12 : BLIND_SELECT_FEATURE_START + 15,
                ]
                * 12.0
            ).long()
            - 1
        )
        orbital_idx = torch.where(
            orbital_idx >= 0,
            orbital_idx,
            torch.full_like(orbital_idx, 12),
        ).clamp(0, 12)
        held_tag_idx = (
            torch.round(
                global_feats[
                    :, HELD_TAG_FEATURE_START : HELD_TAG_FEATURE_START + NUM_HELD_TAG_FEATURES
                ]
                * NUM_TAGS
            ).long()
            - 1
        )
        held_tag_idx = torch.where(
            held_tag_idx >= 0,
            held_tag_idx,
            torch.full_like(held_tag_idx, NUM_TAGS),
        ).clamp(0, NUM_TAGS)
        blind_slot_pos = torch.arange(3, device=device).unsqueeze(0).expand(batch, -1)
        blind_slot_features = torch.cat(
            [
                self.boss_emb(choice_idx),
                self.blind_state_emb(state_idx),
                self.tag_emb(tag_idx),
                self.hand_type_emb(orbital_idx),
                self.blind_slot_pos_emb(blind_slot_pos),
            ],
            dim=-1,
        )
        blind_select_context = self.blind_slot_proj(blind_slot_features).sum(dim=1)
        held_tag_pos = torch.arange(
            NUM_HELD_TAG_FEATURES,
            device=device,
        ).unsqueeze(0).expand(batch, -1)
        held_tag_features = torch.cat(
            [
                self.tag_emb(held_tag_idx),
                self.held_tag_pos_emb(held_tag_pos),
            ],
            dim=-1,
        )
        held_tag_context = (
            self.held_tag_slot_proj(held_tag_features)
            * (held_tag_idx < NUM_TAGS).unsqueeze(-1)
        ).sum(dim=1)
        blind_select_context = blind_select_context + held_tag_context
        challenge_idx = global_feats[
            :,
            PLAYER_VIEW_AUDIT_FEATURE_START : PLAYER_VIEW_AUDIT_FEATURE_START
            + NUM_CHALLENGES
            + 1,
        ].argmax(dim=-1)
        most_played_idx = torch.round(global_feats[:, 231] * 12.0).long() - 1
        most_played_idx = most_played_idx.clamp(0, 12)
        run_semantics_context = (
            self.challenge_emb(challenge_idx) + self.hand_type_emb(most_played_idx)
        )
        condition = self.stake_adapter(self.stake_emb(stake_idx))
        condition = condition + self.deck_adapter(self.deck_emb(deck_idx))
        condition = condition + self.boss_adapter(self.boss_emb(boss_idx))
        condition = condition + self.center_context_adapter(center_context)
        condition = condition + self.blind_select_adapter(blind_select_context)
        condition = condition + self.run_semantics_adapter(run_semantics_context)
        condition = condition + self.condition_shift
        x = torch.cat(
            [x[:, :1] + condition.to(x.dtype)[:, None, :], x[:, 1:]],
            dim=1,
        )
        semantic_effects = self._effect_features(tok_valid, tok_center, tok_feats)
        return x, base_bias, condition, semantic_effects

    @staticmethod
    def _token_length_bucket(length: int) -> int:
        return token_length_bucket(length - 1)

    def _compact_embedded(
        self,
        x: torch.Tensor,
        base_bias: torch.Tensor,
        condition: torch.Tensor,
        semantic_effects: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_slot: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Place active tokens first and trim to a compile-friendly length bucket."""
        batch = x.shape[0]
        device = x.device
        valid_seq = torch.cat(
            [torch.ones((batch, 1), device=device, dtype=torch.bool), tok_valid],
            dim=1,
        )
        if self.token_bucket_override is not None:
            compact_len = self.token_bucket_override
        else:
            active_max = int(valid_seq.sum(dim=1).amax().item())
            compact_len = (
                self._token_length_bucket(active_max) if self.dynamic_tokens else MAX_TOKENS + 1
            )
        gather_index = torch.argsort(
            (~valid_seq).to(torch.int8),
            dim=1,
            stable=True,
        )[:, :compact_len]
        compact_valid = valid_seq.gather(1, gather_index)
        compact_x = x.gather(
            1,
            gather_index.unsqueeze(-1).expand(-1, -1, x.shape[-1]),
        )
        compact_effects = semantic_effects.gather(
            1,
            gather_index.unsqueeze(-1).expand(-1, -1, semantic_effects.shape[-1]),
        )
        type_seq = torch.cat(
            [
                torch.full((batch, 1), GLOBAL_TYPE, dtype=torch.long, device=device),
                self.kind_entity_type_ids[tok_kind.long()],
            ],
            dim=1,
        )
        compact_types = type_seq.gather(1, gather_index)
        compact_effects = self._add_context_synergy(
            compact_effects,
            compact_valid,
            compact_types,
        )
        slots_with_global = torch.cat(
            [
                torch.full((batch, 1), -1, dtype=tok_slot.dtype, device=device),
                tok_slot,
            ],
            dim=1,
        )
        compact_joker_slots = slots_with_global.gather(1, gather_index)
        compact_joker_slots = torch.where(
            compact_types == JOKER_TYPE,
            compact_joker_slots,
            torch.full_like(compact_joker_slots, -1),
        )

        # SixTransformerRepNet has no dense structural prior. Its per-layer type/effect/Joker
        # biases are rebuilt over the compact tokens; the remaining base bias is key padding.
        compact_bias = torch.zeros(
            (batch, self.cfg.n_heads, compact_len, compact_len),
            device=device,
            dtype=base_bias.dtype,
        ).masked_fill(~compact_valid[:, None, None, :], float("-inf"))
        return (
            compact_x,
            compact_bias,
            condition,
            compact_effects,
            compact_types,
            compact_joker_slots,
            gather_index,
            compact_valid,
        )

    def _build_structural_bias(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """No global positional prior; Hand is unordered and Joker order is per block."""
        return torch.zeros(
            (1, self.cfg.n_heads, MAX_TOKENS + 1, MAX_TOKENS + 1),
            device=device,
            dtype=dtype,
        )

    def _run_looped_trunk(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x, base_bias, condition, semantic_effects = self._embed_with_semantics(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        if not self.dynamic_tokens:
            blocks = list(self.blocks)
            types = torch.cat(
                [
                    torch.full(
                        (global_feats.shape[0], 1),
                        GLOBAL_TYPE,
                        dtype=torch.long,
                        device=global_feats.device,
                    ),
                    self.kind_entity_type_ids[tok_kind.long()],
                ],
                dim=1,
            )
            valid_seq = torch.cat(
                [
                    torch.ones(
                        (global_feats.shape[0], 1),
                        device=global_feats.device,
                        dtype=torch.bool,
                    ),
                    tok_valid,
                ],
                dim=1,
            )
            semantic_effects = self._add_context_synergy(
                semantic_effects,
                valid_seq,
                types,
            )
            x = self._run_conditioned_blocks(
                x,
                base_bias,
                condition,
                semantic_effects,
                types,
                None,
                blocks[:1],
            )
            prelude_state = x
            for loop_index in range(self.core_loops):
                if loop_index > 0:
                    x = x + self.injection_scale * prelude_state
                x = self._run_conditioned_blocks(
                    x,
                    base_bias,
                    condition,
                    semantic_effects,
                    types,
                    None,
                    blocks[1:5],
                )
            x = self._run_conditioned_blocks(
                x,
                base_bias,
                condition,
                semantic_effects,
                types,
                None,
                blocks[5:],
            )
            return x, None, None
        (
            x,
            base_bias,
            condition,
            semantic_effects,
            entity_type_ids,
            joker_slots,
            gather_index,
            compact_valid,
        ) = self._compact_embedded(
            x,
            base_bias,
            condition,
            semantic_effects,
            tok_valid,
            tok_kind,
            tok_slot,
        )
        blocks = list(self.blocks)
        x = self._run_conditioned_blocks(
            x,
            base_bias,
            condition,
            semantic_effects,
            entity_type_ids,
            joker_slots,
            blocks[:1],
        )
        prelude_state = x
        for loop_index in range(self.core_loops):
            if loop_index > 0:
                x = x + self.injection_scale * prelude_state
            x = self._run_conditioned_blocks(
                x,
                base_bias,
                condition,
                semantic_effects,
                entity_type_ids,
                joker_slots,
                blocks[1:5],
            )
        x = self._run_conditioned_blocks(
            x,
            base_bias,
            condition,
            semantic_effects,
            entity_type_ids,
            joker_slots,
            blocks[5:],
        )
        return x, gather_index, compact_valid

    def _finish_compact_trunk(
        self,
        x: torch.Tensor,
        gather_index: torch.Tensor | None,
        compact_valid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize compact tokens and scatter entity states back to fixed action slots."""
        if gather_index is None or compact_valid is None:
            return self._finish_trunk(x)
        use_bf16 = self.cfg.use_bf16_trunk and x.device.type == "cuda"
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            x = self.out_norm(x)
        x = x.float()
        return self._scatter_compact_entities(x, gather_index, compact_valid)

    def _scatter_compact_entities(
        self,
        x: torch.Tensor,
        gather_index: torch.Tensor,
        compact_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter normalized compact outputs back to the original entity slots."""
        cls = x[:, 0]
        entity_index = gather_index[:, 1:] - 1
        active_entity = x[:, 1:]
        active_entity = torch.where(
            compact_valid[:, 1:].unsqueeze(-1),
            active_entity,
            torch.zeros_like(active_entity),
        )
        ent = torch.zeros(
            (x.shape[0], MAX_TOKENS, x.shape[-1]),
            device=x.device,
            dtype=x.dtype,
        )
        ent.scatter_(
            1,
            entity_index.unsqueeze(-1).expand(-1, -1, x.shape[-1]),
            active_entity,
        )
        return cls, ent

    def encode(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, gather_index, compact_valid = self._run_looped_trunk(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        return self._finish_compact_trunk(x, gather_index, compact_valid)

    def forward(
        self,
        global_feats: torch.Tensor,
        tok_valid: torch.Tensor,
        tok_kind: torch.Tensor,
        tok_center: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_feats: torch.Tensor,
        play_previews: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, gather_index, compact_valid = self._run_looped_trunk(
            global_feats,
            tok_valid,
            tok_kind,
            tok_center,
            tok_slot,
            tok_feats,
        )
        cls, ent = self._finish_compact_trunk(x, gather_index, compact_valid)
        return self._apply_heads(cls, ent, tok_valid, tok_kind, play_previews, action_mask)
