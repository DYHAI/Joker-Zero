"""Clean Python wrapper around the Rust zero-copy `prnt._fast` vectorized environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prnt import _fast

HAND_WINDOW: int = _fast.HAND_WINDOW
NUM_SUBSETS: int = _fast.NUM_SUBSETS
ACTION_DIM: int = _fast.ACTION_DIM
ACT_PLAY_START: int = _fast.ACT_PLAY_START
ACT_DISCARD_START: int = _fast.ACT_DISCARD_START
ACT_META_START: int = _fast.ACT_META_START
ACT_SELECT_BLIND: int = _fast.ACT_SELECT_BLIND
ACT_SKIP_BLIND: int = _fast.ACT_SKIP_BLIND
ACT_REROLL_BOSS: int = _fast.ACT_REROLL_BOSS
ACT_CASH_OUT: int = _fast.ACT_CASH_OUT
ACT_REROLL_SHOP: int = _fast.ACT_REROLL_SHOP
ACT_NEXT_ROUND: int = _fast.ACT_NEXT_ROUND
ACT_SKIP_PACK: int = _fast.ACT_SKIP_PACK
ACT_SORT_HAND_RANK: int = _fast.ACT_SORT_HAND_RANK
ACT_SORT_HAND_SUIT: int = _fast.ACT_SORT_HAND_SUIT
ACT_BUY_SHOP_START: int = _fast.ACT_BUY_SHOP_START
ACT_BUY_AND_USE_START: int = _fast.ACT_BUY_AND_USE_START
ACT_REDEEM_VOUCHER_START: int = _fast.ACT_REDEEM_VOUCHER_START
ACT_OPEN_BOOSTER_START: int = _fast.ACT_OPEN_BOOSTER_START
ACT_PICK_PACK_START: int = _fast.ACT_PICK_PACK_START
ACT_SELL_JOKER_START: int = _fast.ACT_SELL_JOKER_START
ACT_SELL_CONSUMABLE_START: int = _fast.ACT_SELL_CONSUMABLE_START
ACT_USE_CONSUMABLE_START: int = _fast.ACT_USE_CONSUMABLE_START
ACT_SWAP_JOKER_RIGHT_START: int = _fast.ACT_SWAP_JOKER_RIGHT_START
ACT_SWAP_HAND_RIGHT_START: int = _fast.ACT_SWAP_HAND_RIGHT_START
ACT_TARGET_CARD_START: int = _fast.ACT_TARGET_CARD_START
ACT_CONFIRM_TARGET: int = _fast.ACT_CONFIRM_TARGET
ACT_CANCEL_TARGET: int = _fast.ACT_CANCEL_TARGET
MAX_ENTITY_TOKENS: int = _fast.MAX_ENTITY_TOKENS
MAX_TOKENS: int = _fast.MAX_TOKENS
TOKEN_LENGTH_BUCKETS: tuple[int, ...] = (
    12,
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    116,
    128,
    160,
    192,
    224,
    MAX_TOKENS + 1,
)
MAX_HAND_TOKENS: int = _fast.MAX_HAND_TOKENS
MAX_JOKER_TOKENS: int = _fast.MAX_JOKER_TOKENS
MAX_CONSUMABLE_TOKENS: int = _fast.MAX_CONSUMABLE_TOKENS
MAX_SHOP_CARD_TOKENS: int = _fast.MAX_SHOP_CARD_TOKENS
MAX_VOUCHER_TOKENS: int = _fast.MAX_VOUCHER_TOKENS
MAX_BOOSTER_TOKENS: int = _fast.MAX_BOOSTER_TOKENS
MAX_PACK_TOKENS: int = _fast.MAX_PACK_TOKENS
KIND_PAD: int = _fast.KIND_PAD
KIND_HAND: int = _fast.KIND_HAND
KIND_JOKER: int = _fast.KIND_JOKER
KIND_CONSUMABLE: int = _fast.KIND_CONSUMABLE
KIND_SHOP_CARD: int = _fast.KIND_SHOP_CARD
KIND_VOUCHER: int = _fast.KIND_VOUCHER
KIND_BOOSTER: int = _fast.KIND_BOOSTER
KIND_PACK_CARD: int = _fast.KIND_PACK_CARD
TOK_HAND_START: int = _fast.TOK_HAND_START
TOK_JOKER_START: int = _fast.TOK_JOKER_START
TOK_CONSUMABLE_START: int = _fast.TOK_CONSUMABLE_START
TOK_SHOP_CARD_START: int = _fast.TOK_SHOP_CARD_START
TOK_VOUCHER_START: int = _fast.TOK_VOUCHER_START
TOK_BOOSTER_START: int = _fast.TOK_BOOSTER_START
TOK_PACK_START: int = _fast.TOK_PACK_START
ACT_ENTITY_ACTION_START: int = _fast.ACT_BUY_SHOP_START
ACT_ENTITY_ACTION_END: int = _fast.ACT_CONFIRM_TARGET
NUM_ENTITY_ACTION_TYPES: int = _fast.NUM_ENTITY_ACTION_TYPES
ENTITY_ACTION_BUY_SHOP: int = _fast.ENTITY_ACTION_BUY_SHOP
ENTITY_ACTION_BUY_AND_USE: int = _fast.ENTITY_ACTION_BUY_AND_USE
ENTITY_ACTION_REDEEM_VOUCHER: int = _fast.ENTITY_ACTION_REDEEM_VOUCHER
ENTITY_ACTION_OPEN_BOOSTER: int = _fast.ENTITY_ACTION_OPEN_BOOSTER
ENTITY_ACTION_PICK_PACK: int = _fast.ENTITY_ACTION_PICK_PACK
ENTITY_ACTION_SELL_JOKER: int = _fast.ENTITY_ACTION_SELL_JOKER
ENTITY_ACTION_SELL_CONSUMABLE: int = _fast.ENTITY_ACTION_SELL_CONSUMABLE
ENTITY_ACTION_USE_CONSUMABLE: int = _fast.ENTITY_ACTION_USE_CONSUMABLE
ENTITY_ACTION_TARGET_HAND: int = _fast.ENTITY_ACTION_TARGET_HAND
ENTITY_ACTION_SWAP_JOKER_RIGHT: int = _fast.ENTITY_ACTION_SWAP_JOKER_RIGHT
ENTITY_ACTION_SWAP_HAND_RIGHT: int = _fast.ENTITY_ACTION_SWAP_HAND_RIGHT
D_GLOBAL: int = _fast.D_GLOBAL
GLOBAL_CORE_FEATURES: int = _fast.GLOBAL_CORE_FEATURES
BLIND_SELECT_FEATURE_START: int = _fast.BLIND_SELECT_FEATURE_START
PLAYER_VIEW_AUDIT_FEATURE_START: int = _fast.PLAYER_VIEW_AUDIT_FEATURE_START
HAND_VISIBILITY_FEATURE_START: int = _fast.HAND_VISIBILITY_FEATURE_START
CONSUMABLE_USAGE_FEATURE_START: int = _fast.CONSUMABLE_USAGE_FEATURE_START
LAST_PLAY_SUMMARY_FEATURE_START: int = _fast.LAST_PLAY_SUMMARY_FEATURE_START
NUM_DECK_TOKENS: int = _fast.NUM_DECK_TOKENS
D_DECK_FEATURE: int = _fast.D_DECK_FEATURE
DECK_FEATURE_START: int = _fast.DECK_FEATURE_START
DECK_FEATURE_NAMES: tuple[str, ...] = tuple(_fast.DECK_FEATURE_NAMES)
NUM_HELD_TAG_FEATURES: int = _fast.NUM_HELD_TAG_FEATURES
HELD_TAG_FEATURE_START: int = _fast.HELD_TAG_FEATURE_START
NUM_BASE_CARDS: int = _fast.NUM_BASE_CARDS
D_TOKEN: int = _fast.D_TOKEN
D_PREVIEW: int = _fast.D_PREVIEW
D_CONTENT: int = _fast.D_CONTENT
CONTENT_ROWS: int = _fast.CONTENT_ROWS
NUM_CENTERS: int = _fast.NUM_CENTERS
NUM_BLINDS: int = _fast.NUM_BLINDS
NUM_TAGS: int = _fast.NUM_TAGS
NUM_CHALLENGES: int = _fast.NUM_CHALLENGES
CARD_FEATURE_PERISHABLE: int = _fast.CARD_FEATURE_PERISHABLE
CARD_FEATURE_PERISHABLE_TALLY: int = _fast.CARD_FEATURE_PERISHABLE_TALLY
CARD_FEATURE_TO_DO_HAND: int = _fast.CARD_FEATURE_TO_DO_HAND
CARD_FEATURE_PLAYED_THIS_ANTE: int = _fast.CARD_FEATURE_PLAYED_THIS_ANTE
CARD_FEATURE_NAMES: tuple[str, ...] = tuple(_fast.CARD_FEATURE_NAMES)
GLOBAL_CONTEXT_FEATURE_NAMES: tuple[str, ...] = tuple(_fast.GLOBAL_CONTEXT_FEATURE_NAMES)

ENTITY_ACTION_NAMES: tuple[str, ...] = (
    "buy_shop",
    "buy_and_use",
    "redeem_voucher",
    "open_booster",
    "pick_pack",
    "sell_joker",
    "sell_consumable",
    "use_consumable",
    "target_hand",
    "swap_joker_right",
    "swap_hand_right",
)


def entity_action_id(entity_action: int | str, token_index: int) -> int:
    """Encode a shared entity action and global token index into the flat action space."""
    if isinstance(entity_action, str):
        entity_action = ENTITY_ACTION_NAMES.index(entity_action)
    if not 0 <= entity_action < NUM_ENTITY_ACTION_TYPES:
        raise ValueError(f"entity action must be in 0..{NUM_ENTITY_ACTION_TYPES - 1}")
    if not 0 <= token_index < MAX_TOKENS:
        raise ValueError(f"token index must be in 0..{MAX_TOKENS - 1}")
    return ACT_ENTITY_ACTION_START + entity_action * MAX_TOKENS + token_index


def decode_entity_action(action_id: int) -> tuple[int, int] | None:
    """Return `(entity action, global token index)` for a unified entity action ID."""
    if not ACT_ENTITY_ACTION_START <= action_id < ACT_ENTITY_ACTION_END:
        return None
    offset = action_id - ACT_ENTITY_ACTION_START
    return divmod(offset, MAX_TOKENS)


def entity_action_local_index(
    action_id: int,
    token_counts: tuple[int, int, int, int, int, int, int],
) -> tuple[int, int] | None:
    """Return `(entity action, local area index)` from shared-pool counts."""
    decoded = decode_entity_action(action_id)
    if decoded is None:
        return None
    entity_action, token_index = decoded
    counts_by_action = {
        ENTITY_ACTION_BUY_SHOP: 3,
        ENTITY_ACTION_BUY_AND_USE: 3,
        ENTITY_ACTION_REDEEM_VOUCHER: 4,
        ENTITY_ACTION_OPEN_BOOSTER: 5,
        ENTITY_ACTION_PICK_PACK: 6,
        ENTITY_ACTION_SELL_JOKER: 1,
        ENTITY_ACTION_SELL_CONSUMABLE: 2,
        ENTITY_ACTION_USE_CONSUMABLE: 2,
        ENTITY_ACTION_TARGET_HAND: 0,
        ENTITY_ACTION_SWAP_JOKER_RIGHT: 1,
        ENTITY_ACTION_SWAP_HAND_RIGHT: 0,
    }
    offsets = (
        0,
        token_counts[0],
        token_counts[0] + token_counts[1],
        token_counts[0] + token_counts[1] + token_counts[2],
        token_counts[0] + token_counts[1] + token_counts[2] + token_counts[3],
        token_counts[0] + token_counts[1] + token_counts[2] + token_counts[3] + token_counts[4],
        token_counts[0]
        + token_counts[1]
        + token_counts[2]
        + token_counts[3]
        + token_counts[4]
        + token_counts[5],
    )
    segment = counts_by_action[entity_action]
    start = offsets[segment]
    stop = start + token_counts[segment]
    if not start <= token_index < stop:
        raise ValueError(
            f"entity action {ENTITY_ACTION_NAMES[entity_action]} does not accept "
            f"token index {token_index}; expected {start}..{stop - 1}"
        )
    return entity_action, token_index - start


def entity_token_index(
    entity_action: int,
    local_index: int,
    token_counts: tuple[int, int, int, int, int, int, int],
) -> int:
    """Encode a local area index into the shared packed-token pool."""
    segment = {
        ENTITY_ACTION_BUY_SHOP: 3,
        ENTITY_ACTION_BUY_AND_USE: 3,
        ENTITY_ACTION_REDEEM_VOUCHER: 4,
        ENTITY_ACTION_OPEN_BOOSTER: 5,
        ENTITY_ACTION_PICK_PACK: 6,
        ENTITY_ACTION_SELL_JOKER: 1,
        ENTITY_ACTION_SELL_CONSUMABLE: 2,
        ENTITY_ACTION_USE_CONSUMABLE: 2,
        ENTITY_ACTION_TARGET_HAND: 0,
        ENTITY_ACTION_SWAP_JOKER_RIGHT: 1,
        ENTITY_ACTION_SWAP_HAND_RIGHT: 0,
    }[entity_action]
    offsets = (
        0,
        token_counts[0],
        token_counts[0] + token_counts[1],
        token_counts[0] + token_counts[1] + token_counts[2],
        token_counts[0] + token_counts[1] + token_counts[2] + token_counts[3],
        token_counts[0] + token_counts[1] + token_counts[2] + token_counts[3] + token_counts[4],
        token_counts[0]
        + token_counts[1]
        + token_counts[2]
        + token_counts[3]
        + token_counts[4]
        + token_counts[5],
    )
    if not 0 <= local_index < token_counts[segment]:
        raise ValueError(
            f"local index {local_index} is outside {ENTITY_ACTION_NAMES[entity_action]} "
            f"segment length {token_counts[segment]}"
        )
    return offsets[segment] + local_index


def token_length_bucket(active_entities: int) -> int:
    """Return the fixed packed-sequence bucket for entity tokens plus one global token."""
    total = active_entities + 1
    for bucket in TOKEN_LENGTH_BUCKETS:
        if total <= bucket:
            return bucket
    raise ValueError(f"active token length {total} exceeds MAX_TOKENS + 1")


def load_content_table() -> np.ndarray:
    """Return static center content table of shape `(CONTENT_ROWS, D_CONTENT)` float32."""
    flat, rows, cols = _fast.get_content_table()
    return np.asarray(flat, dtype=np.float32).reshape(rows, cols)


def load_center_keys() -> list[str]:
    """Return Balatro center keys whose row is key index + 1 in the content table."""
    keys = list(_fast.get_center_keys())
    if len(keys) != CONTENT_ROWS - 1:
        raise RuntimeError(
            f"center key count {len(keys)} does not match content rows {CONTENT_ROWS - 1}"
        )
    if len(set(keys)) != len(keys):
        raise RuntimeError("center catalog contains duplicate keys")
    return keys


def load_subset_table() -> tuple[np.ndarray, np.ndarray]:
    """Return `(membership, lengths)` of shapes `(637, 10)` float32 and `(637,)` uint8."""
    flat, lens = _fast.get_subset_table()
    mat = np.asarray(flat, dtype=np.float32).reshape(NUM_SUBSETS, HAND_WINDOW)
    return mat, np.frombuffer(lens, dtype=np.uint8).copy()


@dataclass(frozen=True)
class StepBatch:
    """Zero-copy views over the current batch buffers written directly by Rust."""

    global_feats: np.ndarray  # (N, D_GLOBAL) float32
    tok_valid: np.ndarray  # (N, MAX_TOKENS) bool
    tok_kind: np.ndarray  # (N, MAX_TOKENS) int16
    tok_center: np.ndarray  # (N, MAX_TOKENS) int16
    tok_slot: np.ndarray  # (N, MAX_TOKENS) int16
    tok_feats: np.ndarray  # (N, MAX_TOKENS, D_TOKEN) float32
    play_previews: np.ndarray  # (N, 637, 16) float32
    action_mask: np.ndarray  # (N, ACTION_DIM) bool
    is_macro: np.ndarray  # (N,) bool
    rewards: np.ndarray  # (N,) float32
    terminated: np.ndarray  # (N,) bool
    truncated: np.ndarray  # (N,) bool
    ep_won: np.ndarray  # (N,) bool
    ep_ante: np.ndarray  # (N,) float32
    ep_rounds: np.ndarray  # (N,) float32
    ep_score: np.ndarray  # (N,) float32


class FastBalatroVecEnv:
    """Pre-allocated zero-copy vectorized Balatro environment backed by Rust (`jackdaw-core`)."""

    def __init__(
        self,
        num_envs: int,
        *,
        back_keys: list[str] | None = None,
        stakes: list[int] | None = None,
        seed: int = 0,
        num_threads: int = 4,
        max_steps: int = 2500,
        max_free_moves: int = 6,
        reward_mode: str = "milestone",
        zero_previews: bool = False,
        auto_reset: bool = True,
        endless: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self._env = _fast.FastVecEnv(
            num_envs,
            back_keys=back_keys,
            stakes=stakes,
            seed=seed,
            num_threads=num_threads,
            max_steps=max_steps,
            max_free_moves=max_free_moves,
            reward_mode=reward_mode,
            zero_previews=zero_previews,
            auto_reset=auto_reset,
            endless=endless,
        )

        # Pre-allocate contiguous buffers once; Rust writes directly into these memory blocks.
        self.global_feats = np.zeros((num_envs, D_GLOBAL), dtype=np.float32)
        self.tok_valid = np.zeros((num_envs, MAX_TOKENS), dtype=np.bool_)
        self.tok_kind = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_center = np.zeros((num_envs, MAX_TOKENS), dtype=np.int16)
        self.tok_slot = np.full((num_envs, MAX_TOKENS), -1, dtype=np.int16)
        self.tok_feats = np.zeros((num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32)
        self.play_previews = np.zeros((num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        self.action_mask = np.zeros((num_envs, ACTION_DIM), dtype=np.bool_)
        self.is_macro = np.zeros((num_envs,), dtype=np.bool_)

        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.terminated = np.zeros((num_envs,), dtype=np.bool_)
        self.truncated = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_won = np.zeros((num_envs,), dtype=np.bool_)
        self.ep_ante = np.zeros((num_envs,), dtype=np.float32)
        self.ep_rounds = np.zeros((num_envs,), dtype=np.float32)
        self.ep_score = np.zeros((num_envs,), dtype=np.float32)

        self._batch = StepBatch(
            global_feats=self.global_feats,
            tok_valid=self.tok_valid,
            tok_kind=self.tok_kind,
            tok_center=self.tok_center,
            tok_slot=self.tok_slot,
            tok_feats=self.tok_feats,
            play_previews=self.play_previews,
            action_mask=self.action_mask,
            is_macro=self.is_macro,
            rewards=self.rewards,
            terminated=self.terminated,
            truncated=self.truncated,
            ep_won=self.ep_won,
            ep_ante=self.ep_ante,
            ep_rounds=self.ep_rounds,
            ep_score=self.ep_score,
        )

    def reset(
        self,
        seeds: list[str] | None = None,
        *,
        backs: list[str] | None = None,
        stakes: list[int] | None = None,
    ) -> StepBatch:
        self.rewards.fill(0.0)
        self.terminated.fill(False)
        self.truncated.fill(False)
        self.ep_won.fill(False)
        self.ep_ante.fill(1.0)
        self.ep_rounds.fill(0.0)
        self.ep_score.fill(0.0)
        self._env.reset_into(
            self.global_feats,
            self.tok_valid.view(np.uint8),
            self.tok_kind,
            self.tok_center,
            self.tok_slot,
            self.tok_feats,
            self.play_previews,
            self.action_mask.view(np.uint8),
            self.is_macro.view(np.uint8),
            seeds,
            backs,
            stakes,
        )
        return self._batch

    def step(self, actions: np.ndarray) -> StepBatch:
        act_arr = np.ascontiguousarray(actions, dtype=np.int64)
        self._env.step_into(
            act_arr,
            self.global_feats,
            self.tok_valid.view(np.uint8),
            self.tok_kind,
            self.tok_center,
            self.tok_slot,
            self.tok_feats,
            self.play_previews,
            self.action_mask.view(np.uint8),
            self.is_macro.view(np.uint8),
            self.rewards,
            self.terminated.view(np.uint8),
            self.truncated.view(np.uint8),
            self.ep_won.view(np.uint8),
            self.ep_ante,
            self.ep_rounds,
            self.ep_score,
        )
        return self._batch

    def set_zero_previews(self, zero: bool) -> None:
        self._env.set_zero_previews(zero)

    def set_reward_mode(self, mode: str) -> None:
        self._env.set_reward_mode(mode)

    def snapshot_env(self, idx: int) -> str:
        return self._env.snapshot_env(idx)

    def restore_env(self, idx: int, snapshot_json: str, resample_seed: int | None = None) -> None:
        self._env.restore_env(idx, snapshot_json, resample_seed)

    def restore_and_encode(self, idx: int, snapshot_json: str, resample_seed: int) -> None:
        """Restore env `idx` from JSON, resample hidden state, and update batch buffers in place."""
        self._env.restore_env(idx, snapshot_json, None)
        obs = self.resample_and_encode(idx, resample_seed)
        self.global_feats[idx] = obs["global_feats"]
        self.tok_valid[idx] = obs["tok_valid"]
        self.tok_kind[idx] = obs["tok_kind"]
        self.tok_center[idx] = obs["tok_center"]
        self.tok_slot[idx] = obs["tok_slot"]
        self.tok_feats[idx] = obs["tok_feats"]
        self.play_previews[idx] = obs["play_previews"]
        self.action_mask[idx] = obs["action_mask"]
        # global_feats[7] is is_tactical (1.0 in SelectingHand, 0.0 in macro phases).
        self.is_macro[idx] = bool(obs["global_feats"][7] < 0.5)

    def state_hash(self, idx: int) -> str:
        return self._env.state_hash(idx)

    def resample_and_encode(self, idx: int, seed: int) -> dict[str, np.ndarray]:
        """Resample hidden state of env `idx` in place and return a fresh observation copy."""
        g = np.zeros((D_GLOBAL,), dtype=np.float32)
        tv = np.zeros((MAX_TOKENS,), dtype=np.bool_)
        tk = np.zeros((MAX_TOKENS,), dtype=np.int16)
        tc = np.zeros((MAX_TOKENS,), dtype=np.int16)
        ts = np.full((MAX_TOKENS,), -1, dtype=np.int16)
        tf = np.zeros((MAX_TOKENS, D_TOKEN), dtype=np.float32)
        pr = np.zeros((NUM_SUBSETS, D_PREVIEW), dtype=np.float32)
        mk = np.zeros((ACTION_DIM,), dtype=np.bool_)
        self._env.resample_env_into(
            idx,
            seed,
            g,
            tv.view(np.uint8),
            tk,
            tc,
            ts,
            tf,
            pr,
            mk.view(np.uint8),
        )
        return {
            "global_feats": g,
            "tok_valid": tv,
            "tok_kind": tk,
            "tok_center": tc,
            "tok_slot": ts,
            "tok_feats": tf,
            "play_previews": pr,
            "action_mask": mk,
        }
