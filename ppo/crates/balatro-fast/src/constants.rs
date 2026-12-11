//! Fixed semantic layout constants, canonical 637-subset tables, and static center content table.

use std::sync::LazyLock;

use jackdaw_data::{CENTERS, CenterSet, Value};

/// Number of real centers/blinds in the pinned jackdaw data revision.
pub const NUM_CENTERS: usize = CENTERS.len();
pub const NUM_BLINDS: usize = jackdaw_data::BLINDS.len();
pub const NUM_TAGS: usize = jackdaw_data::TAGS.len();

/// Maximum hand cards directly addressable by the single-step subset head.
/// Hands larger than 10 cards can still reorder via SwapHandRight to bring cards into the window.
pub const HAND_WINDOW: usize = 10;

/// C(10,1) + C(10,2) + C(10,3) + C(10,4) + C(10,5) = 10 + 45 + 120 + 210 + 252 = 637.
pub const NUM_SUBSETS: usize = 637;

/// Per-subset play preview feature width.
pub const D_PREVIEW: usize = 16;

/// Global observation vector width.
///
/// Core run/scalar context. `0..272` is AlphaDefect-compatible; `272..387` adds the public
/// run context and BlindSelect information absent from that original layout.
pub const GLOBAL_CORE_FEATURES: usize = 387;
pub const BLIND_SELECT_FEATURE_START: usize = 312;

/// The engine's public deck view is a set of at most this many playing-card records for the
/// supported 15-deck curriculum. Capacity overflow fails loudly instead of truncating.
pub const NUM_DECK_TOKENS: usize = 128;
pub const D_DECK_FEATURE: usize = 7;
pub const DECK_FEATURE_START: usize = GLOBAL_CORE_FEATURES;
pub const DECK_FEATURE_NAMES: [&str; D_DECK_FEATURE] = [
    "valid",
    "base_card",
    "enhancement_center",
    "edition",
    "seal",
    "perma_bonus",
    "remaining",
];

/// Ordered held-Tag records appended after the deck set.
pub const NUM_HELD_TAG_FEATURES: usize = 32;
pub const HELD_TAG_FEATURE_START: usize = GLOBAL_CORE_FEATURES + NUM_DECK_TOKENS * D_DECK_FEATURE;

/// Global input width: scalar context followed by a canonical, permutation-invariant deck set.
pub const D_GLOBAL: usize =
    GLOBAL_CORE_FEATURES + NUM_DECK_TOKENS * D_DECK_FEATURE + NUM_HELD_TAG_FEATURES;
pub const NUM_BASE_CARDS: usize = 52;

/// Per-entity dynamic feature width.
///
/// The layout is frozen in `prnt.Six_Tranformer_Rep.model.CARD_FEATURE_NAMES`. Keep these
/// indices in sync across Rust, Python, tests, and the checkpoint input-schema metadata.
pub const D_TOKEN: usize = 46;

// Card feature indices whose semantics are shared with Python.
pub const CARD_FEATURE_PERISHABLE: usize = 19;
pub const CARD_FEATURE_EXTRA_0: usize = 29;
pub const CARD_FEATURE_EXTRA_1: usize = 30;
pub const CARD_FEATURE_EXTRA_2: usize = 31;
pub const CARD_FEATURE_RUNTIME_TALLY: usize = 32;
pub const CARD_FEATURE_PERISHABLE_TALLY: usize = 33;
pub const CARD_FEATURE_TO_DO_HAND: usize = 34;
pub const CARD_FEATURE_EXTRA_VALUE: usize = 35;
pub const CARD_FEATURE_H_MULT: usize = 36;
pub const CARD_FEATURE_H_XMULT_DELTA: usize = 37;
pub const CARD_FEATURE_H_DOLLARS: usize = 38;
pub const CARD_FEATURE_P_DOLLARS: usize = 39;
pub const CARD_FEATURE_PLAYED_THIS_ANTE: usize = 40;
pub const CARD_FEATURE_MULT: usize = 41;
pub const CARD_FEATURE_T_MULT: usize = 42;
pub const CARD_FEATURE_T_CHIPS: usize = 43;
pub const CARD_FEATURE_BONUS: usize = 44;
pub const CARD_FEATURE_PERMA_BONUS: usize = 45;

pub const CARD_FEATURE_NAMES: [&str; D_TOKEN] = [
    "face_down",
    "forced_selection",
    "sellable",
    "shaking",
    "selected_for_target",
    "visible_shape",
    "rank",
    "suit",
    "nominal",
    "face",
    "stone",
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
    "affordable",
    "affordable_with_25_reserve",
    "additive_mult",
    "additive_chips",
    "xmult",
    "extra_0",
    "extra_1",
    "extra_2",
    "runtime_tally",
    "perishable_remaining",
    "to_do_hand",
    "extra_value",
    "held_mult",
    "held_xmult_delta",
    "held_dollars",
    "probability_dollars",
    "played_this_ante",
    "mult",
    "t_mult",
    "t_chips",
    "bonus",
    "perma_bonus",
];

pub const GLOBAL_CONTEXT_FEATURE_NAMES: [&str; 115] = [
    "interest_amount",
    "discount_percent",
    "inflation",
    "rental_rate",
    "unused_discards",
    "base_reroll_cost",
    "starting_deck_size",
    "pack_size",
    "ecto_minus",
    "shop_joker_max",
    "first_shop_buffoon",
    "boss_rerolled",
    "round_bonus_hands",
    "round_bonus_discards",
    "reroll_cost_increase",
    "jokers_purchased",
    "last_hand_0",
    "last_hand_1",
    "last_hand_2",
    "last_hand_3",
    "last_hand_4",
    "last_hand_5",
    "last_hand_6",
    "last_hand_7",
    "last_hand_8",
    "last_hand_9",
    "last_hand_10",
    "last_hand_11",
    "last_hand_present",
    "pack_arcana",
    "pack_celestial",
    "pack_spectral",
    "pack_standard",
    "pack_buffoon",
    "blind_triggered",
    "blind_prepped",
    "blind_discards_sub",
    "blind_hands_sub",
    "blind_mult",
    "blind_dollars",
    "blind_choice_small",
    "blind_choice_big",
    "blind_choice_boss",
    "blind_state_small",
    "blind_state_big",
    "blind_state_boss",
    "blind_chips_small",
    "blind_chips_big",
    "blind_chips_boss",
    "blind_tag_small",
    "blind_tag_big",
    "blind_tag_boss",
    "blind_orbital_hand_small",
    "blind_orbital_hand_big",
    "blind_orbital_hand_boss",
    "unseen_base_00",
    "unseen_base_01",
    "unseen_base_02",
    "unseen_base_03",
    "unseen_base_04",
    "unseen_base_05",
    "unseen_base_06",
    "unseen_base_07",
    "unseen_base_08",
    "unseen_base_09",
    "unseen_base_10",
    "unseen_base_11",
    "unseen_base_12",
    "unseen_base_13",
    "unseen_base_14",
    "unseen_base_15",
    "unseen_base_16",
    "unseen_base_17",
    "unseen_base_18",
    "unseen_base_19",
    "unseen_base_20",
    "unseen_base_21",
    "unseen_base_22",
    "unseen_base_23",
    "unseen_base_24",
    "unseen_base_25",
    "unseen_base_26",
    "unseen_base_27",
    "unseen_base_28",
    "unseen_base_29",
    "unseen_base_30",
    "unseen_base_31",
    "unseen_base_32",
    "unseen_base_33",
    "unseen_base_34",
    "unseen_base_35",
    "unseen_base_36",
    "unseen_base_37",
    "unseen_base_38",
    "unseen_base_39",
    "unseen_base_40",
    "unseen_base_41",
    "unseen_base_42",
    "unseen_base_43",
    "unseen_base_44",
    "unseen_base_45",
    "unseen_base_46",
    "unseen_base_47",
    "unseen_base_48",
    "unseen_base_49",
    "unseen_base_50",
    "unseen_base_51",
    "last_score_chips",
    "last_score_mult",
    "last_score_total",
    "last_score_dollars",
    "last_score_present",
    "last_score_debuffed",
    "deck_size",
    "discard_size",
];

/// Static content-table descriptor width per center ID (AlphaDefect content table).
pub const D_CONTENT: usize = 32;

/// Number of Balatro center catalog entries (plus 1 for pad/unknown at index 0).
pub const CONTENT_ROWS: usize = NUM_CENTERS + 1;

// Fixed token zone slices inside MAX_ENTITY_TOKENS = 255 (plus one Global Token = 256).
//
// The large consumable/Joker capacities account for legal Negative-card expansion. Entity actions
// below use a shared token pointer, so increasing these capacities does not create one bespoke
// action range per inventory slot.
pub const MAX_HAND_TOKENS: usize = 48;
pub const MAX_JOKER_TOKENS: usize = 32;
pub const MAX_CONSUMABLE_TOKENS: usize = 126;
pub const MAX_SHOP_CARD_TOKENS: usize = 6;
// A shop starts with one voucher; every held Voucher Tag can add another. The ordered held-tag
// observation supports NUM_HELD_TAG_FEATURES entries, so 33 is the complete lossless bound.
pub const MAX_VOUCHER_TOKENS: usize = NUM_HELD_TAG_FEATURES + 1;
pub const MAX_BOOSTER_TOKENS: usize = 4;
pub const MAX_PACK_TOKENS: usize = 6;

pub const TOK_HAND_START: usize = 0;
pub const TOK_JOKER_START: usize = TOK_HAND_START + MAX_HAND_TOKENS; // 48
pub const TOK_CONSUMABLE_START: usize = TOK_JOKER_START + MAX_JOKER_TOKENS; // 80
pub const TOK_SHOP_CARD_START: usize = TOK_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 206
pub const TOK_VOUCHER_START: usize = TOK_SHOP_CARD_START + MAX_SHOP_CARD_TOKENS; // 212
pub const TOK_BOOSTER_START: usize = TOK_VOUCHER_START + MAX_VOUCHER_TOKENS; // 245
pub const TOK_PACK_START: usize = TOK_BOOSTER_START + MAX_BOOSTER_TOKENS; // 249
pub const MAX_ENTITY_TOKENS: usize = TOK_PACK_START + MAX_PACK_TOKENS; // 255
pub const MAX_TOKENS: usize = MAX_ENTITY_TOKENS;

// Token kind IDs.
pub const KIND_PAD: i16 = 0;
pub const KIND_HAND: i16 = 1;
pub const KIND_JOKER: i16 = 2;
pub const KIND_CONSUMABLE: i16 = 3;
pub const KIND_SHOP_CARD: i16 = 4;
pub const KIND_VOUCHER: i16 = 5;
pub const KIND_BOOSTER: i16 = 6;
pub const KIND_PACK_CARD: i16 = 7;

// Fixed semantic action space offsets.
pub const ACT_PLAY_START: usize = 0;
pub const ACT_DISCARD_START: usize = ACT_PLAY_START + NUM_SUBSETS; // 637

// Global / meta actions (9).
pub const ACT_META_START: usize = ACT_DISCARD_START + NUM_SUBSETS; // 1274
pub const ACT_SELECT_BLIND: usize = ACT_META_START; // 1274
pub const ACT_SKIP_BLIND: usize = ACT_META_START + 1; // 1275
pub const ACT_REROLL_BOSS: usize = ACT_META_START + 2; // 1276
pub const ACT_CASH_OUT: usize = ACT_META_START + 3; // 1277
pub const ACT_REROLL_SHOP: usize = ACT_META_START + 4; // 1278
pub const ACT_NEXT_ROUND: usize = ACT_META_START + 5; // 1279
pub const ACT_SKIP_PACK: usize = ACT_META_START + 6; // 1280
pub const ACT_SORT_HAND_RANK: usize = ACT_META_START + 7; // 1281
pub const ACT_SORT_HAND_SUIT: usize = ACT_META_START + 8; // 1282

// Unified entity pointer action matrix: [entity action type][global token index].
// Every range is MAX_TOKENS wide; only action IDs whose token is in the matching zone are legal.
pub const ENTITY_ACTION_BUY_SHOP: usize = 0;
pub const ENTITY_ACTION_BUY_AND_USE: usize = 1;
pub const ENTITY_ACTION_REDEEM_VOUCHER: usize = 2;
pub const ENTITY_ACTION_OPEN_BOOSTER: usize = 3;
pub const ENTITY_ACTION_PICK_PACK: usize = 4;
pub const ENTITY_ACTION_SELL_JOKER: usize = 5;
pub const ENTITY_ACTION_SELL_CONSUMABLE: usize = 6;
pub const ENTITY_ACTION_USE_CONSUMABLE: usize = 7;
pub const NUM_ENTITY_ACTION_TYPES: usize = 8;

pub const ACT_ENTITY_ACTION_START: usize = ACT_META_START + 9;
pub const ACT_BUY_SHOP_START: usize = ACT_ENTITY_ACTION_START + ENTITY_ACTION_BUY_SHOP * MAX_TOKENS;
pub const ACT_BUY_AND_USE_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_BUY_AND_USE * MAX_TOKENS;
pub const ACT_REDEEM_VOUCHER_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_REDEEM_VOUCHER * MAX_TOKENS;
pub const ACT_OPEN_BOOSTER_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_OPEN_BOOSTER * MAX_TOKENS;
pub const ACT_PICK_PACK_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_PICK_PACK * MAX_TOKENS;
pub const ACT_SELL_JOKER_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_SELL_JOKER * MAX_TOKENS;
pub const ACT_SELL_CONSUMABLE_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_SELL_CONSUMABLE * MAX_TOKENS;
pub const ACT_USE_CONSUMABLE_START: usize =
    ACT_ENTITY_ACTION_START + ENTITY_ACTION_USE_CONSUMABLE * MAX_TOKENS;
pub const ACT_ENTITY_ACTION_END: usize =
    ACT_ENTITY_ACTION_START + NUM_ENTITY_ACTION_TYPES * MAX_TOKENS;

// Pure-RL learned ordering actions: adjacent swaps cover all permutations.
pub const ACT_SWAP_JOKER_RIGHT_START: usize = ACT_ENTITY_ACTION_END;
pub const ACT_SWAP_HAND_RIGHT_START: usize = ACT_SWAP_JOKER_RIGHT_START + (MAX_JOKER_TOKENS - 1);

// Consumable / pack card-targeting sub-phase (48 targets + Confirm + Cancel).
pub const ACT_TARGET_CARD_START: usize = ACT_SWAP_HAND_RIGHT_START + (MAX_HAND_TOKENS - 1);
pub const ACT_CONFIRM_TARGET: usize = ACT_TARGET_CARD_START + MAX_HAND_TOKENS;
pub const ACT_CANCEL_TARGET: usize = ACT_CONFIRM_TARGET + 1;

pub const ACTION_DIM: usize = ACT_CANCEL_TARGET + 1;

#[inline]
pub const fn entity_action_id(entity_action: usize, token_index: usize) -> usize {
    ACT_ENTITY_ACTION_START + entity_action * MAX_TOKENS + token_index
}

const _: () = assert!(MAX_TOKENS == 255);
const _: () = assert!(ACTION_DIM == 3451);

/// One canonical 1..=5 card subset within `0..HAND_WINDOW`.
#[derive(Clone, Copy, Debug)]
pub struct SubsetEntry {
    pub cards: [u8; 5],
    pub len: u8,
    pub bitmask: u16,
    pub max_idx: u8,
}

/// Canonical table of all 637 subsets of `0..10` of size `1..=5`, ordered by size then lexicographically.
pub static SUBSETS: LazyLock<[SubsetEntry; NUM_SUBSETS]> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(NUM_SUBSETS);
    for k in 1..=5usize {
        let mut idx = [0usize; 5];
        for (j, slot) in idx.iter_mut().take(k).enumerate() {
            *slot = j;
        }
        loop {
            let mut cards = [0u8; 5];
            let mut mask = 0u16;
            for j in 0..k {
                let c = idx[j] as u8;
                cards[j] = c;
                mask |= 1u16 << c;
            }
            out.push(SubsetEntry {
                cards,
                len: k as u8,
                bitmask: mask,
                max_idx: idx[k - 1] as u8,
            });
            let mut i = k;
            while i > 0 && idx[i - 1] == i - 1 + HAND_WINDOW - k {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            idx[i - 1] += 1;
            for j in i..k {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
    assert_eq!(out.len(), NUM_SUBSETS);
    out.try_into().expect("exact 637 subsets")
});

/// Static content table `[CONTENT_ROWS, D_CONTENT]` built once from `jackdaw_data::CENTERS`.
/// Row 0 is all zeros (padding / face-down / unknown). Row `center_id.0 + 1` describes `CENTERS[center_id.0]`.
pub static CONTENT_TABLE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let mut table = vec![0.0f32; CONTENT_ROWS * D_CONTENT];
    for (idx, c) in CENTERS.iter().enumerate() {
        let row = &mut table[(idx + 1) * D_CONTENT..(idx + 2) * D_CONTENT];
        // [0..10]: CenterSet one-hot (Joker..Default).
        let set_i = match c.set {
            CenterSet::Joker => Some(0),
            CenterSet::Tarot => Some(1),
            CenterSet::Planet => Some(2),
            CenterSet::Spectral => Some(3),
            CenterSet::Voucher => Some(4),
            CenterSet::Booster => Some(5),
            CenterSet::Enhanced => Some(6),
            CenterSet::Edition => Some(7),
            CenterSet::Back => Some(8),
            CenterSet::Default => Some(9),
            CenterSet::None => None,
        };
        if let Some(si) = set_i {
            row[si] = 1.0;
        }
        // [10..18]: Core metadata flags & cost/rarity.
        row[10] = (c.cost.unwrap_or(0.0) as f32) / 10.0;
        row[11] = (c.rarity.unwrap_or(0) as f32) / 4.0;
        row[12] = if c.consumeable { 1.0 } else { 0.0 };
        row[13] = if c.blueprint_compat { 1.0 } else { 0.0 };
        row[14] = if c.eternal_compat { 1.0 } else { 0.0 };
        row[15] = if c.perishable_compat { 1.0 } else { 0.0 };
        row[16] = if c.config("hand_type").is_some() {
            1.0
        } else {
            0.0
        };
        row[17] = if c.config("suit_conv").is_some() || c.config("mod_conv").is_some() {
            1.0
        } else {
            0.0
        };
        // [18..28]: Static numeric config attributes (symlog / scaled).
        let cfg = |k: &str| c.config_num(k).unwrap_or(0.0) as f32;
        row[18] = symlog(cfg("mult"));
        row[19] = symlog(cfg("t_mult"));
        row[20] = symlog(cfg("t_chips"));
        row[21] = symlog(
            cfg("Xmult")
                - if c.config_num("Xmult").is_some() {
                    1.0
                } else {
                    0.0
                },
        );
        row[22] = symlog(cfg("chips") + cfg("bonus"));
        row[23] = cfg("h_size") / 4.0;
        row[24] = cfg("d_size") / 4.0;
        row[25] = cfg("max_highlighted") / 5.0;
        row[26] = cfg("min_highlighted") / 5.0;
        row[27] = match c.config("extra") {
            Some(Value::Num(x)) => symlog(*x as f32),
            Some(Value::Table(entries)) => {
                let sum: f64 = entries.iter().filter_map(|(_, v)| v.as_num()).sum();
                symlog(sum as f32)
            }
            _ => 0.0,
        };
        // [28..32]: Booster kind / effect signature flags.
        row[28] = match c.kind {
            Some("Arcana") => 0.2,
            Some("Celestial") => 0.4,
            Some("Spectral") => 0.6,
            Some("Standard") => 0.8,
            Some("Buffoon") => 1.0,
            _ => 0.0,
        };
        row[29] = cfg("choose") / 2.0;
        row[30] = if c.enhancement_gate.is_some() {
            1.0
        } else {
            0.0
        };
        // Most probability-carrying Jokers store ``odds`` inside the nested ``extra`` table.
        // Accept a top-level value too so custom/modified center data is handled consistently.
        row[31] = if c.config("odds").is_some()
            || c.config("extra").and_then(|v| v.get("odds")).is_some()
        {
            1.0
        } else {
            0.0
        };
    }
    table
});

#[inline]
pub fn symlog(x: f32) -> f32 {
    x.signum() * (1.0 + x.abs()).ln()
}
