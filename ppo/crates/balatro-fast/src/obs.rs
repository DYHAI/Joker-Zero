//! AlphaDefect-style zero-leak entity-record observation encoder.
//!
//! Writes fixed-shape packed arrays:
//! - `global_feats[D_GLOBAL]`
//! - `token_valid[MAX_TOKENS]`
//! - `token_kind[MAX_TOKENS]`
//! - `token_center_id[MAX_TOKENS]` (0 = pad or face-down)
//! - `token_slot_pos[MAX_TOKENS]` (local order for Hand/Joker)
//! - `token_feats[MAX_TOKENS * D_TOKEN]`

use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Extra, ExtraVal, Facing, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::legal::can_sell;
use jackdaw_core::state::{BlindSlot, Phase};
use jackdaw_data::{BLINDS, CenterId, TAGS, blind_by_key, centers};

use crate::constants::{
    BLIND_SELECT_FEATURE_START, CARD_FEATURE_BASE_XMULT, CARD_FEATURE_BONUS,
    CARD_FEATURE_BURNT_HAND, CARD_FEATURE_CAINO_XMULT, CARD_FEATURE_COUPONED, CARD_FEATURE_D_SIZE,
    CARD_FEATURE_ENHANCEMENT_ONEHOT_START, CARD_FEATURE_EXTRA_0, CARD_FEATURE_EXTRA_1,
    CARD_FEATURE_EXTRA_2, CARD_FEATURE_EXTRA_VALUE, CARD_FEATURE_H_DOLLARS, CARD_FEATURE_H_MULT,
    CARD_FEATURE_H_SIZE, CARD_FEATURE_H_XMULT_DELTA, CARD_FEATURE_HANDS_PLAYED_AT_CREATE,
    CARD_FEATURE_INVIS_ROUNDS, CARD_FEATURE_LOYALTY_REMAINING, CARD_FEATURE_MULT,
    CARD_FEATURE_P_DOLLARS, CARD_FEATURE_PERISHABLE, CARD_FEATURE_PERISHABLE_TALLY,
    CARD_FEATURE_PERMA_BONUS, CARD_FEATURE_PERMA_DEBUFF, CARD_FEATURE_PLAYED_THIS_ANTE,
    CARD_FEATURE_QUEUE_NEGATIVE_REMOVAL, CARD_FEATURE_RANK_ONEHOT_START,
    CARD_FEATURE_RUNTIME_TALLY, CARD_FEATURE_SEAL_ONEHOT_START, CARD_FEATURE_SUIT_ONEHOT_START,
    CARD_FEATURE_T_CHIPS, CARD_FEATURE_T_MULT, CARD_FEATURE_TALLY, CARD_FEATURE_TO_DO_HAND,
    CARD_FEATURE_YORICK_DISCARDS, CONSUMABLE_USAGE_FEATURE_START, D_DECK_FEATURE, D_GLOBAL,
    D_TOKEN, DECK_FEATURE_START, HAND_VISIBILITY_FEATURE_START, HELD_TAG_FEATURE_START,
    KIND_BOOSTER, KIND_CONSUMABLE, KIND_HAND, KIND_JOKER, KIND_PACK_CARD, KIND_PAD,
    KIND_SHOP_CARD, KIND_VOUCHER, LAST_PLAY_SUMMARY_FEATURE_START, MAX_TOKENS, NUM_BASE_CARDS,
    NUM_CENTERS, NUM_CHALLENGES, NUM_DECK_TOKENS, NUM_HELD_TAG_FEATURES,
    PLAYER_VIEW_AUDIT_FEATURE_START, symlog,
};

/// Optional active consumable-targeting context (when in `TargetSelect` sub-phase).
#[derive(Clone, Copy, Debug, Default)]
pub struct TargetSelectView {
    pub active: bool,
    pub selected_mask: [u64; 4],
    pub min_cards: usize,
    pub max_cards: usize,
    pub source_center: Option<CenterId>,
}

/// Output slices for one env's observation.
pub struct ObsOut<'a> {
    pub global: &'a mut [f32],
    pub tok_valid: &'a mut [u8],
    pub tok_kind: &'a mut [i16],
    pub tok_center: &'a mut [i16],
    pub tok_slot: &'a mut [i16],
    pub tok_feats: &'a mut [f32],
}

fn boss_can_deal_face_down(game: &Game) -> bool {
    if let Some(b) = &game.gs.blind
        && let Some(key) = b.key
    {
        return matches!(key.key(), "bl_wheel" | "bl_house" | "bl_mark" | "bl_fish");
    }
    false
}

fn extra_numeric_summary(card: &Card) -> (f32, f32, f32) {
    match card.ability.extra {
        Extra::Nil | Extra::Str(_) => (0.0, 0.0, 0.0),
        Extra::Num(x) => (symlog(x as f32), 0.0, 0.0),
        Extra::Table(t) => {
            let mut vals = [0.0f32; 3];
            for (k, (_, v)) in t.entries().enumerate() {
                if k >= 3 {
                    break;
                }
                vals[k] = match *v {
                    ExtraVal::Num(x) => symlog(x as f32),
                    ExtraVal::Bool(b) => {
                        if b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    ExtraVal::Str(_) => 0.0,
                };
            }
            (vals[0], vals[1], vals[2])
        }
    }
}

fn encode_card_token(
    card: &Card,
    area: AreaId,
    kind: i16,
    slot_pos: i16,
    spendable: f64,
    dollars: f64,
    perishable_rounds: f64,
    selected_for_target: bool,
    tok_valid: &mut u8,
    tok_kind: &mut i16,
    tok_center: &mut i16,
    tok_slot: &mut i16,
    feats: &mut [f32],
) {
    *tok_valid = 1;
    *tok_kind = kind;
    *tok_slot = slot_pos;
    feats.fill(0.0);

    let face_down = card.facing == Facing::Back;
    // Publicly visible even when face down (matches jackdaw_core::player_view):
    feats[0] = if face_down { 1.0 } else { 0.0 };
    feats[1] = if card.ability.forced_selection {
        1.0
    } else {
        0.0
    };
    feats[2] = if can_sell(card, area) { 1.0 } else { 0.0 };
    feats[3] = if card.juice { 1.0 } else { 0.0 };
    feats[4] = if selected_for_target { 1.0 } else { 0.0 };
    // Four jokers have distinct card shapes visible even face down (Amber Acorn).
    feats[5] = match card.center {
        centers::J_HALF => 0.25,
        centers::J_PHOTOGRAPH => 0.5,
        centers::J_SQUARE => 0.75,
        centers::J_WEE => 1.0,
        _ => 0.0,
    };

    if face_down {
        *tok_center = 0;
        return;
    }

    *tok_center = (card.center.0 as i16) + 1;

    // Playing-card front (Stone cards show no rank/suit in Balatro UI).
    if let Some(base) = &card.base
        && !card.is_stone()
    {
        feats[6] = (f32::from(base.value.id()) - 1.0) / 13.0; // rank 2..14 -> 1/13..1
        feats[7] = match base.suit {
            Suit::Hearts => 0.25,
            Suit::Diamonds => 0.50,
            Suit::Clubs => 0.75,
            Suit::Spades => 1.00,
        };
        feats[8] = (base.value.nominal() as f32) / 11.0;
        feats[9] = if matches!(base.value.id(), 11..=13) {
            1.0
        } else {
            0.0
        };
        let rank_idx = usize::from(base.value.id().saturating_sub(2)).min(12);
        feats[CARD_FEATURE_RANK_ONEHOT_START + rank_idx] = 1.0;
        let suit_idx = match base.suit {
            Suit::Hearts => 0,
            Suit::Diamonds => 1,
            Suit::Clubs => 2,
            Suit::Spades => 3,
        };
        feats[CARD_FEATURE_SUIT_ONEHOT_START + suit_idx] = 1.0;
    }

    // Enhancement / edition / seal / debuff.
    feats[10] = if card.is_stone() { 1.0 } else { 0.0 };
    let enhancement = match card.center {
        centers::M_BONUS => Some(0),
        centers::M_MULT => Some(1),
        centers::M_WILD => Some(2),
        centers::M_GLASS => Some(3),
        centers::M_STEEL => Some(4),
        centers::M_STONE => Some(5),
        centers::M_GOLD => Some(6),
        centers::M_LUCKY => Some(7),
        _ => None,
    };
    feats[11] = enhancement.map_or(0.0, |index| (index as f32 + 1.0) / 8.0);
    if let Some(index) = enhancement {
        feats[CARD_FEATURE_ENHANCEMENT_ONEHOT_START + index] = 1.0;
    }
    if let Some(ed) = card.edition {
        match ed.kind {
            EditionKind::Foil => feats[12] = 1.0,
            EditionKind::Holo => feats[13] = 1.0,
            EditionKind::Polychrome => feats[14] = 1.0,
            EditionKind::Negative => feats[15] = 1.0,
        }
    }
    if let Some(seal) = card.seal {
        let seal_index = match seal {
            Seal::Gold => 0,
            Seal::Red => 1,
            Seal::Blue => 2,
            Seal::Purple => 3,
        };
        feats[16] = (seal_index as f32 + 1.0) / 4.0;
        feats[CARD_FEATURE_SEAL_ONEHOT_START + seal_index] = 1.0;
    }
    feats[17] = if card.debuff { 1.0 } else { 0.0 };

    // Stickers (Stakes / Challenges).
    feats[18] = if card.ability.eternal { 1.0 } else { 0.0 };
    feats[CARD_FEATURE_PERISHABLE] = if card.ability.perishable { 1.0 } else { 0.0 };
    feats[20] = if card.ability.rental { 1.0 } else { 0.0 };
    feats[21] = if card.pinned { 1.0 } else { 0.0 };

    // Economy & affordability.
    feats[22] = (card.cost as f32) / 10.0;
    feats[23] = (card.sell_cost as f32) / 10.0;
    feats[24] = if card.cost <= spendable { 1.0 } else { 0.0 };
    feats[25] = if dollars - card.cost >= 25.0 {
        1.0
    } else {
        0.0
    };

    // Live runtime scaling / ability values (fixes jackdaw v1 stale-joker quirks).
    let a = &card.ability;
    feats[26] = symlog((a.mult + a.t_mult + a.h_mult) as f32);
    feats[27] = symlog((a.t_chips + a.bonus + a.perma_bonus) as f32);
    let xmult = if a.caino_xmult.is_some() {
        a.caino_xmult.unwrap_or(1.0)
    } else if a.h_x_mult > 1.0 {
        a.h_x_mult
    } else {
        a.x_mult
    };
    feats[28] = symlog((xmult - 1.0) as f32);
    let (e0, e1, e2) = extra_numeric_summary(card);
    feats[CARD_FEATURE_EXTRA_0] = e0;
    feats[CARD_FEATURE_EXTRA_1] = e1;
    feats[CARD_FEATURE_EXTRA_2] = e2;
    feats[CARD_FEATURE_RUNTIME_TALLY] = if a.tally.is_some() {
        symlog(a.tally.unwrap_or(0.0) as f32)
    } else if a.invis_rounds.is_some() {
        a.invis_rounds.unwrap_or(0.0) as f32 / 2.0
    } else if a.yorick_discards.is_some() {
        a.yorick_discards.unwrap_or(0.0) as f32 / 23.0
    } else if a.loyalty_remaining.is_some() {
        a.loyalty_remaining.unwrap_or(0.0) as f32 / 6.0
    } else {
        0.0
    };
    feats[CARD_FEATURE_PERISHABLE_TALLY] = if card.ability.perishable {
        card.ability.perish_tally.unwrap_or(0.0) as f32 / perishable_rounds.max(1.0) as f32
    } else {
        0.0
    };
    feats[CARD_FEATURE_TO_DO_HAND] = a
        .to_do_poker_hand
        .map_or(0.0, |hand| (hand.index() as f32 + 1.0) / 12.0);
    feats[CARD_FEATURE_EXTRA_VALUE] = symlog(a.extra_value as f32);
    feats[CARD_FEATURE_H_MULT] = symlog(a.h_mult as f32);
    feats[CARD_FEATURE_H_XMULT_DELTA] = symlog((a.h_x_mult - 1.0) as f32);
    feats[CARD_FEATURE_H_DOLLARS] = symlog(a.h_dollars as f32);
    feats[CARD_FEATURE_P_DOLLARS] = symlog(a.p_dollars as f32);
    feats[CARD_FEATURE_PLAYED_THIS_ANTE] = if a.played_this_ante { 1.0 } else { 0.0 };
    feats[CARD_FEATURE_MULT] = symlog(a.mult as f32);
    feats[CARD_FEATURE_T_MULT] = symlog(a.t_mult as f32);
    feats[CARD_FEATURE_T_CHIPS] = symlog(a.t_chips as f32);
    feats[CARD_FEATURE_BONUS] = symlog(a.bonus as f32);
    feats[CARD_FEATURE_PERMA_BONUS] = symlog(a.perma_bonus as f32);
    feats[CARD_FEATURE_H_SIZE] = symlog(a.h_size as f32);
    feats[CARD_FEATURE_D_SIZE] = symlog(a.d_size as f32);
    feats[CARD_FEATURE_HANDS_PLAYED_AT_CREATE] = symlog(a.hands_played_at_create as f32);
    feats[CARD_FEATURE_COUPONED] = if a.couponed { 1.0 } else { 0.0 };
    feats[CARD_FEATURE_PERMA_DEBUFF] = if a.perma_debuff { 1.0 } else { 0.0 };
    feats[CARD_FEATURE_QUEUE_NEGATIVE_REMOVAL] = if a.queue_negative_removal { 1.0 } else { 0.0 };
    feats[CARD_FEATURE_BURNT_HAND] = symlog(a.burnt_hand.get().unwrap_or(0.0) as f32);
    feats[CARD_FEATURE_INVIS_ROUNDS] = a.invis_rounds.get().unwrap_or(0.0) as f32 / 2.0;
    feats[CARD_FEATURE_CAINO_XMULT] = symlog((a.caino_xmult.get().unwrap_or(1.0) - 1.0) as f32);
    feats[CARD_FEATURE_YORICK_DISCARDS] = a.yorick_discards.get().unwrap_or(0.0) as f32 / 23.0;
    feats[CARD_FEATURE_LOYALTY_REMAINING] = a.loyalty_remaining.get().unwrap_or(0.0) as f32 / 6.0;
    feats[CARD_FEATURE_BASE_XMULT] = symlog((a.x_mult - 1.0) as f32);
    feats[CARD_FEATURE_TALLY] = symlog(a.tally.get().unwrap_or(0.0) as f32);
}

/// Encode the current player-view state into `out`.
pub fn encode_obs(
    game: &Game,
    target_view: TargetSelectView,
    free_moves_used: u8,
    max_free_moves: u8,
    out: &mut ObsOut<'_>,
) {
    debug_assert_eq!(out.global.len(), D_GLOBAL);
    debug_assert_eq!(out.tok_valid.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_kind.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_center.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_slot.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_feats.len(), MAX_TOKENS * D_TOKEN);

    // The model contract has no dynamic token axis. Fail loudly rather than silently truncating
    // a legal state if vanilla data changes or a challenge exceeds these capacities.
    assert!(
        game.gs.areas.play().is_empty(),
        "the play area must resolve before an action-boundary observation"
    );
    let active_entities = game.gs.areas.hand().len()
        + game.gs.areas.jokers().len()
        + game.gs.areas.consumables().len()
        + game.gs.areas.shop_jokers().len()
        + game.gs.areas.shop_vouchers().len()
        + game.gs.areas.shop_booster().len()
        + game.gs.areas.pack_cards().len();
    assert!(active_entities <= MAX_TOKENS);

    out.global.fill(0.0);
    out.tok_valid.fill(0);
    out.tok_kind.fill(KIND_PAD);
    out.tok_center.fill(0);
    out.tok_slot.fill(-1);
    out.tok_feats.fill(0.0);

    let gs = &game.gs;
    let g = &mut out.global;

    // [0..7]: Phase one-hot (6 game phases + TargetSelect override).
    let phase_idx = if target_view.active {
        6
    } else {
        match gs.phase {
            Phase::BlindSelect => 0,
            Phase::SelectingHand => 1,
            Phase::RoundEval => 2,
            Phase::Shop => 3,
            Phase::PackOpening => 4,
            Phase::GameOver => 5,
        }
    };
    g[phase_idx] = 1.0;

    // [7]: is_tactical flag (1.0 in blind play/target-select, 0.0 in macro phases).
    let is_tactical = gs.phase == Phase::SelectingHand;
    g[7] = if is_tactical { 1.0 } else { 0.0 };

    // [8..22]: Run / blind progress & core resources.
    g[8] = (gs.round_resets.ante as f32) / 8.0;
    g[9] = (gs.round as f32) / 24.0;
    g[10] = (gs.skips as f32) / 16.0;
    let slot_idx = gs.blind_on_deck.unwrap_or(BlindSlot::Small).index();
    g[11 + slot_idx] = 1.0; // [11..14]: Small / Big / Boss

    let target_chips = gs.blind.as_ref().map_or(0.0, |b| b.chips.max(0.0));
    let remaining_chips = (target_chips - gs.chips).max(0.0);
    g[14] = (1.0 + target_chips).ln() as f32 / 15.0;
    g[15] = (1.0 + gs.chips.max(0.0)).ln() as f32 / 15.0;
    g[16] = if target_chips > 0.0 {
        (gs.chips / target_chips).clamp(0.0, 2.0) as f32
    } else {
        0.0
    };
    g[17] = (1.0 + remaining_chips).ln() as f32 / 15.0;
    g[18] = (gs.current_round.hands_left as f32) / 6.0;
    g[19] = (gs.current_round.discards_left as f32) / 6.0;
    g[20] = (gs.current_round.hands_played as f32) / 6.0;
    g[21] = (gs.current_round.discards_used as f32) / 6.0;

    // [22..38]: Slots, economy, interest tiers & reroll costs.
    g[22] = (gs.hand_size as f32) / 12.0;
    g[23] = (gs.areas.jokers().len() as f32) / 8.0;
    g[24] = (gs.joker_slots as f32) / 8.0;
    g[25] = (gs.areas.consumables().len() as f32) / 4.0;
    g[26] = (gs.consumable_slots as f32) / 4.0;

    let spendable = gs.dollars - gs.bankrupt_at;
    g[27] = symlog(gs.dollars as f32) / 5.0;
    g[28] = (gs.dollars as f32 / 25.0).clamp(-1.0, 4.0);
    g[29] = (spendable as f32 / 25.0).clamp(-1.0, 4.0);
    g[30] = (gs.interest_cap as f32) / 100.0;
    // Exact normalized distance to key interest thresholds ($5, $10, $15, $20, $25, $50).
    for (ti, &thresh) in [5.0, 10.0, 15.0, 20.0, 25.0, 50.0].iter().enumerate() {
        g[31 + ti] = if gs.dollars >= thresh { 1.0 } else { 0.0 };
    }
    g[37] = (gs.current_round.reroll_cost as f32) / 15.0;

    // [38..48]: Free rerolls, cashout, anti-loop budget, target-select context, Fool & Boss ID.
    g[38] = symlog(gs.current_round.free_rerolls as f32);
    g[39] = (gs.sim.pending_cashout as f32) / 25.0;
    g[40] = if max_free_moves > 0 {
        f32::from(max_free_moves.saturating_sub(free_moves_used)) / f32::from(max_free_moves)
    } else {
        1.0
    };
    g[41] = if target_view.active {
        target_view.min_cards as f32 / 5.0
    } else {
        0.0
    };
    g[42] = if target_view.active {
        target_view.max_cards as f32 / 5.0
    } else {
        0.0
    };
    g[43] = if target_view.active {
        target_view
            .selected_mask
            .iter()
            .map(|word| word.count_ones() as f32)
            .sum::<f32>()
            / 5.0
    } else {
        0.0
    };
    g[44] = target_view
        .source_center
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / NUM_CENTERS as f32);
    g[45] = gs
        .last_tarot_planet
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / NUM_CENTERS as f32);
    // Current ante's Boss Blind ID (always publicly visible in BlindSelect / Run Info).
    let boss_id = gs
        .blind
        .as_ref()
        .filter(|b| b.boss)
        .and_then(|b| b.key)
        .or_else(|| gs.round_resets.blind_choice(BlindSlot::Boss));
    g[46] = boss_id.map_or(0.0, |b| (f32::from(b.0) + 1.0) / (BLINDS.len() as f32));
    g[47] = if gs.blind.as_ref().is_some_and(|b| b.disabled) {
        1.0
    } else {
        0.0
    };

    // [48..108]: All 12 poker hands × 5 features (level, log_chips, log_mult, played, played_round).
    for (hi, h) in gs.hands.iter().enumerate() {
        let base = 48 + hi * 5;
        g[base] = (h.level as f32) / 15.0;
        g[base + 1] = (1.0 + h.chips.max(0.0)).ln() as f32 / 8.0;
        g[base + 2] = (1.0 + h.mult.max(0.0)).ln() as f32 / 6.0;
        g[base + 3] = symlog(h.played as f32);
        g[base + 4] = if h.played_this_round > 0.0 { 1.0 } else { 0.0 };
    }

    // [108..132]: The Eye played hands (12) + The Mouth locked hand (12).
    if let Some(b) = &gs.blind {
        for &ht in &b.eye_hands {
            g[108 + ht.index()] = 1.0;
        }
        if let Some(ht) = b.mouth_hand {
            g[120 + ht.index()] = 1.0;
        }
    }

    // [132..164]: 32 binary owned Vouchers (in jackdaw_data CenterSet::Voucher order).
    let mut v_slot = 0usize;
    for (cid, center) in jackdaw_data::CENTERS.iter().enumerate() {
        if center.set == jackdaw_data::CenterSet::Voucher && v_slot < 32 {
            if gs.sets.used_vouchers.contains(CenterId(cid as u16)) {
                g[132 + v_slot] = 1.0;
            }
            v_slot += 1;
        }
    }

    // [164..188]: 24 held Tag counts (capped).
    for held in &gs.tags {
        let ti = usize::from(held.id.0);
        if ti < 24 {
            g[164 + ti] += 1.0;
        }
    }
    for slot in &mut g[164..188] {
        *slot = symlog(*slot);
    }

    // [188..190]: Previewed Small & Big Blind skip tags (visible on BlindSelect).
    if let Some(tags) = gs.round_resets.blind_tags {
        if let Some(t0) = tags[0] {
            g[188] = (f32::from(t0.0) + 1.0) / (TAGS.len() as f32);
        }
        if let Some(t1) = tags[1] {
            g[189] = (f32::from(t1.0) + 1.0) / (TAGS.len() as f32);
        }
    }

    // [190..226]: Zero-leak unseen deck multiset summary (deck U wheel_flipped face-down hand cards;
    // plus discard pile if boss can deal face-down so exchanging unseen cards never leaks).
    let include_discard = boss_can_deal_face_down(game);
    let mut unseen_total = 0.0f32;
    let mut count_card = |c: &Card, g: &mut [f32]| {
        unseen_total += 1.0;
        if let Some(base) = &c.base
            && !c.is_stone()
        {
            let r_i = usize::from(base.value.id().saturating_sub(2)).min(12);
            g[190 + r_i] += 1.0; // [190..203]: 13 ranks
            let s_i = match base.suit {
                Suit::Hearts => 0,
                Suit::Diamonds => 1,
                Suit::Clubs => 2,
                Suit::Spades => 3,
            };
            g[203 + s_i] += 1.0; // [203..207]: 4 suits
            g[327 + s_i * 13 + r_i] += 1.0; // [327..379]: rank x suit multiset
        }
        // [207..215]: 8 enhancements
        let enh_i = match c.center {
            centers::M_BONUS => Some(0),
            centers::M_MULT => Some(1),
            centers::M_WILD => Some(2),
            centers::M_GLASS => Some(3),
            centers::M_STEEL => Some(4),
            centers::M_STONE => Some(5),
            centers::M_GOLD => Some(6),
            centers::M_LUCKY => Some(7),
            _ => None,
        };
        if let Some(ei) = enh_i {
            g[207 + ei] += 1.0;
        }
        // [215..219]: 4 editions
        if let Some(ed) = c.edition {
            let ed_i = match ed.kind {
                EditionKind::Foil => 0,
                EditionKind::Holo => 1,
                EditionKind::Polychrome => 2,
                EditionKind::Negative => 3,
            };
            g[215 + ed_i] += 1.0;
        }
        // [219..223]: 4 seals
        if let Some(seal) = c.seal {
            let sl_i = match seal {
                Seal::Gold => 0,
                Seal::Red => 1,
                Seal::Blue => 2,
                Seal::Purple => 3,
            };
            g[219 + sl_i] += 1.0;
        }
    };
    for c in gs.areas.deck().iter() {
        count_card(c, g);
    }
    for c in gs.areas.hand().iter() {
        if c.wheel_flipped || c.facing == Facing::Back {
            count_card(c, g);
        }
    }
    if include_discard {
        for c in gs.areas.discard().iter() {
            count_card(c, g);
        }
    }
    let denom = unseen_total.max(1.0);
    for slot in &mut g[190..223] {
        *slot /= denom;
    }
    g[223] = unseen_total / 52.0;
    g[224] = (gs.areas.hand().len() as f32) / 12.0;
    g[225] = (gs.areas.discard().len() as f32) / 52.0;

    // [226..240]: Dynamic Joker round targets (Idol, Mail-In, Ancient, Castle), pack info, stake.
    let cr = &gs.current_round;
    g[226] = (f32::from(cr.idol_card.1.id()) - 1.0) / 13.0;
    g[227] = match cr.idol_card.0 {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[228] = (f32::from(cr.mail_card.id()) - 1.0) / 13.0;
    g[229] = match cr.ancient_card {
        Some(Suit::Hearts) => 0.25,
        Some(Suit::Diamonds) => 0.50,
        Some(Suit::Clubs) => 0.75,
        Some(Suit::Spades) => 1.00,
        None => 0.0,
    };
    g[230] = match cr.castle_card {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[231] = (cr.most_played_poker_hand.index() as f32 + 1.0) / 12.0;
    g[232] = gs
        .pack
        .as_ref()
        .map_or(0.0, |p| (p.choices_remaining as f32) / 2.0);
    g[233] = (gs.stake as f32) / 8.0;
    g[234] = (gs.probabilities_normal as f32) / 4.0;
    g[235] = if gs.sim.shop_free { 1.0 } else { 0.0 };
    // [236..244]: Quick flags for rule-bending Jokers owned (visible face-up only).
    for j in gs.areas.jokers().iter() {
        if j.debuff || j.facing == Facing::Back {
            continue;
        }
        match j.center {
            centers::J_FOUR_FINGERS => g[236] = 1.0,
            centers::J_SHORTCUT => g[237] = 1.0,
            centers::J_SMEARED => g[238] = 1.0,
            centers::J_SPLASH => g[239] = 1.0,
            centers::J_PAREIDOLIA => g[240] = 1.0,
            centers::J_BLUEPRINT => g[241] = 1.0,
            centers::J_BRAINSTORM => g[242] = 1.0,
            centers::J_CEREMONIAL => g[243] = 1.0,
            _ => {}
        }
    }
    // [244..256]: Boss rule indicators (active non-disabled boss).
    if let Some(b) = &gs.blind
        && !b.disabled
        && let Some(key) = b.key
    {
        match key.key() {
            "bl_psychic" => g[244] = 1.0,
            "bl_eye" => g[245] = 1.0,
            "bl_mouth" => g[246] = 1.0,
            "bl_flint" => g[247] = 1.0,
            "bl_hook" => g[248] = 1.0,
            "bl_water" => g[249] = 1.0,
            "bl_needle" => g[250] = 1.0,
            "bl_arm" => g[251] = 1.0,
            "bl_ox" => g[252] = 1.0,
            "bl_final_bell" => g[253] = 1.0,
            "bl_final_acorn" => g[254] = 1.0,
            "bl_final_leaf" => g[255] = 1.0,
            _ => {}
        }
    }

    // [256..272]: 15-deck one-hot identity + fallback slot for other/challenge backs.
    let back_idx = match gs.back.key() {
        "b_red" => 0,
        "b_blue" => 1,
        "b_yellow" => 2,
        "b_green" => 3,
        "b_black" => 4,
        "b_magic" => 5,
        "b_nebula" => 6,
        "b_ghost" => 7,
        "b_abandoned" => 8,
        "b_checkered" => 9,
        "b_zodiac" => 10,
        "b_painted" => 11,
        "b_anaglyph" => 12,
        "b_plasma" => 13,
        "b_erratic" => 14,
        _ => 15,
    };
    g[256 + back_idx] = 1.0;

    // [272..312]: Public run context that does not fit in the legacy 272-float block.
    // These are dynamic economy/round settings and history, not hidden card identities.
    g[272] = (gs.interest_amount as f32) / 5.0;
    g[273] = (gs.discount_percent as f32) / 100.0;
    g[274] = (gs.inflation as f32) / 50.0;
    g[275] = (gs.rental_rate as f32) / 10.0;
    g[276] = (gs.unused_discards as f32) / 20.0;
    g[277] = (gs.base_reroll_cost as f32) / 15.0;
    g[278] = (gs.starting_deck_size as f32) / 100.0;
    g[279] = (gs.pack_size as f32) / 10.0;
    g[280] = (gs.ecto_minus as f32) / 10.0;
    g[281] = (gs.shop_joker_max as f32) / 12.0;
    g[282] = if gs.first_shop_buffoon { 1.0 } else { 0.0 };
    g[283] = if gs.round_resets.boss_rerolled {
        1.0
    } else {
        0.0
    };
    g[284] = (gs.round_bonus.next_hands as f32) / 10.0;
    g[285] = (gs.round_bonus.discards as f32) / 10.0;
    g[286] = (gs.current_round.reroll_cost_increase as f32) / 15.0;
    g[287] = (gs.current_round.jokers_purchased as f32) / 20.0;

    // [288..300]: Last completed hand identity. All-zero means no hand has been played.
    if let Some(hand) = gs.last_hand_played {
        g[288 + hand.index()] = 1.0;
    }
    g[300] = if gs.last_hand_played.is_some() {
        1.0
    } else {
        0.0
    };

    // [301..306]: Open booster type: Arcana, Celestial, Spectral, Standard, Buffoon.
    if let Some(pack) = &gs.pack {
        let pack_idx = match pack.kind.as_str() {
            "Arcana" => Some(0),
            "Celestial" => Some(1),
            "Spectral" => Some(2),
            "Standard" => Some(3),
            "Buffoon" => Some(4),
            _ => None,
        };
        if let Some(index) = pack_idx {
            g[301 + index] = 1.0;
        }
    }

    // [306..312]: Active blind behavior beyond its catalog ID.
    if let Some(blind) = &gs.blind {
        g[306] = if blind.triggered { 1.0 } else { 0.0 };
        g[307] = if blind.prepped { 1.0 } else { 0.0 };
        g[308] = blind.discards_sub.unwrap_or(0.0) as f32 / 6.0;
        g[309] = blind.hands_sub.unwrap_or(0.0) as f32 / 6.0;
        g[310] = blind.mult as f32 / 10.0;
        g[311] = blind.dollars as f32 / 25.0;
    }

    // [312..327]: The three blind choices shown on BlindSelect, grouped by blind slot.
    let blind_amount = jackdaw_core::rules::get_blind_amount(game, gs.round_resets.ante);
    let orbital_hands = gs.orbital_choices.get(&gs.round_resets.ante.to_string());
    for slot in BlindSlot::ALL {
        let index = slot.index();
        let choice = gs.round_resets.blind_choice(slot).or(match slot {
            BlindSlot::Small => blind_by_key("bl_small"),
            BlindSlot::Big => blind_by_key("bl_big"),
            BlindSlot::Boss => None,
        });
        g[BLIND_SELECT_FEATURE_START + index] = choice.map_or(0.0, |blind| {
            (f32::from(blind.0) + 1.0) / BLINDS.len() as f32
        });
        g[BLIND_SELECT_FEATURE_START + 3 + index] = match gs.round_resets.blind_state(slot) {
            "Select" => 1.0 / 6.0,
            "Current" => 2.0 / 6.0,
            "Upcoming" => 3.0 / 6.0,
            "Skipped" => 4.0 / 6.0,
            "Defeated" => 5.0 / 6.0,
            "Hide" => 1.0,
            _ => 0.0,
        };
        g[BLIND_SELECT_FEATURE_START + 6 + index] = choice.map_or(0.0, |blind| {
            let chips = (blind_amount * blind.get().mult * gs.starting_params.ante_scaling)
                .floor()
                .max(0.0);
            (1.0 + chips).ln() as f32 / 15.0
        });
        let tag = if slot == BlindSlot::Boss {
            None
        } else {
            gs.round_resets.blind_tags.and_then(|tags| tags[index])
        };
        g[BLIND_SELECT_FEATURE_START + 9 + index] =
            tag.map_or(0.0, |tag| (f32::from(tag.0) + 1.0) / TAGS.len() as f32);
        let orbital_hand = tag
            .filter(|tag| tag.key() == "tag_orbital")
            .and_then(|_| orbital_hands.map(|hands| hands[index]));
        g[BLIND_SELECT_FEATURE_START + 12 + index] =
            orbital_hand.map_or(0.0, |hand| (hand.index() as f32 + 1.0) / 12.0);
    }

    // [379..387]: Last scoring result, deck sizes, and public pile counts.
    if let Some(score) = gs.sim.last_score {
        g[379] = (1.0 + score.chips.max(0.0)).ln() as f32 / 15.0;
        g[380] = (1.0 + score.mult.max(0.0)).ln() as f32 / 15.0;
        g[381] = (1.0 + score.total.max(0.0)).ln() as f32 / 15.0;
        g[382] = score.dollars as f32 / 25.0;
        g[383] = 1.0;
        g[384] = if score.debuffed { 1.0 } else { 0.0 };
    }
    g[385] = gs.areas.deck().len() as f32 / 100.0;
    g[386] = gs.areas.discard().len() as f32 / 100.0;

    // [387..435]: Remaining public player_view fields that affect future transitions.
    let challenge_idx = gs
        .challenge
        .as_deref()
        .and_then(|id| {
            jackdaw_data::CHALLENGES
                .iter()
                .position(|challenge| challenge.id == id)
        })
        .map_or(0, |index| index + 1);
    debug_assert!(challenge_idx <= NUM_CHALLENGES);
    g[PLAYER_VIEW_AUDIT_FEATURE_START + challenge_idx] = 1.0;
    g[408] = (gs.win_ante as f32) / 8.0;
    g[409] = if gs.won { 1.0 } else { 0.0 };
    g[410] = symlog(gs.hands_played as f32);
    g[411] = symlog(gs.bankrupt_at as f32);
    for (index, hand) in gs.hands.iter().enumerate() {
        g[HAND_VISIBILITY_FEATURE_START + index] = if hand.visible { 1.0 } else { 0.0 };
    }
    for (index, key) in ["tarot", "planet", "spectral", "tarot_planet", "all"]
        .into_iter()
        .enumerate()
    {
        g[CONSUMABLE_USAGE_FEATURE_START + index] =
            symlog(gs.consumeable_usage.totals.get(key).copied().unwrap_or(0.0) as f32);
    }
    g[LAST_PLAY_SUMMARY_FEATURE_START - 1] = if gs.blind.as_ref().is_some_and(|blind| blind.boss)
    {
        1.0
    } else {
        0.0
    };
    if let Some(play) = game.last_play() {
        g[LAST_PLAY_SUMMARY_FEATURE_START] = 1.0;
        g[LAST_PLAY_SUMMARY_FEATURE_START + 1] = symlog(play.played.len() as f32);
        g[LAST_PLAY_SUMMARY_FEATURE_START + 2] = symlog(play.scoring.len() as f32);
        g[LAST_PLAY_SUMMARY_FEATURE_START + 3] = symlog(play.events.len() as f32);
        g[LAST_PLAY_SUMMARY_FEATURE_START + 4] = play.level as f32 / 15.0;
    }

    // [435..2220]: Canonical public deck-view set. Pile order is hidden and deliberately not
    // encoded; sorting makes the representation invariant to that order.
    let mut deck_cards: Vec<(&Card, bool)> = AreaId::PLAYING
        .into_iter()
        .flat_map(|area| {
            gs.areas
                .get(area)
                .iter()
                .map(move |card| (card, area == AreaId::Deck || card.wheel_flipped))
        })
        .collect();
    assert!(deck_cards.len() <= NUM_DECK_TOKENS);
    let edition_id = |card: &Card| {
        card.edition.map_or(0, |edition| match edition.kind {
            EditionKind::Foil => 1,
            EditionKind::Holo => 2,
            EditionKind::Polychrome => 3,
            EditionKind::Negative => 4,
        })
    };
    let seal_id = |card: &Card| {
        card.seal.map_or(0, |seal| match seal {
            Seal::Gold => 1,
            Seal::Red => 2,
            Seal::Blue => 3,
            Seal::Purple => 4,
        })
    };
    deck_cards.sort_by_key(|(card, remaining)| {
        let base = card
            .base
            .filter(|_| !card.is_stone())
            .map_or(u8::MAX, |base| base.front.0);
        (
            base,
            card.center.0,
            edition_id(card),
            seal_id(card),
            card.ability.perma_bonus.to_bits(),
            *remaining,
        )
    });
    for (slot, (card, remaining)) in deck_cards.into_iter().enumerate() {
        let base_idx = card.base.filter(|_| !card.is_stone()).map_or(0.0, |base| {
            (f32::from(base.front.0) + 1.0) / NUM_BASE_CARDS as f32
        });
        let offset = DECK_FEATURE_START + slot * D_DECK_FEATURE;
        g[offset] = 1.0;
        g[offset + 1] = base_idx;
        g[offset + 2] = (f32::from(card.center.0) + 1.0) / NUM_CENTERS as f32;
        g[offset + 3] = edition_id(card) as f32 / 4.0;
        g[offset + 4] = seal_id(card) as f32 / 4.0;
        g[offset + 5] = symlog(card.ability.perma_bonus as f32);
        g[offset + 6] = if remaining { 1.0 } else { 0.0 };
    }

    // Held Tags in trigger order.
    assert!(gs.tags.len() <= NUM_HELD_TAG_FEATURES);
    for (slot, tag) in gs.tags.iter().enumerate() {
        g[HELD_TAG_FEATURE_START + slot] = (f32::from(tag.id.0) + 1.0) / TAGS.len() as f32;
    }

    // ---- Encode the shared entity pool ----
    // Tokens are packed contiguously by kind. Type semantics come from tok_kind, not from a
    // preallocated zone offset. Hand remains first so the 10-card play window and target indices
    // can use their existing local ordering.
    let mut cursor = 0usize;

    // 1) Hand cards — unordered set encoded with explicit slot positions.
    for (i, card) in gs.areas.hand().iter().enumerate() {
        let t = cursor;
        cursor += 1;
        let sel =
            target_view.active && ((target_view.selected_mask[i / 64] & (1u64 << (i % 64))) != 0);
        encode_card_token(
            card,
            AreaId::Hand,
            KIND_HAND,
            i as i16,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            sel,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 2) Jokers — ordered subset of the shared pool.
    for (i, card) in gs.areas.jokers().iter().enumerate() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::Jokers,
            KIND_JOKER,
            i as i16,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 3) Consumables — unordered subset of the shared pool.
    for card in gs.areas.consumables().iter() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::Consumables,
            KIND_CONSUMABLE,
            -1,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 4) Shop cards — unordered subset of the shared pool.
    for card in gs.areas.shop_jokers().iter() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::ShopJokers,
            KIND_SHOP_CARD,
            -1,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 5) Shop vouchers — unordered subset of the shared pool.
    for card in gs.areas.shop_vouchers().iter() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::ShopVouchers,
            KIND_VOUCHER,
            -1,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 6) Shop boosters — unordered subset of the shared pool.
    for card in gs.areas.shop_booster().iter() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::ShopBooster,
            KIND_BOOSTER,
            -1,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 7) Pack cards — unordered subset of the shared pool.
    for card in gs.areas.pack_cards().iter() {
        let t = cursor;
        cursor += 1;
        encode_card_token(
            card,
            AreaId::PackCards,
            KIND_PACK_CARD,
            -1,
            spendable,
            gs.dollars,
            gs.perishable_rounds,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }
    assert_eq!(cursor, active_entities);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{
        CARD_FEATURE_BASE_XMULT, CARD_FEATURE_BURNT_HAND, CARD_FEATURE_CAINO_XMULT,
        CARD_FEATURE_COUPONED, CARD_FEATURE_D_SIZE, CARD_FEATURE_ENHANCEMENT_ONEHOT_START,
        CARD_FEATURE_H_SIZE, CARD_FEATURE_HANDS_PLAYED_AT_CREATE, CARD_FEATURE_INVIS_ROUNDS,
        CARD_FEATURE_LOYALTY_REMAINING, CARD_FEATURE_PERISHABLE, CARD_FEATURE_PERISHABLE_TALLY,
        CARD_FEATURE_PERMA_DEBUFF, CARD_FEATURE_QUEUE_NEGATIVE_REMOVAL,
        CARD_FEATURE_RANK_ONEHOT_START, CARD_FEATURE_SEAL_ONEHOT_START,
        CARD_FEATURE_SUIT_ONEHOT_START, CARD_FEATURE_TALLY, CARD_FEATURE_YORICK_DISCARDS,
        CONSUMABLE_USAGE_FEATURE_START, HAND_VISIBILITY_FEATURE_START, MAX_VOUCHER_TOKENS,
        PLAYER_VIEW_AUDIT_FEATURE_START,
    };
    use jackdaw_core::action::Action;
    use jackdaw_core::card::OptF64;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::center_by_key;

    struct Encoded {
        global: Vec<f32>,
        tok_valid: Vec<u8>,
        tok_kind: Vec<i16>,
        tok_center: Vec<i16>,
        tok_slot: Vec<i16>,
        tok_feats: Vec<f32>,
    }

    fn encode(game: &Game) -> Encoded {
        let mut out = Encoded {
            global: vec![0.0; D_GLOBAL],
            tok_valid: vec![0; MAX_TOKENS],
            tok_kind: vec![0; MAX_TOKENS],
            tok_center: vec![0; MAX_TOKENS],
            tok_slot: vec![0; MAX_TOKENS],
            tok_feats: vec![0.0; MAX_TOKENS * D_TOKEN],
        };
        encode_obs(
            game,
            TargetSelectView::default(),
            0,
            6,
            &mut ObsOut {
                global: &mut out.global,
                tok_valid: &mut out.tok_valid,
                tok_kind: &mut out.tok_kind,
                tok_center: &mut out.tok_center,
                tok_slot: &mut out.tok_slot,
                tok_feats: &mut out.tok_feats,
            },
        );
        out
    }

    fn joker_feature(encoded: &Encoded, feature: usize) -> f32 {
        let token = encoded
            .tok_kind
            .iter()
            .zip(&encoded.tok_valid)
            .position(|(&kind, &valid)| valid != 0 && kind == KIND_JOKER)
            .expect("a Joker token");
        encoded.tok_feats[token * D_TOKEN + feature]
    }

    #[test]
    fn perishable_presence_and_remaining_rounds_are_distinct() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "PERISH01".to_string(),
            challenge: None,
        })
        .unwrap();
        game.step_in_place(&Action::SelectBlind).unwrap();

        let mut spec = AddSpec::new(AddKey::parse("j_joker").unwrap());
        spec.perishable = Some(3.0);
        let id = game.debug_add(&spec).unwrap();
        game.card_mut(id).ability.perish_tally = OptF64::some(3.0);

        let active = encode(&game);
        assert_eq!(joker_feature(&active, CARD_FEATURE_PERISHABLE), 1.0);
        assert!((joker_feature(&active, CARD_FEATURE_PERISHABLE_TALLY) - 0.6).abs() < 1e-6);

        game.card_mut(id).ability.perish_tally = OptF64::some(0.0);
        let expired = encode(&game);
        assert_eq!(joker_feature(&expired, CARD_FEATURE_PERISHABLE), 1.0);
        assert_eq!(joker_feature(&expired, CARD_FEATURE_PERISHABLE_TALLY), 0.0);

        game.card_mut(id).ability.perishable = false;
        game.card_mut(id).ability.perish_tally = OptF64::NONE;
        let plain = encode(&game);
        assert_eq!(joker_feature(&plain, CARD_FEATURE_PERISHABLE), 0.0);
        assert_eq!(joker_feature(&plain, CARD_FEATURE_PERISHABLE_TALLY), 0.0);
    }

    #[test]
    fn extra_table_values_and_runtime_tally_do_not_overwrite_each_other() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "YORICK01".to_string(),
            challenge: None,
        })
        .unwrap();
        game.step_in_place(&Action::SelectBlind).unwrap();
        game.debug_add(&AddSpec::new(AddKey::parse("j_yorick").unwrap()))
            .unwrap();

        let encoded = encode(&game);
        let extra_1 = joker_feature(&encoded, crate::constants::CARD_FEATURE_EXTRA_1);
        let runtime_tally = joker_feature(&encoded, crate::constants::CARD_FEATURE_RUNTIME_TALLY);
        assert!(extra_1 > 0.0);
        assert!((runtime_tally - 1.0).abs() < 1e-6);
        assert_ne!(extra_1, runtime_tally);
    }

    #[test]
    fn extended_public_ability_fields_are_encoded() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "ABILITY59".to_string(),
            challenge: None,
        })
        .unwrap();
        game.step_in_place(&Action::SelectBlind).unwrap();
        let id = game
            .debug_add(&AddSpec::new(AddKey::parse("j_joker").unwrap()))
            .unwrap();
        let ability = &mut game.card_mut(id).ability;
        ability.h_size = 2.0;
        ability.d_size = 1.0;
        ability.hands_played_at_create = 7.0;
        ability.couponed = true;
        ability.perma_debuff = true;
        ability.queue_negative_removal = true;
        ability.burnt_hand = OptF64::some(2.0);
        ability.invis_rounds = OptF64::some(1.0);
        ability.caino_xmult = OptF64::some(1.5);
        ability.yorick_discards = OptF64::some(7.0);
        ability.loyalty_remaining = OptF64::some(3.0);
        ability.x_mult = 2.0;
        ability.tally = OptF64::some(4.0);

        let encoded = encode(&game);
        assert_eq!(joker_feature(&encoded, CARD_FEATURE_COUPONED), 1.0);
        assert_eq!(joker_feature(&encoded, CARD_FEATURE_PERMA_DEBUFF), 1.0);
        assert_eq!(
            joker_feature(&encoded, CARD_FEATURE_QUEUE_NEGATIVE_REMOVAL),
            1.0
        );
        assert!(joker_feature(&encoded, CARD_FEATURE_H_SIZE) > 0.0);
        assert!(joker_feature(&encoded, CARD_FEATURE_D_SIZE) > 0.0);
        assert!(joker_feature(&encoded, CARD_FEATURE_HANDS_PLAYED_AT_CREATE) > 0.0);
        assert!(joker_feature(&encoded, CARD_FEATURE_BURNT_HAND) > 0.0);
        assert!((joker_feature(&encoded, CARD_FEATURE_INVIS_ROUNDS) - 0.5).abs() < 1e-6);
        assert!((joker_feature(&encoded, CARD_FEATURE_YORICK_DISCARDS) - 7.0 / 23.0).abs() < 1e-6);
        assert!((joker_feature(&encoded, CARD_FEATURE_LOYALTY_REMAINING) - 0.5).abs() < 1e-6);
        assert!(joker_feature(&encoded, CARD_FEATURE_CAINO_XMULT) > 0.0);
        assert!(joker_feature(&encoded, CARD_FEATURE_BASE_XMULT) > 0.0);
        assert!(joker_feature(&encoded, CARD_FEATURE_TALLY) > 0.0);
    }

    #[test]
    fn playing_card_categories_use_one_hot_features() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "ONEHOT88".to_string(),
            challenge: None,
        })
        .unwrap();
        game.step_in_place(&Action::SelectBlind).unwrap();
        let sort_id = game.gs.areas.hand()[0].sort_id;
        let card = game.card_mut(sort_id);
        card.center = centers::M_BONUS;
        card.seal = Some(Seal::Gold);

        let encoded = encode(&game);
        let hand_token = encoded
            .tok_kind
            .iter()
            .zip(&encoded.tok_valid)
            .position(|(&kind, &valid)| valid != 0 && kind == KIND_HAND)
            .expect("a Hand token");
        let features = &encoded.tok_feats[hand_token * D_TOKEN..(hand_token + 1) * D_TOKEN];
        assert_eq!(
            features[CARD_FEATURE_RANK_ONEHOT_START..CARD_FEATURE_RANK_ONEHOT_START + 13]
                .iter()
                .sum::<f32>(),
            1.0
        );
        assert_eq!(
            features[CARD_FEATURE_SUIT_ONEHOT_START..CARD_FEATURE_SUIT_ONEHOT_START + 4]
                .iter()
                .sum::<f32>(),
            1.0
        );
        assert_eq!(
            features
                [CARD_FEATURE_ENHANCEMENT_ONEHOT_START..CARD_FEATURE_ENHANCEMENT_ONEHOT_START + 8]
                .iter()
                .sum::<f32>(),
            1.0
        );
        assert_eq!(
            features[CARD_FEATURE_SEAL_ONEHOT_START..CARD_FEATURE_SEAL_ONEHOT_START + 4]
                .iter()
                .sum::<f32>(),
            1.0
        );
    }

    #[test]
    fn all_tagged_shop_vouchers_fit_the_observation_contract() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "VOUCHER8".to_string(),
            challenge: None,
        })
        .unwrap();
        for _ in 0..MAX_VOUCHER_TOKENS {
            game.debug_add(&AddSpec::new(
                AddKey::parse("v_overstock_norm").expect("voucher"),
            ))
            .unwrap();
        }
        let encoded = encode(&game);
        assert_eq!(
            encoded
                .tok_kind
                .iter()
                .zip(&encoded.tok_valid)
                .filter(|&(&kind, &valid)| valid != 0 && kind == KIND_VOUCHER)
                .count(),
            MAX_VOUCHER_TOKENS,
        );
    }

    #[test]
    fn remaining_player_view_context_is_encoded() {
        let mut game = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "PLAYERVIEW".to_string(),
            challenge: None,
        })
        .unwrap();
        let challenge_index = jackdaw_data::CHALLENGES
            .iter()
            .position(|challenge| challenge.id == "c_omelette_1")
            .unwrap();
        game.gs.challenge = Some("c_omelette_1".to_string());
        game.gs.win_ante = 8.0;
        game.gs.won = true;
        game.gs.hands_played = 17.0;
        game.gs.bankrupt_at = -5.0;
        game.gs.hands[0].visible = true;
        game.gs
            .consumeable_usage
            .totals
            .insert("tarot".to_string(), 3.0);

        let encoded = encode(&game);
        assert_eq!(encoded.global[PLAYER_VIEW_AUDIT_FEATURE_START], 0.0);
        assert_eq!(
            encoded.global[PLAYER_VIEW_AUDIT_FEATURE_START + 1 + challenge_index],
            1.0
        );
        assert_eq!(encoded.global[408], 1.0);
        assert_eq!(encoded.global[409], 1.0);
        assert!(encoded.global[410] > 0.0);
        assert!(encoded.global[411] < 0.0);
        assert_eq!(encoded.global[HAND_VISIBILITY_FEATURE_START], 1.0);
        assert!(encoded.global[CONSUMABLE_USAGE_FEATURE_START] > 0.0);
    }
}
