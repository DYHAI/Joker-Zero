//! Single-environment state machine wrapping `jackdaw_core::game::Game`.
//!
//! Features:
//! - Semantic action space with a shared token/action pointer for entity inventory actions.
//! - 100% pure RL learned Joker & Hand ordering (`SwapJokerRight`, `SwapHandRight`, `SortHand`)
//!   protected by both a per-turn free-move budget and an exact visited-order cycle guard.
//! - Full 1..=3 card targeting sub-phase (`TargetSelect`) for every Tarot & Spectral card
//!   (both owned consumables and Arcana/Spectral booster packs), honoring Cerulean Bell.
//! - Outcome-aligned milestone or win-only rewards (zero myopic build shaping).
//! - Snapshot/restore and `resample_hidden(seed)` for late-ante boss practice & zero-leak tests.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, HandSort, Phase};
use jackdaw_data::{CenterId, center_by_key};

use crate::constants::{
    ACT_CANCEL_TARGET, ACT_CASH_OUT, ACT_CONFIRM_TARGET, ACT_DISCARD_START, ACT_ENTITY_ACTION_END,
    ACT_ENTITY_ACTION_START, ACT_META_START, ACT_NEXT_ROUND, ACT_PLAY_START, ACT_REROLL_BOSS,
    ACT_REROLL_SHOP, ACT_SELECT_BLIND, ACT_SKIP_BLIND, ACT_SKIP_PACK, ACT_SORT_HAND_RANK,
    ACT_SORT_HAND_SUIT, ACT_TARGET_CARD_START, ACTION_DIM, ENTITY_ACTION_BUY_AND_USE,
    ENTITY_ACTION_BUY_SHOP, ENTITY_ACTION_OPEN_BOOSTER, ENTITY_ACTION_PICK_PACK,
    ENTITY_ACTION_REDEEM_VOUCHER, ENTITY_ACTION_SELL_CONSUMABLE, ENTITY_ACTION_SELL_JOKER,
    ENTITY_ACTION_SWAP_HAND_RIGHT, ENTITY_ACTION_SWAP_JOKER_RIGHT, ENTITY_ACTION_TARGET_HAND,
    ENTITY_ACTION_USE_CONSUMABLE, HAND_WINDOW, MAX_TOKENS, SUBSETS, entity_action_id,
};
use crate::obs::{ObsOut, TargetSelectView, encode_obs};
use crate::preview::compute_play_previews;

const BALATRO_SEED_ALPHABET: &[u8] = b"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewardMode {
    /// Outcome-only sparse milestones: +0.10 per blind cleared (+0.15 extra on Boss) + 4.0 win.
    Milestone,
    /// Pure terminal win signal (+1.0 on Ante 8 clear, 0.0 otherwise).
    WinOnly,
    /// White-stake endless depth reward: every clear becomes more valuable at deeper Antes.
    ///
    /// The Ante 8 milestone is paid exactly once. Endless runs receive no repeated win reward,
    /// which prevents the persistent `gs.won` flag from becoming an action-farming signal.
    Endless,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingKind {
    UseConsumable(usize),
    BuyAndUse(usize),
    PickPackCard(usize),
}

#[derive(Clone, Copy, Debug)]
struct PendingTarget {
    kind: PendingKind,
    card_sort_id: u32,
    center: CenterId,
    check_use: bool,
    min_cards: usize,
    max_cards: usize,
    selected_mask: [u64; 4],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepResult {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub ep_won: bool,
    pub ep_ante: f32,
    pub ep_rounds: f32,
    pub ep_score: f32,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_balatro_seed(state: &mut u64) -> String {
    let mut val = splitmix64(state);
    let mut buf = [0u8; 8];
    let n = BALATRO_SEED_ALPHABET.len() as u64;
    for b in &mut buf {
        let rem = (val % n) as usize;
        val /= n;
        *b = BALATRO_SEED_ALPHABET[rem];
    }
    String::from_utf8(buf.to_vec()).expect("ascii seed")
}

/// Hash the current (joker sort_ids, hand sort_ids) order for exact cycle prevention.
fn order_hash(joker_ids: &[u32], hand_ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, x: u64| {
        *h ^= x;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, joker_ids.len() as u64);
    for &id in joker_ids {
        mix(&mut h, u64::from(id));
    }
    mix(&mut h, 0xffff_ffff);
    mix(&mut h, hand_ids.len() as u64);
    for &id in hand_ids {
        mix(&mut h, u64::from(id));
    }
    h
}

/// Resolve Balatro's persistent `gs.won` flag into "the Ante-8 Boss was actually defeated".
///
/// The engine sets `gs.won` before testing whether the Ante-8 Boss run is game over. A loss to
/// that Boss therefore needs to be rejected, while a later endless-mode GameOver keeps the win.
fn resolved_run_won(game: &Game) -> bool {
    let gs = &game.gs;
    gs.won && !(gs.phase == Phase::GameOver && gs.round_resets.ante == gs.win_ante)
}

/// Reward for clearing one blind at `ante`.
///
/// `sqrt(ante)` makes every later blind worth more while keeping the return in a practical critic
/// range. Bosses pay 50% more; Ante 8 receives no separate landmark bonus.
fn endless_blind_reward(ante: f64, boss: bool) -> f32 {
    let depth = ante.max(1.0).sqrt() as f32;
    let boss_multiplier = if boss { 1.5 } else { 1.0 };
    0.08 * depth * boss_multiplier
}

/// Potential-based score progress within one blind.
///
/// The shaping potential is `clear_reward * sqrt(chips/target)`. Only its positive delta is paid,
/// so fractional target progress provides a dense signal while the full shaping amount is capped
/// at 25% of the corresponding blind-clear reward.
fn endless_score_progress_reward(
    ante: f64,
    boss: bool,
    target: f64,
    chips_before: f64,
    chips_after: f64,
) -> f32 {
    if !target.is_finite() || target <= 0.0 || chips_after <= chips_before {
        return 0.0;
    }
    let before = (chips_before.max(0.0) / target).clamp(0.0, 1.0).sqrt();
    let after = (chips_after.max(0.0) / target).clamp(0.0, 1.0).sqrt();
    0.25 * endless_blind_reward(ante, boss) * (after - before) as f32
}

pub struct SingleEnv {
    pub game: Game,
    scratch: Game,
    back_keys: Vec<CenterId>,
    stakes: Vec<u8>,
    max_steps: u32,
    max_free_moves: u8,
    pub reward_mode: RewardMode,
    pub zero_previews: bool,
    pub auto_reset: bool,
    pub endless: bool,

    rng_state: u64,
    step_count: u32,
    free_moves_used: u8,
    target_cancels_this_turn: u8,
    visited_orders: Vec<u64>,
    pending_target: Option<PendingTarget>,
    blinds_cleared: u32,
}

impl SingleEnv {
    pub fn new(
        env_idx: usize,
        base_seed: u64,
        back_keys: Vec<CenterId>,
        stakes: Vec<u8>,
        max_steps: u32,
        max_free_moves: u8,
        reward_mode: RewardMode,
        zero_previews: bool,
        auto_reset: bool,
        endless: bool,
    ) -> Self {
        let mut rng_state = base_seed
            .wrapping_add((env_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA076_1D64_78BD_642F;
        let back = back_keys[env_idx % back_keys.len()];
        let stake = stakes[env_idx % stakes.len()];
        let seed = random_balatro_seed(&mut rng_state);
        let mut game = Game::new_run(&RunSpec {
            back,
            stake,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        let scratch = game.clone();
        // Public player_view includes the last hand's scoring trace. Record it beside the run;
        // the trace does not affect snapshots, masks, rewards, or state transitions.
        game.set_record_scoring(true);

        let mut env = SingleEnv {
            game,
            scratch,
            back_keys,
            stakes,
            max_steps,
            max_free_moves,
            reward_mode,
            zero_previews,
            auto_reset,
            endless,
            rng_state,
            step_count: 0,
            free_moves_used: 0,
            target_cancels_this_turn: 0,
            visited_orders: Vec::with_capacity(16),
            pending_target: None,
            blinds_cleared: 0,
        };
        env.clear_free_move_history();
        env
    }

    fn clear_free_move_history(&mut self) {
        self.free_moves_used = 0;
        self.target_cancels_this_turn = 0;
        self.visited_orders.clear();
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        self.visited_orders.push(order_hash(&j, &h));
    }

    fn record_current_order(&mut self) {
        let j = self.game.gs.areas.ids(AreaId::Jokers);
        let h = self.game.gs.areas.ids(AreaId::Hand);
        let hash = order_hash(&j, &h);
        if !self.visited_orders.contains(&hash) {
            self.visited_orders.push(hash);
        }
    }

    /// Reset to a freshly generated random seed (or explicit seed/back/stake).
    pub fn reset(
        &mut self,
        explicit_seed: Option<&str>,
        back_key: Option<&str>,
        stake: Option<u8>,
    ) {
        let back = back_key.and_then(center_by_key).unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.back_keys.len();
            self.back_keys[idx]
        });
        let st = stake.unwrap_or_else(|| {
            let idx = (splitmix64(&mut self.rng_state) as usize) % self.stakes.len();
            self.stakes[idx]
        });
        let seed = explicit_seed
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| random_balatro_seed(&mut self.rng_state));

        self.game = Game::new_run(&RunSpec {
            back,
            stake: st,
            seed,
            challenge: None,
        })
        .expect("valid RunSpec");
        self.game.set_record_scoring(true);
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        self.clear_free_move_history();
    }

    /// Serialize canonical JSON snapshot bytes for saved-state boss practice.
    pub fn snapshot_json(&self) -> String {
        self.game.snapshot().to_string()
    }

    /// Restore from canonical JSON snapshot, optionally resampling all hidden state (deck order + RNG).
    pub fn restore_snapshot(
        &mut self,
        json_str: &str,
        resample_seed: Option<u64>,
    ) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid snapshot json: {e}"))?;
        let mut restored =
            Game::from_snapshot(&val).map_err(|e| format!("snapshot load error: {e}"))?;
        if let Some(seed_u64) = resample_seed {
            resample_hidden_state(&mut restored, seed_u64);
        }
        self.game = restored;
        self.game.set_record_scoring(true);
        self.step_count = 0;
        self.pending_target = None;
        self.blinds_cleared = 0;
        self.clear_free_move_history();
        Ok(())
    }

    /// Resample hidden state in place (unseen deck order + RNG streams) without altering public state.
    pub fn resample_hidden(&mut self, seed_u64: u64) {
        resample_hidden_state(&mut self.game, seed_u64);
    }

    fn forced_card_index(&self) -> Option<usize> {
        self.game
            .gs
            .areas
            .hand()
            .iter()
            .position(|c| c.ability.forced_selection)
    }

    fn token_counts(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let gs = &self.game.gs;
        (
            gs.areas.hand().len(),
            gs.areas.jokers().len(),
            gs.areas.consumables().len(),
            gs.areas.shop_jokers().len(),
            gs.areas.shop_vouchers().len(),
            gs.areas.shop_booster().len(),
            gs.areas.pack_cards().len(),
        )
    }

    fn token_index_for_local(&self, area: AreaId, local_index: usize) -> Option<usize> {
        let (hand, jokers, consumables, shop, vouchers, boosters, _) = self.token_counts();
        let offset = match area {
            AreaId::Hand => 0,
            AreaId::Jokers => hand,
            AreaId::Consumables => hand + jokers,
            AreaId::ShopJokers => hand + jokers + consumables,
            AreaId::ShopVouchers => hand + jokers + consumables + shop,
            AreaId::ShopBooster => hand + jokers + consumables + shop + vouchers,
            AreaId::PackCards => hand + jokers + consumables + shop + vouchers + boosters,
            _ => return None,
        };
        let len = match area {
            AreaId::Hand => hand,
            AreaId::Jokers => jokers,
            AreaId::Consumables => consumables,
            AreaId::ShopJokers => shop,
            AreaId::ShopVouchers => vouchers,
            AreaId::ShopBooster => boosters,
            AreaId::PackCards => self.game.gs.areas.pack_cards().len(),
            _ => 0,
        };
        (local_index < len).then_some(offset + local_index)
    }

    fn local_index_for_token(&self, area: AreaId, token_index: usize) -> Option<usize> {
        let (hand, jokers, consumables, shop, vouchers, boosters, pack) = self.token_counts();
        let (offset, len) = match area {
            AreaId::Hand => (0, hand),
            AreaId::Jokers => (hand, jokers),
            AreaId::Consumables => (hand + jokers, consumables),
            AreaId::ShopJokers => (hand + jokers + consumables, shop),
            AreaId::ShopVouchers => (hand + jokers + consumables + shop, vouchers),
            AreaId::ShopBooster => (hand + jokers + consumables + shop + vouchers, boosters),
            AreaId::PackCards => (
                hand + jokers + consumables + shop + vouchers + boosters,
                pack,
            ),
            _ => return None,
        };
        (offset..offset + len)
            .contains(&token_index)
            .then_some(token_index - offset)
    }

    /// True if this step belongs to the slow macro (between-blind) SMDP chain.
    pub fn is_macro_step(&self) -> bool {
        self.game.gs.phase != Phase::SelectingHand
    }

    fn target_select_view(&self) -> TargetSelectView {
        match self.pending_target {
            Some(pt) => TargetSelectView {
                active: true,
                selected_mask: pt.selected_mask,
                min_cards: pt.min_cards,
                max_cards: pt.max_cards,
                source_center: Some(pt.center),
            },
            None => TargetSelectView::default(),
        }
    }

    /// Extract selected hand indices from a bitmask in ascending slot order.
    fn mask_to_indices(mask: [u64; 4]) -> Vec<usize> {
        let mut out = Vec::with_capacity(mask.iter().map(|word| word.count_ones() as usize).sum());
        for (word_idx, mut word) in mask.into_iter().enumerate() {
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                out.push(word_idx * 64 + bit);
                word &= word - 1;
            }
        }
        out
    }

    fn target_selected(mask: &[u64; 4], index: usize) -> bool {
        index < MAX_TOKENS && (mask[index / 64] & (1u64 << (index % 64))) != 0
    }

    fn target_selected_count(mask: &[u64; 4]) -> usize {
        mask.iter().map(|word| word.count_ones() as usize).sum()
    }

    fn set_target_selected(mask: &mut [u64; 4], index: usize) {
        mask[index / 64] |= 1u64 << (index % 64);
    }

    /// Build the exact legality mask over `ACTION_DIM` (`0` = illegal, `1` = legal).
    pub fn write_action_mask(&self, mask: &mut [u8]) {
        debug_assert_eq!(mask.len(), ACTION_DIM);
        mask.fill(0);

        let gs = &self.game.gs;
        if gs.phase == Phase::GameOver {
            return;
        }

        // Sub-phase: selecting 1..=max_cards hand targets for a chosen Tarot/Spectral.
        // Monotonic (add-only): once selected, a card is masked out so toggling cannot loop.
        if let Some(pt) = self.pending_target {
            let hand_len = gs.areas.hand().len();
            let cur_count = Self::target_selected_count(&pt.selected_mask);
            let mut any_select_legal = false;

            if cur_count < pt.max_cards {
                for i in 0..hand_len {
                    if Self::target_selected(&pt.selected_mask, i) {
                        continue;
                    }
                    // If adding card `i` hits max_cards, ensure the resulting target set is usable
                    // (e.g. prevents Aura from selecting an already-editioned dead-end card).
                    if cur_count + 1 == pt.max_cards {
                        let mut next_mask = pt.selected_mask;
                        Self::set_target_selected(&mut next_mask, i);
                        let next_sel = Self::mask_to_indices(next_mask);
                        if !self
                            .game
                            .usable_with(pt.card_sort_id, &next_sel, pt.check_use)
                        {
                            continue;
                        }
                    }
                    mask[entity_action_id(ENTITY_ACTION_TARGET_HAND, i)] = 1;
                    any_select_legal = true;
                }
            }

            if cur_count >= pt.min_cards && cur_count <= pt.max_cards {
                let sel = Self::mask_to_indices(pt.selected_mask);
                if self.game.usable_with(pt.card_sort_id, &sel, pt.check_use) {
                    mask[ACT_CONFIRM_TARGET] = 1;
                }
            }

            // Allow cancel only once per turn, or as an emergency fallback if no select or confirm is legal.
            let can_confirm = mask[ACT_CONFIRM_TARGET] != 0;
            if self.target_cancels_this_turn == 0 || (!can_confirm && !any_select_legal) {
                mask[ACT_CANCEL_TARGET] = 1;
            }
            return;
        }

        let can_free_move = self.free_moves_used < self.max_free_moves;
        let forced = self.forced_card_index();
        let forced_bit: u16 = match forced {
            Some(f) if f < HAND_WINDOW => 1u16 << f,
            _ => 0,
        };
        let forced_outside_window = forced.is_some_and(|f| f >= HAND_WINDOW);

        match gs.phase {
            Phase::BlindSelect => {
                mask[ACT_SELECT_BLIND] = 1;
                if matches!(
                    gs.blind_on_deck.unwrap_or(BlindSlot::Small),
                    BlindSlot::Small | BlindSlot::Big
                ) {
                    mask[ACT_SKIP_BLIND] = 1;
                }
                if self.game.boss_reroll_allowed() {
                    mask[ACT_REROLL_BOSS] = 1;
                }
            }
            Phase::SelectingHand => {
                let n_hand = gs.areas.hand().len();
                let n_win = n_hand.min(HAND_WINDOW);
                let subsets = &*SUBSETS;

                if n_win > 0 && !forced_outside_window {
                    let can_play = gs.current_round.hands_left > 0.0;
                    let can_discard = gs.current_round.discards_left > 0.0;
                    if can_play || can_discard {
                        for (s_idx, entry) in subsets.iter().enumerate() {
                            if usize::from(entry.max_idx) >= n_win {
                                continue;
                            }
                            if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
                                continue;
                            }
                            if can_play {
                                mask[ACT_PLAY_START + s_idx] = 1;
                            }
                            if can_discard {
                                mask[ACT_DISCARD_START + s_idx] = 1;
                            }
                        }
                    }
                }

                if can_free_move && n_hand > 1 {
                    if !self.would_revisit_hand_sort(HandSort::Desc) {
                        mask[ACT_SORT_HAND_RANK] = 1;
                    }
                    if !self.would_revisit_hand_sort(HandSort::SuitDesc) {
                        mask[ACT_SORT_HAND_SUIT] = 1;
                    }
                    self.mark_hand_swaps(mask);
                } else if forced_outside_window && n_hand > 1 {
                    // Always allow swapping a forced card > index 9 back into the 10-card window.
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::RoundEval => {
                mask[ACT_CASH_OUT] = 1;
            }
            Phase::Shop => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::BuyCard(i) => {
                            let token = self
                                .token_index_for_local(AreaId::ShopJokers, i)
                                .expect("legal shop card token");
                            mask[entity_action_id(ENTITY_ACTION_BUY_SHOP, token)] = 1;
                        }
                        Action::BuyAndUse { index: i, .. } => {
                            let token = self
                                .token_index_for_local(AreaId::ShopJokers, i)
                                .expect("legal buy-and-use token");
                            mask[entity_action_id(ENTITY_ACTION_BUY_AND_USE, token)] = 1;
                        }
                        Action::RedeemVoucher(i) => {
                            let token = self
                                .token_index_for_local(AreaId::ShopVouchers, i)
                                .expect("legal voucher token");
                            mask[entity_action_id(ENTITY_ACTION_REDEEM_VOUCHER, token)] = 1;
                        }
                        Action::OpenBooster(i) => {
                            let token = self
                                .token_index_for_local(AreaId::ShopBooster, i)
                                .expect("legal booster token");
                            mask[entity_action_id(ENTITY_ACTION_OPEN_BOOSTER, token)] = 1;
                        }
                        Action::Reroll => mask[ACT_REROLL_SHOP] = 1,
                        Action::NextRound => mask[ACT_NEXT_ROUND] = 1,
                        _ => {}
                    }
                }
            }
            Phase::PackOpening => {
                for act in self.game.legal_actions() {
                    match act {
                        Action::PickPackCard { index: i, .. } => {
                            let token = self
                                .token_index_for_local(AreaId::PackCards, i)
                                .expect("legal pack token");
                            mask[entity_action_id(ENTITY_ACTION_PICK_PACK, token)] = 1;
                        }
                        Action::SkipPack => mask[ACT_SKIP_PACK] = 1,
                        _ => {}
                    }
                }
                if can_free_move && gs.areas.hand().len() > 1 {
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::GameOver => {}
        }

        // Anytime actions: Sell Jokers, Sell Consumables, Use Consumables, Swap Jokers.
        for (i, j) in gs.areas.jokers().iter().enumerate() {
            if jackdaw_core::legal::can_sell(j, AreaId::Jokers) {
                let token = self
                    .token_index_for_local(AreaId::Jokers, i)
                    .expect("legal Joker token");
                mask[entity_action_id(ENTITY_ACTION_SELL_JOKER, token)] = 1;
            }
        }
        for (i, c) in gs.areas.consumables().iter().enumerate() {
            let token = self
                .token_index_for_local(AreaId::Consumables, i)
                .expect("legal consumable token");
            if jackdaw_core::legal::can_sell(c, AreaId::Consumables) {
                mask[entity_action_id(ENTITY_ACTION_SELL_CONSUMABLE, token)] = 1;
            }
            if self.game.consumable_usable(c.sort_id, true) {
                mask[entity_action_id(ENTITY_ACTION_USE_CONSUMABLE, token)] = 1;
            }
        }
        if can_free_move {
            self.mark_joker_swaps(mask);
        }
    }

    fn mark_joker_swaps(&self, mask: &mut [u8]) {
        let jokers = self.game.gs.areas.jokers();
        let n = jokers.len();
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            if jokers[i].pinned || jokers[i + 1].pinned {
                continue;
            }
            let mut next_j = j_ids.clone();
            next_j.swap(i, i + 1);
            let h = order_hash(&next_j, &h_ids);
            if !self.visited_orders.contains(&h) {
                let token = self
                    .token_index_for_local(AreaId::Jokers, i)
                    .expect("legal Joker swap token");
                mask[entity_action_id(ENTITY_ACTION_SWAP_JOKER_RIGHT, token)] = 1;
            }
        }
    }

    fn mark_hand_swaps(&self, mask: &mut [u8]) {
        let hand = self.game.gs.areas.hand();
        let n = hand.len();
        if n <= 1 {
            return;
        }
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h_ids = self.game.gs.areas.ids(AreaId::Hand);
        for i in 0..n - 1 {
            let mut next_h = h_ids.clone();
            next_h.swap(i, i + 1);
            let h = order_hash(&j_ids, &next_h);
            if !self.visited_orders.contains(&h) {
                mask[entity_action_id(ENTITY_ACTION_SWAP_HAND_RIGHT, i)] = 1;
            }
        }
    }

    fn would_revisit_hand_sort(&self, mode: HandSort) -> bool {
        let hand = self.game.gs.areas.hand();
        let mut keyed: Vec<(f64, u32)> = hand
            .iter()
            .map(|c| (c.get_nominal(mode == HandSort::SuitDesc), c.sort_id))
            .collect();
        // Descending nominal sort matching CardArea:sort.
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sorted_ids: Vec<u32> = keyed.into_iter().map(|(_, id)| id).collect();
        let j_ids = self.game.gs.areas.ids(AreaId::Jokers);
        let h = order_hash(&j_ids, &sorted_ids);
        self.visited_orders.contains(&h)
    }

    /// Encode full observation + play previews + action mask into caller buffers.
    pub fn write_state(
        &mut self,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) {
        let tview = self.target_select_view();
        encode_obs(
            &self.game,
            tview,
            self.free_moves_used,
            self.max_free_moves,
            obs_out,
        );
        let forced = self.forced_card_index();
        let skip_previews = self.zero_previews || self.pending_target.is_some();
        compute_play_previews(
            &self.game,
            &mut self.scratch,
            forced,
            skip_previews,
            previews_out,
        );
        self.write_action_mask(mask_out);
    }

    /// Enter `TargetSelect` if the consumable requires hand card targets, else return `None`.
    fn maybe_start_target_select(
        &mut self,
        kind: PendingKind,
        card_sort_id: u32,
        center: CenterId,
        check_use: bool,
    ) -> bool {
        let Some(min_cards) = self.game.selection_size(card_sort_id) else {
            return false;
        };
        let max_cards = if center.get().name == "Aura" {
            1
        } else {
            center
                .get()
                .config_num("max_highlighted")
                .map_or(min_cards, |v| v as usize)
        };
        let mut selected_mask = [0u64; 4];
        if let Some(forced) = self.forced_card_index()
            && forced < MAX_TOKENS
        {
            Self::set_target_selected(&mut selected_mask, forced);
        }
        self.pending_target = Some(PendingTarget {
            kind,
            card_sort_id,
            center,
            check_use,
            min_cards,
            max_cards: max_cards.max(min_cards),
            selected_mask,
        });
        true
    }

    /// Execute one discrete action ID in `0..ACTION_DIM`.
    pub fn step(
        &mut self,
        action_id: usize,
        obs_out: &mut ObsOut<'_>,
        previews_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> StepResult {
        self.step_count = self.step_count.saturating_add(1);
        let phase_before = self.game.gs.phase;
        let ante_before = self.game.gs.round_resets.ante;
        let chips_before = self.game.gs.chips;
        let target_before = self.game.gs.blind.as_ref().map_or(0.0, |blind| blind.chips);
        let was_boss = self.game.gs.blind.as_ref().is_some_and(|b| b.boss);
        let mut is_free_move = false;
        let mut refused = false;

        if let Some(mut pt) = self.pending_target {
            if (ACT_TARGET_CARD_START..ACT_TARGET_CARD_START + MAX_TOKENS).contains(&action_id) {
                let idx = action_id - ACT_TARGET_CARD_START;
                let hand_len = self.game.gs.areas.hand().len();
                if idx < hand_len
                    && !Self::target_selected(&pt.selected_mask, idx)
                    && Self::target_selected_count(&pt.selected_mask) < pt.max_cards
                {
                    Self::set_target_selected(&mut pt.selected_mask, idx);
                    self.pending_target = Some(pt);
                } else {
                    refused = true;
                }
            } else if action_id == ACT_CONFIRM_TARGET {
                let targets = Some(Self::mask_to_indices(pt.selected_mask));
                self.pending_target = None;
                let act = match pt.kind {
                    PendingKind::UseConsumable(index) => Action::UseConsumable { index, targets },
                    PendingKind::BuyAndUse(index) => Action::BuyAndUse { index, targets },
                    PendingKind::PickPackCard(index) => Action::PickPackCard { index, targets },
                };
                if self.game.step(&act).is_err() {
                    refused = true;
                }
            } else if action_id == ACT_CANCEL_TARGET {
                self.pending_target = None;
                self.target_cancels_this_turn = self.target_cancels_this_turn.saturating_add(1);
                is_free_move = true;
            } else {
                refused = true;
            }
        } else {
            let core_action: Option<Action> = if action_id < ACT_DISCARD_START {
                let entry = SUBSETS[action_id - ACT_PLAY_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::PlayHand(cards))
            } else if action_id < ACT_META_START {
                let entry = SUBSETS[action_id - ACT_DISCARD_START];
                let cards: Vec<usize> = entry.cards[..usize::from(entry.len)]
                    .iter()
                    .map(|&c| usize::from(c))
                    .collect();
                Some(Action::Discard(cards))
            } else if action_id == ACT_SELECT_BLIND {
                Some(Action::SelectBlind)
            } else if action_id == ACT_SKIP_BLIND {
                Some(Action::SkipBlind)
            } else if action_id == ACT_REROLL_BOSS {
                Some(Action::RerollBoss)
            } else if action_id == ACT_CASH_OUT {
                Some(Action::CashOut)
            } else if action_id == ACT_REROLL_SHOP {
                Some(Action::Reroll)
            } else if action_id == ACT_NEXT_ROUND {
                Some(Action::NextRound)
            } else if action_id == ACT_SKIP_PACK {
                Some(Action::SkipPack)
            } else if action_id == ACT_SORT_HAND_RANK {
                is_free_move = true;
                Some(Action::SortHand(HandSort::Desc))
            } else if action_id == ACT_SORT_HAND_SUIT {
                is_free_move = true;
                Some(Action::SortHand(HandSort::SuitDesc))
            } else if (ACT_ENTITY_ACTION_START..ACT_ENTITY_ACTION_END).contains(&action_id) {
                let offset = action_id - ACT_ENTITY_ACTION_START;
                let entity_action = offset / MAX_TOKENS;
                let token_index = offset % MAX_TOKENS;
                match entity_action {
                    ENTITY_ACTION_BUY_SHOP => self
                        .local_index_for_token(AreaId::ShopJokers, token_index)
                        .map(Action::BuyCard),
                    ENTITY_ACTION_BUY_AND_USE => {
                        if let Some(idx) =
                            self.local_index_for_token(AreaId::ShopJokers, token_index)
                        {
                            self.game
                                .gs
                                .areas
                                .shop_jokers()
                                .get(idx)
                                .copied()
                                .and_then(|c| {
                                    if self.maybe_start_target_select(
                                        PendingKind::BuyAndUse(idx),
                                        c.sort_id,
                                        c.center,
                                        false,
                                    ) {
                                        None
                                    } else {
                                        Some(Action::BuyAndUse {
                                            index: idx,
                                            targets: None,
                                        })
                                    }
                                })
                        } else {
                            refused = true;
                            None
                        }
                    }
                    ENTITY_ACTION_REDEEM_VOUCHER => self
                        .local_index_for_token(AreaId::ShopVouchers, token_index)
                        .map(Action::RedeemVoucher),
                    ENTITY_ACTION_OPEN_BOOSTER => self
                        .local_index_for_token(AreaId::ShopBooster, token_index)
                        .map(Action::OpenBooster),
                    ENTITY_ACTION_PICK_PACK => {
                        if let Some(idx) =
                            self.local_index_for_token(AreaId::PackCards, token_index)
                        {
                            self.game
                                .gs
                                .areas
                                .pack_cards()
                                .get(idx)
                                .copied()
                                .and_then(|c| {
                                    if c.center().consumeable
                                        && self.maybe_start_target_select(
                                            PendingKind::PickPackCard(idx),
                                            c.sort_id,
                                            c.center,
                                            true,
                                        )
                                    {
                                        None
                                    } else {
                                        Some(Action::PickPackCard {
                                            index: idx,
                                            targets: None,
                                        })
                                    }
                                })
                        } else {
                            refused = true;
                            None
                        }
                    }
                    ENTITY_ACTION_SELL_JOKER => self
                        .local_index_for_token(AreaId::Jokers, token_index)
                        .map(|index| Action::SellCard {
                            area: AreaId::Jokers,
                            index,
                        }),
                    ENTITY_ACTION_SELL_CONSUMABLE => self
                        .local_index_for_token(AreaId::Consumables, token_index)
                        .map(|index| Action::SellCard {
                            area: AreaId::Consumables,
                            index,
                        }),
                    ENTITY_ACTION_USE_CONSUMABLE => {
                        if let Some(idx) =
                            self.local_index_for_token(AreaId::Consumables, token_index)
                        {
                            self.game
                                .gs
                                .areas
                                .consumables()
                                .get(idx)
                                .copied()
                                .and_then(|c| {
                                    if self.maybe_start_target_select(
                                        PendingKind::UseConsumable(idx),
                                        c.sort_id,
                                        c.center,
                                        true,
                                    ) {
                                        None
                                    } else {
                                        Some(Action::UseConsumable {
                                            index: idx,
                                            targets: None,
                                        })
                                    }
                                })
                        } else {
                            refused = true;
                            None
                        }
                    }
                    ENTITY_ACTION_TARGET_HAND => {
                        refused = true;
                        None
                    }
                    ENTITY_ACTION_SWAP_JOKER_RIGHT => {
                        if let Some(idx) = self.local_index_for_token(AreaId::Jokers, token_index) {
                            is_free_move = true;
                            Some(Action::SwapJokersRight(idx))
                        } else {
                            refused = true;
                            None
                        }
                    }
                    ENTITY_ACTION_SWAP_HAND_RIGHT => {
                        if let Some(idx) = self.local_index_for_token(AreaId::Hand, token_index) {
                            is_free_move = true;
                            Some(Action::SwapHandRight(idx))
                        } else {
                            refused = true;
                            None
                        }
                    }
                    _ => {
                        refused = true;
                        None
                    }
                }
            } else {
                refused = true;
                None
            };

            if let Some(act) = core_action
                && self.game.step(&act).is_err()
            {
                refused = true;
            }
        }

        if is_free_move {
            self.free_moves_used = self.free_moves_used.saturating_add(1);
            self.record_current_order();
        } else if self.pending_target.is_none() {
            self.clear_free_move_history();
        }

        // Compute outcome-aligned reward.
        let won = resolved_run_won(&self.game);
        let terminated = if self.endless {
            self.game.gs.phase == Phase::GameOver
        } else {
            won || self.game.gs.phase == Phase::GameOver
        };
        let blind_cleared = phase_before == Phase::SelectingHand
            && (self.game.gs.phase == Phase::RoundEval || (!self.endless && won));
        if blind_cleared {
            self.blinds_cleared = self.blinds_cleared.saturating_add(1);
        }

        let mut reward = 0.0f32;
        match self.reward_mode {
            RewardMode::Milestone => {
                if is_free_move {
                    reward -= 0.001;
                }
                if blind_cleared {
                    reward += 0.10;
                    if was_boss {
                        reward += 0.15;
                    }
                }
                if won {
                    reward += 4.0;
                } else if terminated {
                    let target = self
                        .game
                        .gs
                        .blind
                        .as_ref()
                        .map_or(1.0, |b| b.chips.max(1.0));
                    let progress = (self.game.gs.chips / target).clamp(0.0, 0.99) as f32;
                    reward += 0.02 * progress;
                }
            }
            RewardMode::WinOnly => {
                if won {
                    reward += 1.0;
                }
            }
            RewardMode::Endless => {
                if is_free_move {
                    reward -= 0.001;
                }
                if phase_before == Phase::SelectingHand {
                    reward += endless_score_progress_reward(
                        ante_before,
                        was_boss,
                        target_before,
                        chips_before,
                        self.game.gs.chips,
                    );
                }
                if blind_cleared {
                    reward += endless_blind_reward(ante_before, was_boss);
                }
                // Endless runs ultimately end in GameOver, including after the Ante-8 win. Pay
                // the same terminal failure cost either way; persistent `won` only identifies
                // that the Ante-8 milestone was previously cleared.
                if terminated {
                    reward -= 0.10;
                }
            }
        }

        let truncated = !terminated && (refused || self.step_count >= self.max_steps);
        let ep_ante = self.game.gs.round_resets.ante as f32;
        let ep_rounds = self.blinds_cleared as f32;
        let ep_score = self.game.gs.chips.max(0.0) as f32;

        if (terminated || truncated) && self.auto_reset {
            self.reset(None, None, None);
        }

        self.write_state(obs_out, previews_out, mask_out);

        StepResult {
            reward,
            terminated,
            truncated,
            ep_won: won,
            ep_ante,
            ep_rounds,
            ep_score,
        }
    }
}

/// Resample all hidden state (unseen draw-pile order + PRNG seed/streams) without changing any public state.
///
/// Guarantees: `encode_obs(before) == encode_obs(after)` byte-for-byte
pub fn resample_hidden_state(game: &mut Game, seed_u64: u64) {
    let mut rng_state = seed_u64 ^ 0xD1B5_4A32_D192_ED03;

    // 1) Shuffle the unseen draw pile via Fisher-Yates permutation on AreaId::Deck.
    let n = game.gs.areas.deck().len();
    if n > 1 {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (splitmix64(&mut rng_state) as usize) % (i + 1);
            order.swap(i, j);
        }
        game.gs.areas.reorder(AreaId::Deck, &order);
    }

    // 2) Replace the PRNG with a fresh seed (keeping roll_bound untouched).
    let old_bound = game.roll_bound();
    let fresh_seed = random_balatro_seed(&mut rng_state);
    game.gs.rng = Rng::new(&fresh_seed);
    game.set_roll_bound(old_bound);
}

#[cfg(test)]
mod tests {
    use super::{endless_blind_reward, endless_score_progress_reward};

    #[test]
    fn endless_rewards_increase_with_ante_depth() {
        let early = endless_blind_reward(1.0, false);
        let late = endless_blind_reward(9.0, false);
        let deep = endless_blind_reward(25.0, false);
        assert!(early < late && late < deep);
    }

    #[test]
    fn endless_boss_has_no_ante_eight_landmark() {
        let small = endless_blind_reward(8.0, false);
        let boss = endless_blind_reward(8.0, true);
        assert!((boss - 1.5 * small).abs() < 1.0e-6);
        assert!((boss - 1.5 * 0.08 * 8.0_f32.sqrt()).abs() < 1.0e-6);
    }

    #[test]
    fn endless_score_progress_is_dense_bounded_and_nonnegative() {
        let half = endless_score_progress_reward(8.0, false, 100.0, 0.0, 50.0);
        assert!(half > 0.0);
        assert!((half - 0.25 * endless_blind_reward(8.0, false) * 0.5_f32.sqrt()).abs() < 1.0e-6);
        assert_eq!(
            endless_score_progress_reward(8.0, false, 100.0, 50.0, 20.0),
            0.0
        );
        assert_eq!(
            endless_score_progress_reward(8.0, false, f64::NAN, 0.0, 50.0),
            0.0
        );
    }

    #[test]
    fn endless_score_progress_is_capped_at_one_quarter_clear_reward() {
        let clear = endless_score_progress_reward(12.0, true, 300.0, 0.0, 400.0);
        let cap = 0.25 * endless_blind_reward(12.0, true);
        assert!((clear - cap).abs() < 1.0e-6);
    }
}
