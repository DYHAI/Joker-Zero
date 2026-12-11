//! PyO3 native extension `prnt._fast`:
//! Zero-copy parallel Rust vectorized Balatro environment for AlphaDefect-style RL.

// PyO3 entry points and the per-card encoder take many buffers/fields by design.
#![allow(clippy::too_many_arguments)]

mod constants;
mod env;
mod obs;
mod preview;

use jackdaw_data::{CENTERS, center_by_key};
#[cfg(not(target_os = "macos"))]
use mimalloc::MiMalloc;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::{
    ACT_BUY_AND_USE_START, ACT_BUY_SHOP_START, ACT_CANCEL_TARGET, ACT_CASH_OUT, ACT_CONFIRM_TARGET,
    ACT_DISCARD_START, ACT_META_START, ACT_NEXT_ROUND, ACT_OPEN_BOOSTER_START, ACT_PICK_PACK_START,
    ACT_PLAY_START, ACT_REDEEM_VOUCHER_START, ACT_REROLL_BOSS, ACT_REROLL_SHOP, ACT_SELECT_BLIND,
    ACT_SELL_CONSUMABLE_START, ACT_SELL_JOKER_START, ACT_SKIP_BLIND, ACT_SKIP_PACK,
    ACT_SORT_HAND_RANK, ACT_SORT_HAND_SUIT, ACT_SWAP_HAND_RIGHT_START, ACT_SWAP_JOKER_RIGHT_START,
    ACT_TARGET_CARD_START, ACT_USE_CONSUMABLE_START, ACTION_DIM, BLIND_SELECT_FEATURE_START,
    CARD_FEATURE_NAMES, CARD_FEATURE_PERISHABLE, CARD_FEATURE_PERISHABLE_TALLY,
    CARD_FEATURE_PLAYED_THIS_ANTE, CARD_FEATURE_TO_DO_HAND, CONSUMABLE_USAGE_FEATURE_START,
    CONTENT_ROWS, CONTENT_TABLE, D_CONTENT, D_DECK_FEATURE, D_GLOBAL, D_PREVIEW, D_TOKEN,
    DECK_FEATURE_NAMES, DECK_FEATURE_START, ENTITY_ACTION_BUY_AND_USE, ENTITY_ACTION_BUY_SHOP,
    ENTITY_ACTION_OPEN_BOOSTER, ENTITY_ACTION_PICK_PACK, ENTITY_ACTION_REDEEM_VOUCHER,
    ENTITY_ACTION_SELL_CONSUMABLE, ENTITY_ACTION_SELL_JOKER, ENTITY_ACTION_SWAP_HAND_RIGHT,
    ENTITY_ACTION_SWAP_JOKER_RIGHT, ENTITY_ACTION_TARGET_HAND, ENTITY_ACTION_USE_CONSUMABLE,
    GLOBAL_CONTEXT_FEATURE_NAMES, GLOBAL_CORE_FEATURES, HAND_VISIBILITY_FEATURE_START, HAND_WINDOW,
    HELD_TAG_FEATURE_START, KIND_BOOSTER, KIND_CONSUMABLE, KIND_HAND, KIND_JOKER, KIND_PACK_CARD,
    KIND_PAD, KIND_SHOP_CARD, KIND_VOUCHER, LAST_PLAY_SUMMARY_FEATURE_START, MAX_BOOSTER_TOKENS,
    MAX_CONSUMABLE_TOKENS, MAX_ENTITY_TOKENS, MAX_HAND_TOKENS, MAX_JOKER_TOKENS, MAX_PACK_TOKENS,
    MAX_SHOP_CARD_TOKENS, MAX_TOKENS, MAX_VOUCHER_TOKENS, NUM_BASE_CARDS, NUM_BLINDS, NUM_CENTERS,
    NUM_CHALLENGES, NUM_DECK_TOKENS, NUM_ENTITY_ACTION_TYPES, NUM_HELD_TAG_FEATURES, NUM_SUBSETS,
    NUM_TAGS, PLAYER_VIEW_AUDIT_FEATURE_START, SUBSETS, TOK_BOOSTER_START, TOK_CONSUMABLE_START,
    TOK_HAND_START, TOK_JOKER_START, TOK_PACK_START, TOK_SHOP_CARD_START, TOK_VOUCHER_START,
};
use crate::env::{RewardMode, SingleEnv};
use crate::obs::ObsOut;

#[global_allocator]
#[cfg(not(target_os = "macos"))]
static GLOBAL: MiMalloc = MiMalloc;

/// Validate a contiguous 1D/ND writable PyBuffer and return its raw mutable slice.
/// SAFETY: Caller must guarantee no aliasing buffers and that `buf` stays alive across the call.
unsafe fn buf_as_mut_slice<'a, T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    expected_len: usize,
    name: &str,
) -> PyResult<&'a mut [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    if buf.readonly() {
        return Err(PyValueError::new_err(format!("{name} must be writable")));
    }
    if buf.item_count() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} expected {expected_len} elements, got {}",
            buf.item_count()
        )));
    }
    let ptr = buf.buf_ptr() as *mut T;
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, expected_len) })
}

unsafe fn buf_as_slice<'a, T: pyo3::buffer::Element>(
    buf: &PyBuffer<T>,
    expected_len: usize,
    name: &str,
) -> PyResult<&'a [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    if buf.item_count() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} expected {expected_len} elements, got {}",
            buf.item_count()
        )));
    }
    let ptr = buf.buf_ptr() as *const T;
    Ok(unsafe { std::slice::from_raw_parts(ptr, expected_len) })
}

/// Raw sendable wrapper for writing disjoint per-env slices across Rayon threads.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut T {
        unsafe { self.0.add(offset) }
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    unsafe fn add(self, offset: usize) -> *const T {
        unsafe { self.0.add(offset) }
    }
}

#[pyclass]
pub struct FastVecEnv {
    envs: Vec<SingleEnv>,
    pool: rayon::ThreadPool,
    num_envs: usize,
    num_threads: usize,
}

#[pymethods]
impl FastVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        *,
        back_keys = None,
        stakes = None,
        seed = 0,
        num_threads = 4,
        max_steps = 2500,
        max_free_moves = 6,
        reward_mode = "milestone",
        zero_previews = false,
        auto_reset = true,
        endless = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        back_keys: Option<Vec<String>>,
        stakes: Option<Vec<u8>>,
        seed: u64,
        num_threads: usize,
        max_steps: u32,
        max_free_moves: u8,
        reward_mode: &str,
        zero_previews: bool,
        auto_reset: bool,
        endless: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let backs: Vec<jackdaw_data::CenterId> = match back_keys {
            Some(keys) if !keys.is_empty() => keys
                .iter()
                .map(|k| {
                    center_by_key(k)
                        .ok_or_else(|| PyValueError::new_err(format!("unknown back key {k:?}")))
                })
                .collect::<PyResult<Vec<_>>>()?,
            _ => vec![center_by_key("b_red").expect("b_red")],
        };
        let stakes = match stakes {
            Some(s) if !s.is_empty() => s,
            _ => vec![1],
        };
        let rmode = match reward_mode {
            "milestone" => RewardMode::Milestone,
            "win_only" => RewardMode::WinOnly,
            "endless" => RewardMode::Endless,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown reward_mode {other:?} (expected 'milestone', 'win_only', or 'endless')"
                )));
            }
        };
        let threads = num_threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("balatro-fast-{i}"))
            .build()
            .map_err(|e| PyValueError::new_err(format!("thread pool init failed: {e}")))?;

        let envs = pool.install(|| {
            (0..num_envs)
                .into_par_iter()
                .map(|i| {
                    SingleEnv::new(
                        i,
                        seed,
                        backs.clone(),
                        stakes.clone(),
                        max_steps,
                        max_free_moves,
                        rmode,
                        zero_previews,
                        auto_reset,
                        endless,
                    )
                })
                .collect()
        });

        Ok(FastVecEnv {
            envs,
            pool,
            num_envs,
            num_threads: threads,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Toggle score previews on/off (for exact A/B ablations on the same model).
    fn set_zero_previews(&mut self, zero: bool) {
        for e in &mut self.envs {
            e.zero_previews = zero;
        }
    }

    /// Switch reward mode live (`"milestone"`, `"win_only"`, or `"endless"`).
    fn set_reward_mode(&mut self, mode: &str) -> PyResult<()> {
        let rmode = match mode {
            "milestone" => RewardMode::Milestone,
            "win_only" => RewardMode::WinOnly,
            "endless" => RewardMode::Endless,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown reward_mode {other:?}"
                )));
            }
        };
        for e in &mut self.envs {
            e.reward_mode = rmode;
        }
        Ok(())
    }

    /// Reset all envs with optional per-env seeds, decks, and stakes, then write observations
    /// directly into caller-allocated NumPy buffers with the GIL released.
    #[pyo3(signature = (
        global_buf,
        tok_valid_buf,
        tok_kind_buf,
        tok_center_buf,
        tok_slot_buf,
        tok_feats_buf,
        previews_buf,
        mask_buf,
        is_macro_buf,
        seeds = None,
        backs = None,
        stakes = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn reset_into(
        &mut self,
        py: Python<'_>,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
        is_macro_buf: PyBuffer<u8>,
        seeds: Option<Vec<String>>,
        backs: Option<Vec<String>>,
        stakes: Option<Vec<u8>>,
    ) -> PyResult<()> {
        let n = self.num_envs;
        if let Some(ref s) = seeds
            && s.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "seeds length {} != num_envs {n}",
                s.len()
            )));
        }
        if let Some(ref b) = backs {
            if b.len() != n {
                return Err(PyValueError::new_err(format!(
                    "backs length {} != num_envs {n}",
                    b.len()
                )));
            }
            for key in b {
                if center_by_key(key).is_none() {
                    return Err(PyValueError::new_err(format!("unknown back key {key:?}")));
                }
            }
        }
        if let Some(ref s) = stakes
            && s.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "stakes length {} != num_envs {n}",
                s.len()
            )));
        }

        // Validate all buffers while holding the GIL.
        let p_global =
            SendPtr(unsafe { buf_as_mut_slice(&global_buf, n * D_GLOBAL, "global") }?.as_mut_ptr());
        let p_valid = SendPtr(
            unsafe { buf_as_mut_slice(&tok_valid_buf, n * MAX_TOKENS, "tok_valid") }?.as_mut_ptr(),
        );
        let p_kind = SendPtr(
            unsafe { buf_as_mut_slice(&tok_kind_buf, n * MAX_TOKENS, "tok_kind") }?.as_mut_ptr(),
        );
        let p_center = SendPtr(
            unsafe { buf_as_mut_slice(&tok_center_buf, n * MAX_TOKENS, "tok_center") }?
                .as_mut_ptr(),
        );
        let p_slot = SendPtr(
            unsafe { buf_as_mut_slice(&tok_slot_buf, n * MAX_TOKENS, "tok_slot") }?.as_mut_ptr(),
        );
        let p_feats = SendPtr(
            unsafe { buf_as_mut_slice(&tok_feats_buf, n * MAX_TOKENS * D_TOKEN, "tok_feats") }?
                .as_mut_ptr(),
        );
        let p_prev = SendPtr(
            unsafe { buf_as_mut_slice(&previews_buf, n * NUM_SUBSETS * D_PREVIEW, "previews") }?
                .as_mut_ptr(),
        );
        let p_mask = SendPtr(
            unsafe { buf_as_mut_slice(&mask_buf, n * ACTION_DIM, "action_mask") }?.as_mut_ptr(),
        );
        let p_macro =
            SendPtr(unsafe { buf_as_mut_slice(&is_macro_buf, n, "is_macro") }?.as_mut_ptr());

        py.allow_threads(|| {
            let seeds_ref = seeds.as_deref();
            let backs_ref = backs.as_deref();
            let stakes_ref = stakes.as_deref();
            self.pool.install(|| {
                self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                    let s = seeds_ref.map(|v| v[i].as_str());
                    let b = backs_ref.map(|v| v[i].as_str());
                    let st = stakes_ref.map(|v| v[i]);
                    env.reset(s, b, st);
                    // SAFETY: each worker i writes strictly to its own disjoint row i.
                    unsafe {
                        let mut obs_out = ObsOut {
                            global: std::slice::from_raw_parts_mut(
                                p_global.add(i * D_GLOBAL),
                                D_GLOBAL,
                            ),
                            tok_valid: std::slice::from_raw_parts_mut(
                                p_valid.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_kind: std::slice::from_raw_parts_mut(
                                p_kind.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_center: std::slice::from_raw_parts_mut(
                                p_center.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_slot: std::slice::from_raw_parts_mut(
                                p_slot.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_feats: std::slice::from_raw_parts_mut(
                                p_feats.add(i * MAX_TOKENS * D_TOKEN),
                                MAX_TOKENS * D_TOKEN,
                            ),
                        };
                        let prev = std::slice::from_raw_parts_mut(
                            p_prev.add(i * NUM_SUBSETS * D_PREVIEW),
                            NUM_SUBSETS * D_PREVIEW,
                        );
                        let mask =
                            std::slice::from_raw_parts_mut(p_mask.add(i * ACTION_DIM), ACTION_DIM);
                        env.write_state(&mut obs_out, prev, mask);
                        *p_macro.add(i) = u8::from(env.is_macro_step());
                    }
                });
            });
        });
        Ok(())
    }

    /// Step all envs in parallel and write next observations, masks, rewards, dones, and episode
    /// metrics straight into caller-allocated NumPy buffers with the GIL released.
    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        py: Python<'_>,
        actions_buf: PyBuffer<i64>,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
        is_macro_buf: PyBuffer<u8>,
        rewards_buf: PyBuffer<f32>,
        terminated_buf: PyBuffer<u8>,
        truncated_buf: PyBuffer<u8>,
        ep_won_buf: PyBuffer<u8>,
        ep_ante_buf: PyBuffer<f32>,
        ep_rounds_buf: PyBuffer<f32>,
        ep_score_buf: PyBuffer<f32>,
    ) -> PyResult<()> {
        let n = self.num_envs;

        let p_acts = SendConstPtr(unsafe { buf_as_slice(&actions_buf, n, "actions") }?.as_ptr());
        let p_global =
            SendPtr(unsafe { buf_as_mut_slice(&global_buf, n * D_GLOBAL, "global") }?.as_mut_ptr());
        let p_valid = SendPtr(
            unsafe { buf_as_mut_slice(&tok_valid_buf, n * MAX_TOKENS, "tok_valid") }?.as_mut_ptr(),
        );
        let p_kind = SendPtr(
            unsafe { buf_as_mut_slice(&tok_kind_buf, n * MAX_TOKENS, "tok_kind") }?.as_mut_ptr(),
        );
        let p_center = SendPtr(
            unsafe { buf_as_mut_slice(&tok_center_buf, n * MAX_TOKENS, "tok_center") }?
                .as_mut_ptr(),
        );
        let p_slot = SendPtr(
            unsafe { buf_as_mut_slice(&tok_slot_buf, n * MAX_TOKENS, "tok_slot") }?.as_mut_ptr(),
        );
        let p_feats = SendPtr(
            unsafe { buf_as_mut_slice(&tok_feats_buf, n * MAX_TOKENS * D_TOKEN, "tok_feats") }?
                .as_mut_ptr(),
        );
        let p_prev = SendPtr(
            unsafe { buf_as_mut_slice(&previews_buf, n * NUM_SUBSETS * D_PREVIEW, "previews") }?
                .as_mut_ptr(),
        );
        let p_mask = SendPtr(
            unsafe { buf_as_mut_slice(&mask_buf, n * ACTION_DIM, "action_mask") }?.as_mut_ptr(),
        );
        let p_macro =
            SendPtr(unsafe { buf_as_mut_slice(&is_macro_buf, n, "is_macro") }?.as_mut_ptr());
        let p_rew = SendPtr(unsafe { buf_as_mut_slice(&rewards_buf, n, "rewards") }?.as_mut_ptr());
        let p_term =
            SendPtr(unsafe { buf_as_mut_slice(&terminated_buf, n, "terminated") }?.as_mut_ptr());
        let p_trunc =
            SendPtr(unsafe { buf_as_mut_slice(&truncated_buf, n, "truncated") }?.as_mut_ptr());
        let p_won = SendPtr(unsafe { buf_as_mut_slice(&ep_won_buf, n, "ep_won") }?.as_mut_ptr());
        let p_ante = SendPtr(unsafe { buf_as_mut_slice(&ep_ante_buf, n, "ep_ante") }?.as_mut_ptr());
        let p_rounds =
            SendPtr(unsafe { buf_as_mut_slice(&ep_rounds_buf, n, "ep_rounds") }?.as_mut_ptr());
        let p_score =
            SendPtr(unsafe { buf_as_mut_slice(&ep_score_buf, n, "ep_score") }?.as_mut_ptr());

        py.allow_threads(|| {
            self.pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, env)| unsafe {
                        let act = *p_acts.add(i);
                        let act_usize = if act >= 0 { act as usize } else { ACTION_DIM };
                        let mut obs_out = ObsOut {
                            global: std::slice::from_raw_parts_mut(
                                p_global.add(i * D_GLOBAL),
                                D_GLOBAL,
                            ),
                            tok_valid: std::slice::from_raw_parts_mut(
                                p_valid.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_kind: std::slice::from_raw_parts_mut(
                                p_kind.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_center: std::slice::from_raw_parts_mut(
                                p_center.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_slot: std::slice::from_raw_parts_mut(
                                p_slot.add(i * MAX_TOKENS),
                                MAX_TOKENS,
                            ),
                            tok_feats: std::slice::from_raw_parts_mut(
                                p_feats.add(i * MAX_TOKENS * D_TOKEN),
                                MAX_TOKENS * D_TOKEN,
                            ),
                        };
                        let prev = std::slice::from_raw_parts_mut(
                            p_prev.add(i * NUM_SUBSETS * D_PREVIEW),
                            NUM_SUBSETS * D_PREVIEW,
                        );
                        let mask =
                            std::slice::from_raw_parts_mut(p_mask.add(i * ACTION_DIM), ACTION_DIM);

                        let res = env.step(act_usize, &mut obs_out, prev, mask);
                        *p_macro.add(i) = u8::from(env.is_macro_step());
                        *p_rew.add(i) = res.reward;
                        *p_term.add(i) = u8::from(res.terminated);
                        *p_trunc.add(i) = u8::from(res.truncated);
                        *p_won.add(i) = u8::from(res.ep_won);
                        *p_ante.add(i) = res.ep_ante;
                        *p_rounds.add(i) = res.ep_rounds;
                        *p_score.add(i) = res.ep_score;
                    });
            });
        });
        Ok(())
    }

    /// Snapshot env `idx` to canonical JSON string (for saved-state late-ante boss practice).
    fn snapshot_env(&self, idx: usize) -> PyResult<String> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        Ok(env.snapshot_json())
    }

    /// Restore env `idx` from canonical JSON snapshot, optionally resampling hidden state (deck + RNG).
    #[pyo3(signature = (idx, snapshot_json, resample_seed = None))]
    fn restore_env(
        &mut self,
        idx: usize,
        snapshot_json: &str,
        resample_seed: Option<u64>,
    ) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        env.restore_snapshot(snapshot_json, resample_seed)
            .map_err(PyValueError::new_err)
    }

    /// Resample hidden deck order & RNG of env `idx` in place and rewrite its observation row.
    #[allow(clippy::too_many_arguments)]
    fn resample_env_into(
        &mut self,
        idx: usize,
        seed: u64,
        global_buf: PyBuffer<f32>,
        tok_valid_buf: PyBuffer<u8>,
        tok_kind_buf: PyBuffer<i16>,
        tok_center_buf: PyBuffer<i16>,
        tok_slot_buf: PyBuffer<i16>,
        tok_feats_buf: PyBuffer<f32>,
        previews_buf: PyBuffer<f32>,
        mask_buf: PyBuffer<u8>,
    ) -> PyResult<()> {
        let env = self
            .envs
            .get_mut(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        env.resample_hidden(seed);
        unsafe {
            let mut obs_out = ObsOut {
                global: buf_as_mut_slice(&global_buf, D_GLOBAL, "global")?,
                tok_valid: buf_as_mut_slice(&tok_valid_buf, MAX_TOKENS, "tok_valid")?,
                tok_kind: buf_as_mut_slice(&tok_kind_buf, MAX_TOKENS, "tok_kind")?,
                tok_center: buf_as_mut_slice(&tok_center_buf, MAX_TOKENS, "tok_center")?,
                tok_slot: buf_as_mut_slice(&tok_slot_buf, MAX_TOKENS, "tok_slot")?,
                tok_feats: buf_as_mut_slice(&tok_feats_buf, MAX_TOKENS * D_TOKEN, "tok_feats")?,
            };
            let prev = buf_as_mut_slice(&previews_buf, NUM_SUBSETS * D_PREVIEW, "previews")?;
            let mask = buf_as_mut_slice(&mask_buf, ACTION_DIM, "mask")?;
            env.write_state(&mut obs_out, prev, mask);
        }
        Ok(())
    }

    /// Return current state hash of env `idx` (for determinism / parity tests).
    fn state_hash(&self, idx: usize) -> PyResult<String> {
        let env = self
            .envs
            .get(idx)
            .ok_or_else(|| PyValueError::new_err("env idx out of range"))?;
        Ok(jackdaw_core::canon::digest(&env.game.snapshot()))
    }
}

/// Static content table as a flat `Vec<f32>` of shape `[CONTENT_ROWS, D_CONTENT]`.
#[pyfunction]
fn get_content_table() -> (Vec<f32>, usize, usize) {
    (CONTENT_TABLE.clone(), CONTENT_ROWS, D_CONTENT)
}

/// Center keys in the exact order used by content rows 1..`CONTENT_ROWS`.
#[pyfunction]
fn get_center_keys() -> Vec<String> {
    CENTERS.iter().map(|center| center.key.to_owned()).collect()
}

/// Canonical 637-subset membership matrix `[NUM_SUBSETS, HAND_WINDOW]` (0/1 float32) and sizes `[NUM_SUBSETS]`.
#[pyfunction]
fn get_subset_table() -> (Vec<f32>, Vec<u8>) {
    let mut mat = vec![0.0f32; NUM_SUBSETS * HAND_WINDOW];
    let mut lens = Vec::with_capacity(NUM_SUBSETS);
    for (s_idx, entry) in SUBSETS.iter().enumerate() {
        let row = &mut mat[s_idx * HAND_WINDOW..(s_idx + 1) * HAND_WINDOW];
        for &c in &entry.cards[..usize::from(entry.len)] {
            row[usize::from(c)] = 1.0;
        }
        lens.push(entry.len);
    }
    (mat, lens)
}

#[pymodule]
fn _fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastVecEnv>()?;
    m.add_function(wrap_pyfunction!(get_content_table, m)?)?;
    m.add_function(wrap_pyfunction!(get_center_keys, m)?)?;
    m.add_function(wrap_pyfunction!(get_subset_table, m)?)?;
    m.add("HAND_WINDOW", HAND_WINDOW)?;
    m.add("NUM_SUBSETS", NUM_SUBSETS)?;
    m.add("ACTION_DIM", ACTION_DIM)?;
    for (name, value) in [
        ("ENTITY_ACTION_BUY_SHOP", ENTITY_ACTION_BUY_SHOP),
        ("ENTITY_ACTION_BUY_AND_USE", ENTITY_ACTION_BUY_AND_USE),
        ("ENTITY_ACTION_REDEEM_VOUCHER", ENTITY_ACTION_REDEEM_VOUCHER),
        ("ENTITY_ACTION_OPEN_BOOSTER", ENTITY_ACTION_OPEN_BOOSTER),
        ("ENTITY_ACTION_PICK_PACK", ENTITY_ACTION_PICK_PACK),
        ("ENTITY_ACTION_SELL_JOKER", ENTITY_ACTION_SELL_JOKER),
        (
            "ENTITY_ACTION_SELL_CONSUMABLE",
            ENTITY_ACTION_SELL_CONSUMABLE,
        ),
        ("ENTITY_ACTION_USE_CONSUMABLE", ENTITY_ACTION_USE_CONSUMABLE),
        ("ENTITY_ACTION_TARGET_HAND", ENTITY_ACTION_TARGET_HAND),
        (
            "ENTITY_ACTION_SWAP_JOKER_RIGHT",
            ENTITY_ACTION_SWAP_JOKER_RIGHT,
        ),
        (
            "ENTITY_ACTION_SWAP_HAND_RIGHT",
            ENTITY_ACTION_SWAP_HAND_RIGHT,
        ),
    ] {
        m.add(name, value)?;
    }
    m.add("NUM_ENTITY_ACTION_TYPES", NUM_ENTITY_ACTION_TYPES)?;
    for (name, value) in [
        ("ACT_PLAY_START", ACT_PLAY_START),
        ("ACT_DISCARD_START", ACT_DISCARD_START),
        ("ACT_META_START", ACT_META_START),
        ("ACT_SELECT_BLIND", ACT_SELECT_BLIND),
        ("ACT_SKIP_BLIND", ACT_SKIP_BLIND),
        ("ACT_REROLL_BOSS", ACT_REROLL_BOSS),
        ("ACT_CASH_OUT", ACT_CASH_OUT),
        ("ACT_REROLL_SHOP", ACT_REROLL_SHOP),
        ("ACT_NEXT_ROUND", ACT_NEXT_ROUND),
        ("ACT_SKIP_PACK", ACT_SKIP_PACK),
        ("ACT_SORT_HAND_RANK", ACT_SORT_HAND_RANK),
        ("ACT_SORT_HAND_SUIT", ACT_SORT_HAND_SUIT),
        ("ACT_BUY_SHOP_START", ACT_BUY_SHOP_START),
        ("ACT_BUY_AND_USE_START", ACT_BUY_AND_USE_START),
        ("ACT_REDEEM_VOUCHER_START", ACT_REDEEM_VOUCHER_START),
        ("ACT_OPEN_BOOSTER_START", ACT_OPEN_BOOSTER_START),
        ("ACT_PICK_PACK_START", ACT_PICK_PACK_START),
        ("ACT_SELL_JOKER_START", ACT_SELL_JOKER_START),
        ("ACT_SELL_CONSUMABLE_START", ACT_SELL_CONSUMABLE_START),
        ("ACT_USE_CONSUMABLE_START", ACT_USE_CONSUMABLE_START),
        ("ACT_SWAP_JOKER_RIGHT_START", ACT_SWAP_JOKER_RIGHT_START),
        ("ACT_SWAP_HAND_RIGHT_START", ACT_SWAP_HAND_RIGHT_START),
        ("ACT_TARGET_CARD_START", ACT_TARGET_CARD_START),
        ("ACT_CONFIRM_TARGET", ACT_CONFIRM_TARGET),
        ("ACT_CANCEL_TARGET", ACT_CANCEL_TARGET),
    ] {
        m.add(name, value)?;
    }
    m.add("MAX_ENTITY_TOKENS", MAX_ENTITY_TOKENS)?;
    m.add("MAX_TOKENS", MAX_TOKENS)?;
    for (name, value) in [
        ("KIND_PAD", KIND_PAD),
        ("KIND_HAND", KIND_HAND),
        ("KIND_JOKER", KIND_JOKER),
        ("KIND_CONSUMABLE", KIND_CONSUMABLE),
        ("KIND_SHOP_CARD", KIND_SHOP_CARD),
        ("KIND_VOUCHER", KIND_VOUCHER),
        ("KIND_BOOSTER", KIND_BOOSTER),
        ("KIND_PACK_CARD", KIND_PACK_CARD),
    ] {
        m.add(name, value)?;
    }
    m.add("MAX_HAND_TOKENS", MAX_HAND_TOKENS)?;
    m.add("MAX_JOKER_TOKENS", MAX_JOKER_TOKENS)?;
    m.add("MAX_CONSUMABLE_TOKENS", MAX_CONSUMABLE_TOKENS)?;
    m.add("MAX_SHOP_CARD_TOKENS", MAX_SHOP_CARD_TOKENS)?;
    m.add("MAX_VOUCHER_TOKENS", MAX_VOUCHER_TOKENS)?;
    m.add("MAX_BOOSTER_TOKENS", MAX_BOOSTER_TOKENS)?;
    m.add("MAX_PACK_TOKENS", MAX_PACK_TOKENS)?;
    m.add("TOK_HAND_START", TOK_HAND_START)?;
    m.add("TOK_JOKER_START", TOK_JOKER_START)?;
    m.add("TOK_CONSUMABLE_START", TOK_CONSUMABLE_START)?;
    m.add("TOK_SHOP_CARD_START", TOK_SHOP_CARD_START)?;
    m.add("TOK_VOUCHER_START", TOK_VOUCHER_START)?;
    m.add("TOK_BOOSTER_START", TOK_BOOSTER_START)?;
    m.add("TOK_PACK_START", TOK_PACK_START)?;
    m.add("D_GLOBAL", D_GLOBAL)?;
    m.add("GLOBAL_CORE_FEATURES", GLOBAL_CORE_FEATURES)?;
    m.add("BLIND_SELECT_FEATURE_START", BLIND_SELECT_FEATURE_START)?;
    m.add(
        "PLAYER_VIEW_AUDIT_FEATURE_START",
        PLAYER_VIEW_AUDIT_FEATURE_START,
    )?;
    m.add(
        "HAND_VISIBILITY_FEATURE_START",
        HAND_VISIBILITY_FEATURE_START,
    )?;
    m.add(
        "CONSUMABLE_USAGE_FEATURE_START",
        CONSUMABLE_USAGE_FEATURE_START,
    )?;
    m.add(
        "LAST_PLAY_SUMMARY_FEATURE_START",
        LAST_PLAY_SUMMARY_FEATURE_START,
    )?;
    m.add("NUM_DECK_TOKENS", NUM_DECK_TOKENS)?;
    m.add("D_DECK_FEATURE", D_DECK_FEATURE)?;
    m.add("DECK_FEATURE_START", DECK_FEATURE_START)?;
    m.add("DECK_FEATURE_NAMES", DECK_FEATURE_NAMES.to_vec())?;
    m.add("NUM_HELD_TAG_FEATURES", NUM_HELD_TAG_FEATURES)?;
    m.add("HELD_TAG_FEATURE_START", HELD_TAG_FEATURE_START)?;
    m.add("NUM_BASE_CARDS", NUM_BASE_CARDS)?;
    m.add("D_TOKEN", D_TOKEN)?;
    m.add("CARD_FEATURE_PERISHABLE", CARD_FEATURE_PERISHABLE)?;
    m.add(
        "CARD_FEATURE_PERISHABLE_TALLY",
        CARD_FEATURE_PERISHABLE_TALLY,
    )?;
    m.add("CARD_FEATURE_TO_DO_HAND", CARD_FEATURE_TO_DO_HAND)?;
    m.add(
        "CARD_FEATURE_PLAYED_THIS_ANTE",
        CARD_FEATURE_PLAYED_THIS_ANTE,
    )?;
    m.add("CARD_FEATURE_NAMES", CARD_FEATURE_NAMES.to_vec())?;
    m.add(
        "GLOBAL_CONTEXT_FEATURE_NAMES",
        GLOBAL_CONTEXT_FEATURE_NAMES.to_vec(),
    )?;
    m.add("D_PREVIEW", D_PREVIEW)?;
    m.add("D_CONTENT", D_CONTENT)?;
    m.add("CONTENT_ROWS", CONTENT_ROWS)?;
    m.add("NUM_CENTERS", NUM_CENTERS)?;
    m.add("NUM_BLINDS", NUM_BLINDS)?;
    m.add("NUM_TAGS", NUM_TAGS)?;
    m.add("NUM_CHALLENGES", NUM_CHALLENGES)?;
    Ok(())
}
