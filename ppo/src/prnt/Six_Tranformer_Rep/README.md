# Six_Tranformer_Rep

This is the audited fixed-representation six-layer PPO branch. It starts from a fresh model and
cannot load any pre-audit `llm6_arch`, `llm6_semantic_arch`, or legacy checkpoint.

The branch is inspired by [PRNT](https://github.com/njiedev/PRNT) and borrows selected Entity
Transformer and two-timescale PPO ideas from that MIT-licensed project. The representation audit,
semantic encoder, curriculum, capacity fixes, tuning, and current training run are independently
developed here; this is not an official PRNT reproduction.

The concrete architectural, observation, fusion, curriculum, reliability, and tuning differences
are documented in [`docs/JOKER_ZERO_DESIGN.md`](../../../docs/JOKER_ZERO_DESIGN.md).

## Formal entry point

Start and resume the 300M-step curriculum only through this module:

```bash
python -m prnt.Six_Tranformer_Rep.curriculum --run-dir runs/<new-run>
```

It validates all eight stage boundaries, the 40,000-decision PPO update size, the 15-deck
sampler, and the exact 90/10 Gold-versus-earlier-stake mix before creating a run directory.
`prnt.train` and `prnt.train_loop` remain generic controls for controlled experiments and
resumed historical branches; they do not encode this curriculum.

## Architecture

- Six stable Entity Transformer blocks: `1 prelude + 4 recurrent core + 1 coda`.
- The recurrent core runs twice, preserving the prior parameter budget.
- Separate learned stake, deck, Boss, and center-context embeddings condition the global token
  through zero-initialized adapters.
- Every block has its own FiLM, source/target entity-type bias, Joker order bias, and
  token-dependent semantic effect bias.
- Hand relative-position bias is removed: hand cards are treated as a set. Joker order remains
  explicit because trigger-order and copy effects depend on it.
- Twenty-eight public effect dimensions describe Joker presence, static scoring, XMult,
  retrigger, economy, copy, deck manipulation, hand size, card restrictions, card
  modifiers/stickers, consumables, modification/conversion, probability (`odds`),
  randomization, rule bending, shop synergy, targeting, enhancement gates, and Perishable
  urgency.
- Face-down cards use content row zero and an all-zero effect vector.
- The production model parameter count is frozen by tests at 7,921,368. The input contract is documented in
  [`docs/OBSERVATION_SEMANTICS.md`](../../../docs/OBSERVATION_SEMANTICS.md): 435 scalar context
  values, a 255-record public deck set, 64 ordered held Tags, and a 255-slot shared entity pool
  with 88 dynamic features each. Active entities are compacted into fixed execution buckets and
  scattered back before policy heads. Inventory actions use a shared action-type x global-entity
  pointer.
- Perishable presence and remaining rounds are separate features. An expired but permanently
  debuffed Joker remains distinguishable from one that never had the sticker.
- The audit supplements data-derived randomization tags with stable center keys for Space Joker,
  8 Ball, Business Card, Hallucination, Oops! All 6s, Lucky/Glass cards, and Wheel of Fortune.

## PPO curriculum

Production-shape tuning methodology and measured alternatives are recorded in
[`docs/SIX_TRANSFORMER_TUNING_20261210.md`](../../../docs/SIX_TRANSFORMER_TUNING_20261210.md).

| Stage | Stake | Train until | LR Muon / Adam |
| --- | ---: | ---: | ---: |
| White | 1 | 20M | `1.0e-3 / 5.0e-4` |
| Red | 2 | 40M | `5.0e-4 / 2.5e-4` |
| Green | 3 | 60M | `3.0e-4 / 1.5e-4` |
| Black | 4 | 80M | `2.5e-4 / 1.25e-4` |
| Blue | 5 | 100M | `2.5e-4 / 1.25e-4` |
| Purple | 6 | 120M | `1.25e-4 / 6.25e-5` |
| Orange | 7 | 140M | `1.25e-4 / 6.25e-5` |
| Gold | 8 + 10% earlier stakes | 300M | `1.25e-4 / 6.25e-5` |

The first seven stages each add 20M decisions (140M total), and Gold adds 160M to finish at 300M.
Each stage starts from the preceding stage's clean `latest.pt`; stage one starts at step zero.
Every stage also starts with a zero-LR optimizer update and then linearly reaches its stage LR
after twenty nominal warmup increments (`0, 5, ..., 95, then 100%`). At 40K decisions per update,
the warmup covers 800K decisions. Resuming an interrupted stage preserves its warmup position;
entering a different stage resets it.

## Diagnostics

`metrics.jsonl` keeps the flat time-series used by plotting. `diagnostics.jsonl` adds nested
breakdowns for tactical/macro rewards, GAE returns, advantage quantiles, raw milestone returns,
value RMSE/MAE/bias/correlation/ECE, deck, stake, ante, phase, Boss-blind losses, and coarse
loss reasons. In a mixed-stake stage, these per-stake rows identify whether Gold learning is
helping or damaging earlier-stake behavior.

At each DEV-500 evaluation, flat `eval_deck_<deck>_*` fields are appended to `metrics.jsonl` and
the complete per-deck evaluation object is stored at `evaluation.per_deck` in diagnostics.

## Checkpoint and resume contract

Checkpoints are written to a same-directory temporary file, flushed, fsynced, and atomically
renamed, so a failed write cannot replace the last valid `latest.pt` or `best.pt`. A checkpoint
contains the policy, EMA, both optimizer states, global step, update index, best evaluation
score, plateau counter, and learning-rate scale.

Resume restores the policy/optimizer/evaluation state. Environment trajectories, environment
RNG streams, and the optional Boss-practice replay buffer are intentionally recreated from the
configured seed. Resuming is therefore policy-level rather than bit-exact trajectory replay.
Before loading any state, resume validates both `model_config` and the full model-specific
`experiment_config`; a mismatched architecture or model class fails immediately.

## Run

```bash
cd ppo
nohup .venv/bin/python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir runs/Six_Tranformer_Rep-v11-shared-20261211 \
  > runs/Six_Tranformer_Rep-v11-shared-20261211.log 2>&1 &
```
