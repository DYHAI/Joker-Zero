# Six_Tranformer_Rep tuning audit

> Historical tuning record through v10. Current v11 dimensions, memory, and correctness checks
> are summarized at the end of this file and in `SIX_TRANSFORMER_V11_SHARED_POOL.md`.

This report records the 2026-12-10 production-shape tuning pass. These are short-horizon
sensitivity experiments, not final model-quality claims.

## Microbatch

Measured with the production model, BF16 trunk, compiled forward/backward, and one 40,000-decision
rollout shape.

| Microbatch | Peak allocated VRAM | States/sec |
| ---: | ---: | ---: |
| 512 | 3.83 GiB | 6,377 |
| 1024 | 7.58 GiB | 6,370 |
| 1536 | 11.33 GiB | 6,318 |
| 1792 | 13.21 GiB | 6,286 |
| 2048 | 15.08 GiB, near OOM | 6,281 |

That benchmark used the earlier 54-token observation. After the hand-capacity audit the sequence
expanded beyond the original sequence length, so this table is retained as historical methodology rather than the
final production choice.

## Re-benchmark after expanded observation

| Microbatch | Peak allocated VRAM | States/sec |
| ---: | ---: | ---: |
| 768 | 6.88 GiB | 4,726 |
| 1024 | 9.14 GiB | 4,789 |
| 1280 | 11.41 GiB | 4,781 |
| 1536 | 13.68 GiB | 4,802 |

Chosen value: **1280**. It is within 0.5% of the measured throughput while retaining material
headroom for optimizer state and training-side allocations.

## Optimization sensitivity

All arms used 160 environments, 250 rollout steps, 40,000 decisions per update, 12 updates
(480,000 decisions), the same seed, PPO 2 epochs, minibatch 8192, and the then-current microbatch.

| Arm | Muon / Adam LR | Entropy tac/mac | KL | Mean Ante | Mean rounds | Value ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | `6e-4 / 3e-4` | `0.003 / 0.004` | 0.00174 | 1.0083 | 0.0645 | 0.0050 |
| lower LR | `4.5e-4 / 2.25e-4` | `0.003 / 0.004` | 0.00477 | 1.0047 | 0.0514 | 0.0021 |
| explore | `6e-4 / 3e-4` | `0.004 / 0.005` | 0.00140 | 1.0095 | 0.0746 | 0.0040 |
| high LR | `8e-4 / 4e-4` | `0.003 / 0.004` | 0.00217 | 1.0106 | 0.0842 | 0.0057 |
| max safe LR | `1e-3 / 5e-4` | `0.003 / 0.004` | 0.00462 | 1.0207 | 0.1375 | 0.0086 |
| upper LR | `1.2e-3 / 6e-4` | `0.003 / 0.004` | 0.00355 | 1.0437 | 0.2258 | 0.0167 |

The upper-LR arm made the fastest short-horizon progress but roughly doubled value calibration
error versus `1e-3 / 5e-4`. We therefore kept `1e-3 / 5e-4` as the safer production choice rather
than extrapolating from the fastest 480k result.

## Long boundary validation

The then-selected `1e-3 / 5e-4` configuration was trained from scratch for 1.28M decisions:

| Metric | Value |
| --- | ---: |
| Throughput | 2,115 states/sec |
| Mean Ante | 2.55 |
| Mean rounds cleared | 5.84 |
| Approx KL | 0.0042 |
| Value ECE | 0.0111 |

This run crossed the point that exposed the four-voucher capacity bug and completed without OOM,
NaN, action-space mismatch, or another capacity failure.

The discovered edge case was a shop with more than four Voucher Tags. Voucher observation and
redeem-action capacity were expanded from 4 to 8. A legal hand was also found above 16 cards, so
hand observation and swap/target capacity were expanded to 24 for the production run. Python
live/replay action offsets come directly from the Rust extension rather than a second hard-coded
copy.

## Final 24-slot learning-rate sweep

The hand-capacity change alters the sequence and action shapes, so learning rate was swept again
with the final 66-token, 24-hand-slot architecture. Every arm used the same seed, 480,000
decisions, 12 updates, 40,000 decisions per update, PPO 2 epochs, minibatch 8,192, microbatch
1,280, and entropy `0.003 / 0.004`.

| Arm | Muon / Adam LR | Mean Ante | Mean rounds | Value ECE | Value explained variance | Approx KL | Clip fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lower | `8e-4 / 4e-4` | 1.0235 | 0.1502 | 0.0104 | 0.4652 | 0.00315 | 0.0262 |
| baseline | `1e-3 / 5e-4` | 1.0345 | 0.2044 | 0.0130 | 0.4711 | 0.00295 | 0.0188 |
| high | `1.2e-3 / 6e-4` | 1.0666 | 0.3534 | 0.0222 | 0.4801 | 0.00658 | 0.0632 |
| upper | `1.4e-3 / 7e-4` | 1.0950 | 0.4644 | 0.0288 | 0.4508 | 0.00587 | 0.0574 |
| boundary | `1.6e-3 / 8e-4` | 1.1074 | 0.5348 | 0.0237 | 0.4924 | 0.00309 | 0.0335 |
| extended | `1.8e-3 / 9e-4` | 1.1592 | 0.7317 | 0.0320 | 0.4642 | 0.00490 | 0.0513 |
| selected | **`2.0e-3 / 1.0e-3`** | 1.1636 | 0.7834 | 0.0345 | 0.4461 | 0.00531 | 0.0603 |
| faster | `2.4e-3 / 1.2e-3` | 1.2801 | 1.1434 | 0.0623 | 0.4345 | 0.00902 | 0.0986 |
| aggressive | `2.8e-3 / 1.4e-3` | **1.4629** | **1.7732** | 0.0676 | 0.3778 | 0.00930 | 0.1126 |

The search was extended after an initial `1.6e-3` stop because policy progress continued to
improve. The 2.4e-3 and 2.8e-3 arms advanced farther but roughly doubled value ECE, increased
clipping, and reduced value explained variance. The production point is therefore
`2.0e-3 / 1.0e-3`: it nearly matches 1.8e-3 on policy progress while keeping KL and value
calibration materially safer than the faster arms. This is an empirical stability/throughput
choice, not a claim that larger learning rates are universally better.

## Selected production parameters

- Environments / threads: `160 / 16`
- Rollout / update: `250 x 160 = 40,000 decisions`
- PPO epochs / minibatch / microbatch: `2 / 8192 / 896`
- Muon / Adam LR: PRNT decay `1e-3/5e-4` to `1.25e-4/6.25e-5`
- Entropy tactical / macro: `0.003 / 0.004`
- Target KL: `0.025`
- Clip epsilon / max grad norm: `0.2 / 1.0`
- EMA decay: `0.995`
- Fixed entity capacity: `115`
- Action space: `1470`
- Token sequence: dynamic `12/16/24/32/48/64/80/96/116` buckets

Later-stage entropy, target KL, and the 300M-stage boundaries remain those in the curriculum
preset. Learning rates decay using the PRNT schedule as stake difficulty increases.

## Historical Hand-48 / 90-token v7 benchmark

The engine produced legal states above 24 hand cards. Lossless fixed-capacity encoding was expanded
to 48 hand slots, producing 90 entity tokens and 1,445 actions.

| Microbatch | Peak allocated VRAM | Peak reserved VRAM | Steady PPO throughput |
| ---: | ---: | ---: | ---: |
| 512 | 6.28 GiB | 6.30 GiB | 2,574 states/s |
| 768 | 9.34 GiB | 9.38 GiB | 2,793 states/s |
| 896 | 10.87 GiB | 10.90 GiB | 3,395 states/s |
| 1024 | 12.40 GiB | 12.45 GiB | 3,400 states/s |
| 1280 | OOM | OOM | OOM |

The historical v7 choice was **1024**. It matched 8,192 exactly and reached that earlier
workload's throughput plateau. It was superseded by the v8 token-bucket and Voucher audit below.

## Voucher-32 / dynamic-bucket v9 production run

The first v7 run stopped at 2.88M decisions because the shop contained more than eight Voucher
candidates. Held Tags already support 32 ordered entries, so the complete bound is one base shop
Voucher plus 32 Voucher Tags. The v8 action and entity contracts therefore use 33 Voucher
slots/actions, 115 fixed entity slots, and 1,470 actions. Parameter count remains 8,290,072
because Voucher and other pointer heads score token embeddings rather than owning one output
weight per slot.

The fixed-shape high-LR experiment still diverged near 1M decisions. Production v9 therefore
restores PRNT's lower decaying learning-rate schedule and re-enables dynamic buckets:

| Active tokens | Bucket | Microbatch | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 49 | 64 | 1,024 | 9.30 GiB | 9.46 GiB |
| 116 | 116 | 896 | 14.10 GiB | 14.14 GiB |

The 116-token worst case sets the formal microbatch at 896. The actual bucket is selected from the
microbatch maximum; action heads continue to use fixed slots after scatter.

The dynamic v9 run starts from scratch in `Six_Tranformer_Rep-v9-dynamic-20261211`; metrics and
checkpoints from the failed v7, dynamic-v8, and fixed-v9 experiments are retained for diagnosis
but are not reused as training state.

## Post-training audit fixes

The final pre-v6 audit corrected issues that could silently distort learning:

- Saved-state replay priority now uses critic values computed from the exact snapshot
  observation, not the preceding decision state.
- Replay starts and completed outcomes are tracked separately, so `max_replays` now caps starts
  and excludes retired entries from future sampling.
- Joker relative-position bias now follows `TOK_JOKER_START` dynamically after the hand expanded
  from 16 to 24 slots.
- Muon is restricted to hidden Transformer block weight matrices. FiLM adapters, semantic
  projections, norms, attention priors, and policy/value heads use AdamW.
- Generic Entity Transformer positional biases and tests were updated to the 24-card layout.
- Training configuration validation now rejects invalid deck/stake sets, non-exact step budgets,
  invalid optimizer schedules, and malformed ablation limits.
- Saved-state late-Ante replay and Boss Practice are disabled for every production stage.

## Final v11 verification

The v11 model keeps the selected PPO schedule but changes the observation contract to a shared
255-entity pool, 88 card features, 2,284 global values, and 4,090 actions. Parameter count is
7,921,368.

Compiled production-shape benchmarks on the RTX 5060 Ti:

| Active sequence | Microbatch | Peak reserved | Steady PPO throughput |
| ---: | ---: | ---: | ---: |
| 12 | 896 | 3.78 GiB | 8,510 states/s |
| 116 | 512 | 8.66 GiB | 937 states/s |
| 256 | 80 | 3.12 GiB | 232 states/s |

All production minibatches keep the measured per-bucket microbatch table. The final tests also
cover a mixed-bucket PPO minibatch, maximum-token execution, real train/save/strict-load/evaluate,
and a stage transition that resets LR warmup to zero.

The final curriculum warms every stage from zero LR. Update 1 uses 0%, then the next twenty
updates rise through 5% to 100% of that stage's target LR. This is 800K decisions per stage at 40K
decisions/update.
