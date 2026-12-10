# Six_Tranformer_Rep tuning audit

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

Chosen value: **1536**. It is within 1% of the peak throughput while retaining materially more
VRAM headroom than 1792/2048 and requiring one-third fewer accumulation chunks than 1024.

## Optimization sensitivity

All arms used 160 environments, 250 rollout steps, 40,000 decisions per update, 12 updates
(480,000 decisions), the same seed, PPO 2 epochs, minibatch 8192, and microbatch 1536.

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

The selected `1e-3 / 5e-4` configuration was then trained from scratch for 1.28M decisions:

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
redeem-action capacity were expanded from 4 to 8, shifting the action dimension from 1377 to
1381. Python live/replay action offsets now come directly from the Rust extension rather than a
second hard-coded copy.

## Selected production parameters

- Environments / threads: `160 / 16`
- Rollout / update: `250 x 160 = 40,000 decisions`
- PPO epochs / minibatch / microbatch: `2 / 8192 / 1536`
- White-stage Muon / Adam LR: `1e-3 / 5e-4`
- Entropy tactical / macro: `0.003 / 0.004`
- Target KL: `0.025`
- Clip epsilon / max grad norm: `0.2 / 1.0`
- EMA decay: `0.995`
- Action space: `1381`

Later-stage LR annealing, entropy, target KL, and the 300M-stage boundaries remain those in the
curriculum preset.
