# Joker-Zero-Flash-Inf Blue Scratch 2B

This is the current from-scratch Inf training profile.

The active run directory retains its original `...-300M-20261212` name for uninterrupted
checkpoint/resume compatibility, but its configured budget is now 2B decisions.

## Scope

- White stake only.
- Blue deck only: `b_blue`.
- Endless after Ante 8.
- 2B decisions from random initialization.
- Three-block, single-pass `JokerZeroFlashInfNet`, 5,182,104 parameters.
- 160 environments x 250 decisions = 40,000 decisions per PPO update.
- 15-deck mixes are intentionally disabled for this profile.
- Checkpoint and endless DEV-500 evaluation every 250 updates / 10M decisions.

## Learning-rate schedule

| Stage | Cumulative step | Muon | AdamW |
| --- | ---: | ---: | ---: |
| Blue calibration | 20M | `1.0e-3` | `5.0e-4` |
| Blue foundation | 40M | `5.0e-4` | `2.5e-4` |
| Blue economy | 60M | `3.0e-4` | `1.5e-4` |
| Blue midgame | 80M | `2.5e-4` | `1.25e-4` |
| Blue long | 100M | `2.5e-4` | `1.25e-4` |
| Blue deeper | 120M | `1.25e-4` | `6.25e-5` |
| Blue advanced | 140M | `1.25e-4` | `6.25e-5` |
| Blue deep specialization | 300M | `1.25e-4` | `6.25e-5` |
| Blue billion deep specialization | 500M | `1.25e-4` | `6.25e-5` |
| Blue billion refinement | 750M | `1.0e-4` | `5.0e-5` |
| Blue billion final | 1B | `7.5e-5` | `3.75e-5` |
| Blue 1B consolidation | 1.25B | `6.0e-5` | `3.0e-5` |
| Blue 1250M deep refinement | 1.5B | `5.0e-5` | `2.5e-5` |
| Blue 1500M final refinement | 1.75B | `4.0e-5` | `2.0e-5` |
| Blue 2B final | 2B | `3.0e-5` | `1.5e-5` |

Stages 1–8 execute one zero-LR update and then twenty linear warmup increments. Refinement
stages 9–15 use their target learning rate immediately with no warmup. The extension preserves
the model, EMA, both optimizers, global step, and the complete original 1B schedule.

## Reward

```text
clear_reward(a, boss) = 0.08 * sqrt(a) * (1.5 if boss else 1)
progress = clamp(chips / target, 0, 1)
r_progress = 0.25 * clear_reward(a, boss) * delta(sqrt(progress))
```

The dense score-progress term is potential-based, pays only positive increments, resets for each
new target, and caps shaping at 25% of the corresponding clear reward. GameOver pays `-0.10`;
free ordering moves pay `-0.001`. Ante 8 has no separate landmark bonus.

## Run

```bash
cd ppo
uv run python -m prnt.Joker_Zero_Flash_Inf.blue_curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-Blue-Scratch-300M-20261212
```

Current checkpoint download, checksums, reconstruction, and Blue endless inference instructions
are in [`CHECKPOINTS.md`](CHECKPOINTS.md) and [`INFERENCE.md`](INFERENCE.md).
