# Joker-Zero-Flash-Inf Blue Golden 1B Continuation

This continuation specializes the current Blue endless policy for Gold Stake while replaying
easier stakes to reduce forgetting.

## Scope

- Blue deck only (`b_blue`).
- Endless mode after Ante 8.
- 1B additional decisions from the latest saved checkpoint.
- Original training state continues: model, EMA, Muon/AdamW optimizer state, and absolute global
  step are restored.
- 160 environments x 250 rollout steps = 40,000 decisions per PPO update.
- Checkpoint and Gold-stake DEV-32 evaluation every 250 updates / 10M decisions.

## Stake mix

The 35-entry balanced sampling table contains 28 Gold entries and one entry for each lower stake:

```text
P(Gold)              = 28/35 = 80%
P(White..Orange each)= 1/35
P(lower total)       = 7/35 = 20%
```

The Rust environment samples the table independently on every reset. Gold and lower-stake episodes
therefore mix inside each rollout. Official validation uses Gold Stake only.

## Learning rate

Stage 1 uses a 20-update linear warmup to soften the distribution shift; later stages apply their
target rate immediately.

| Stage | Additional decisions | Muon | AdamW | Warmup |
| --- | ---: | ---: | ---: | ---: |
| Golden adaptation | 250M | `1.0e-4` | `5.0e-5` | 20 updates |
| Golden refinement | 500M | `7.5e-5` | `3.75e-5` | 0 |
| Golden deep refinement | 750M | `5.0e-5` | `2.5e-5` | 0 |
| Golden final | 1B | `3.0e-5` | `1.5e-5` | 0 |

The training reward remains the dense endless reward:

```text
clear = 0.08 * sqrt(ante), multiplied by 1.5 on Boss Blinds
progress = 0.25 * clear * delta(sqrt(clamp(chips/target, 0, 1)))
terminal failure = -0.10
free ordering move = -0.001
```

## Monitor semantics

The training checkpoints retain their absolute global steps. The dashboard records the continuation
origin in `progress_start_step`, so it displays the new run as `0 / 1B` and each stage relative to
that origin while preserving absolute steps in history records.

## Run

```bash
cd ppo
uv run python -m prnt.Joker_Zero_Flash_Inf.golden_curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-Blue-Golden-1B-20261217 \
  --init-checkpoint runs/Joker-Zero-Flash-Inf-Blue-Scratch-300M-20261212/stages/13-blue-1250m-deep-refinement/latest.pt
```
