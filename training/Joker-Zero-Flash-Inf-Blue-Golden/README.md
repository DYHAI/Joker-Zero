# Joker-Zero-Flash-Inf Blue Golden 1B

This is the independent Gold Stake continuation from the current Blue endless policy.

## Scope

- Source checkpoint: Blue Scratch absolute step `1,472,000,000`.
- Additional budget: `1,000,000,000` decisions, ending at absolute step `2,472,000,000`.
- Blue deck only (`b_blue`).
- Endless mode after Ante 8.
- Model, EMA, Muon/AdamW optimizer state, and absolute step continue without reset.
- Training environments: 160 x 250 = 40,000 decisions per PPO update.
- Validation: Gold Stake, Blue deck, DEV-32, every 250 updates / 10M decisions.

## Exact stake mix

The environment samples uniformly from a balanced 35-entry table:

```text
Gold Stake 8: 28 entries = 80%
White..Orange (1..7): one entry each = 1/35 each
Lower-stake total: 7/35 = 20%
```

The table is interleaved so both the initial environment assignment and random resets remain
balanced. This is an exact 80/20 mixture rather than an approximate probability.

## Learning-rate schedule

| Stage | Additional decisions | Absolute target | Muon | AdamW | Warmup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Golden adaptation | 250M | 1.722B | `1.0e-4` | `5.0e-5` | 20 updates |
| Golden refinement | 500M | 1.972B | `7.5e-5` | `3.75e-5` | 0 |
| Golden deep refinement | 750M | 2.222B | `5.0e-5` | `2.5e-5` | 0 |
| Golden final | 1B | 2.472B | `3.0e-5` | `1.5e-5` | 0 |

The first stage warms up over 800K decisions to absorb the Gold-stake distribution shift.
Subsequent stages inherit momentum and optimizer state and do not restart warmup.

## Monitoring

- Main: `http://localhost:62825`
- Backup: `http://localhost:8772`

The dashboard displays the Golden continuation independently as `0 / 1B`, with stage progress
relative to the continuation origin. Historical chart records retain absolute steps through
`absolute_step`.

Published checkpoints, checksums and eight-Stake TEST-256 results are recorded in
[`CHECKPOINTS.md`](CHECKPOINTS.md).

## Launch

```bash
./training/Joker-Zero-Flash-Inf-Blue-Golden/run.sh
```
