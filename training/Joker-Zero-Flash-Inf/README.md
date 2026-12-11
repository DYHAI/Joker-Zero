# Joker-Zero-Flash-Inf training

> Historical profile: stopped safely at 10.88M decisions and superseded by
> [`Joker-Zero-Flash-Inf-Blue`](../Joker-Zero-Flash-Inf-Blue/).

Joker-Zero-Flash-Inf is a White-stake endless continuation of Joker-Zero-Flash. It uses the same
three-block, single-pass network, complete observation contract, 255-slot shared entity pool,
4,090-action pointer head, dynamic Token buckets, PPO, EMA, and validation code as Flash.

## Initialization

Training warm-starts from the cleanly paused Flash checkpoint:

```text
runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt
global step: 122,520,000
update: 3,063
SHA-256: see STATUS.md
```

The policy, EMA, representation, conditioning, action heads, and particle-independent semantic
modules are loaded. Because endless mode uses a 32-point value range rather than Flash's 8.2-point
range, only the tactical/macro critic output heads and value-bin buffers are reinitialized.

## Scope

- White stake only (`stake=1`);
- all 15 standard decks uniformly mixed;
- endless after Ante 8 until Game Over or the stage decision limit;
- 160 environments x 250 decisions = 40,000 decisions per PPO update;
- 200M additional decisions, independent run step counter;
- two-timescale SMDP PPO with Muon and AdamW;
- all observation, action, dynamic-bucket, and microbatch contracts inherited from Flash.

## Reward

| Ante | Normal Blind | Boss Blind |
| ---: | ---: | ---: |
| 1 | 0.0800 | 0.1200 |
| 8 | 0.2263 | 0.3394 |
| 18 | 0.3394 | 0.5091 |
| 32 | 0.4525 | 0.6788 |
| 50 | 0.5657 | 0.8485 |

Normal clear: `0.08 * sqrt(Ante)`. Boss clear: `0.12 * sqrt(Ante)`. Ante 8 has no separate landmark
bonus. Endless Game Over adds `-0.10`; free ordering moves pay `-0.001`. The old Flash win reward is
not used in endless mode because the engine's persistent `won` flag would otherwise pay
indefinitely after Ante 8.

## Schedule

| Stage | Scope | Cumulative step | Episode limit | Muon / Adam LR | Warmup |
| --- | --- | ---: | ---: | --- | ---: |
| Calibration | White endless, 15 decks | 20M | 5,000 | 5e-4 / 2.5e-4 | 20 |
| Mid | White endless, 15 decks | 60M | 8,000 | 3e-4 / 1.5e-4 | 20 |
| Long | White endless, 15 decks | 120M | 10,000 | 2e-4 / 1e-4 | 20 |
| Deep | White endless, 15 decks | 200M | 12,000 | 1.25e-4 / 6.25e-5 | 20 |

Every stage begins with a zero-LR PPO update and then rises linearly through 20 warmup increments.
Endless DEV-500 evaluation covers all 15 decks. Stage checkpoints are written every 250 updates
(`10M` decisions), plus the stage-final checkpoint.

The live dashboard records both the average final Blind score of completed training episodes and
the highest public Blind score observed in the training trajectory. It plots both against
cumulative global steps alongside Ante, win rate, rounds, and dynamic Token-bucket telemetry.

Endless `best.pt` selection prioritizes mean final Ante and uses Ante-8 win rate only as a
tie-breaker. Post-Ante-8 GameOvers are recorded as terminal failures even though the persistent
Ante-8 `won` flag remains true.

## Run

Place or download the Flash initialization checkpoint at the path above, then:

The initialization checkpoint is published in
[`flash-inf-checkpoints-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/flash-inf-checkpoints-20261212)
as nine 8 MiB parts with reconstruction instructions in
[`CHECKPOINTS.md`](CHECKPOINTS.md).

```bash
cd ppo
uv sync
uv run python -m prnt.Joker_Zero_Flash_Inf.curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-200M-20261212 \
  --init-checkpoint runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt
```

Or use [`run.sh`](run.sh) from the repository root.
