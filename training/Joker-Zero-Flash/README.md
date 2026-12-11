# Joker-Zero-Flash training

Joker-Zero-Flash trains first with the same public observation, PPO, curriculum, evaluation, and
checkpoint contract as Joker-Zero. Its only model change is:

```text
Joker-Zero:       6 physical blocks, 1 + 4x2 + 1 = 10 passes
Joker-Zero-Flash: 3 physical blocks, 3 passes, no loop
```

The Flash model has 5,182,104 parameters versus 7,921,368 for Joker-Zero.

![Joker-Zero-Flash live training dashboard](../../ppo/docs/assets/joker-zero-flash-training-dashboard.png)

All other settings are inherited:

- 2,284 global values, 255 public deck records, and 64 ordered Tags;
- 255-slot shared entity pool with 88 features per entity;
- 4,090 shared pointer actions and 637 x 16 exact play previews;
- all 15 decks and seven 20M stages followed by a 160M Gold stage;
- 160 environments x 250 rollout steps = 40,000 decisions/update;
- the same PRNT Muon/Adam schedule;
- one zero-LR update plus twenty linear warmup increments per stage;
- the same dynamic token buckets, per-bucket microbatch schedule, DEV-500 validation,
  per-deck evaluation persistence, EMA, and atomic checkpoints.

Run from `ppo`:

```bash
python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir runs/Joker-Zero-Flash-v1-20261211
```
