# Six_Tranformer_Rep formal training protocol

## Objective

Train one from-scratch policy for all 15 standard decks across eight stakes, from White through
Gold, for a total of 300,000,000 environment decisions.

The formal entry point is:

```bash
cd ppo
nohup .venv/bin/python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir runs/Six_Tranformer_Rep-v11-shared-20261211 \
  > runs/Six_Tranformer_Rep-v11-shared-20261211.log 2>&1 &
```

The curriculum refuses incompatible or pre-audit checkpoints through model/schema metadata.

## Model

- Six distinct Entity Transformer blocks: one prelude, four recurrent core blocks, one coda.
- Recurrent core executed twice: `1 + 4 * 2 + 1 = 10` effective block passes.
- `d_model=256`, `n_heads=4`, `d_ff=672`, `d_subset=64`.
- Total trained parameters: 7,921,368.
- Observation schema version 11; model release v11.
- 2284 global values: 435 core context, 255 x 7 public deck records, 64 ordered Tag records.
- Shared 255 entity slots with 88 dynamic features each, plus one Global Token.
- Active entities are compacted into `12/16/24/32/48/64/80/96/116/128/160/192/224/256`
  buckets before the transformer.
- 637 x 16 exact play previews.
- Action space 4090, using action-type × runtime-token pointers with no legacy zone caps.

## Algorithm

- Pure reinforcement learning with no action-time Joker-order solver or lookahead search.
- Two-timescale SMDP PPO with separate tactical and macro value heads and GAE traces.
- Muon for hidden 2D Transformer matrices; AdamW for embeddings, norms, attention priors,
  adapters, and heads.
- EMA policy evaluation and checkpoint selection.
- Milestone reward: blind progress, clear milestones, Boss bonus, and terminal win reward.
- Greedy fixed-seed DEV-500 evaluation on all 15 decks.

## Optimization parameters

| Parameter | Value |
| --- | ---: |
| Environments | 160 |
| Environment threads | 16 |
| Rollout steps | 250 |
| Decisions / PPO update | 40,000 |
| PPO epochs | 2 |
| Minibatch | 8,192 |
| Microbatch by bucket | `896,896,896,896,896,768,640,512,512,448,256,160,112,80` |
| Gamma | 1.0 |
| Tactical / macro lambda | 0.95 / 0.95 |
| Clip epsilon | 0.2 |
| Max gradient norm | 1.0 |
| Value coefficient | 1.0 |
| EMA decay | 0.995 |

Learning rates follow PRNT's decaying schedule. Entropy is `0.003 / 0.004` on White and Red, then
anneals. Every stage begins at zero LR and rises linearly through
`5%, 10%, ..., 90%, 95%, 100%` over twenty nominal warmup increments. At 40K decisions per
update this is 800K decisions. A same-stage
resume preserves the warmup counter; a new stage resets it to zero.

## Curriculum

| Stage | Stake mixture | Train until | Muon / Adam LR |
| --- | --- | ---: | ---: |
| White | 100% White | 20M | `1e-3 / 5e-4` |
| Red | 90% Red + 10% White | 40M | `5e-4 / 2.5e-4` |
| Green | 90% Green + 10% White/Red | 60M | `3e-4 / 1.5e-4` |
| Black | 90% Black + 10% White-Green | 80M | `2.5e-4 / 1.25e-4` |
| Blue | 90% Blue + 10% White-Black | 100M | `2.5e-4 / 1.25e-4` |
| Purple | 90% Purple + 10% White-Blue | 120M | `1.25e-4 / 6.25e-5` |
| Orange | 90% Orange + 10% White-Purple | 140M | `1.25e-4 / 6.25e-5` |
| Gold | 90% Gold + 10% uniform White-Orange | 300M | `1.25e-4 / 6.25e-5` |

The first seven stages each add 20M decisions (140M total). Gold adds 160M to finish at 300M.
All stages sample all 15 standard decks. Each stage resumes only from the immediately preceding
stage's `latest.pt`.

### Mixed-deck execution

Every stage uses the same 15-deck list. At each environment reset, the environment independently
samples one deck uniformly from the list and separately samples a Stake according to the current
stage. This applies to initial resets and automatic episode resets.

The sampler is deterministic for a fixed environment seed and each parallel environment has its
own RNG stream. A 40,000-decision PPO update therefore contains interleaved trajectories from all
decks in proportions determined by episode lengths, rather than separate per-deck updates.

Each evaluation still reports every deck separately using fixed seeds, and the all-deck score is
the aggregate of those 15 evaluations.

Per-deck results are persisted in both streams. `metrics.jsonl` contains flat fields such as
`eval_deck_red_win_rate`, `eval_deck_red_win_ci_low`, `eval_deck_red_mean_ante`,
`eval_deck_red_max_ante`, and `eval_deck_red_mean_rounds`; `diagnostics.jsonl` stores the same
results under `evaluation.per_deck`.

## Evaluation and checkpoints

- White-Orange: evaluate every 50 updates (2M decisions), 32 seeds per deck.
- Gold: evaluate every 250 updates (10M decisions), 32 seeds per deck.
- Gold does not use plateau LR decay; it keeps the scheduled `1.25e-4 / 6.25e-5`.
- Saved-state late-Ante replay is disabled for every production stage, including Gold.
- `latest.pt`, periodic evaluation checkpoints, `metrics.jsonl`, diagnostics, stage manifests,
  optimizer states, EMA state, and the complete curriculum configuration are retained.
- Checkpoints are atomically written and fsynced.

## Resume semantics

Policy, EMA, both optimizers, global step, update index, evaluation state, and LR scale are
restored. Environment trajectories/RNG streams are intentionally recreated from the configured
seed. Resume is policy-level, not bit-exact environment replay. If the generic trainer ablations
explicitly enable saved-state replay, its buffer is also recreated.
