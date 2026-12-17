# Joker-Zero-Flash-Inf

Joker-Zero-Flash-Inf is the White-stake endless specialization of
Joker-Zero-Flash. It keeps the exact Flash representation and network:

```text
3 Entity Transformer blocks, one forward pass, no recurrent loop
2,284 global values
255 shared runtime entity tokens
88 dynamic card features
637 x 16 exact play previews
4,090 shared-pointer actions
all 15 decks
dynamic token buckets and Flash microbatch schedule
```

The training distribution changes in four ways:

- stake is always `White` (`1`);
- all 15 decks remain enabled;
- an episode continues past Ante 8 until Game Over or its decision limit;
- the reward grows with Ante depth instead of repeatedly paying the persistent win flag.

## Endless reward

For a blind cleared at Ante `a`:

```text
r_clear = 0.08 * sqrt(a)
r_boss_bonus = 0.5 * r_clear
r_progress = 0.25 * r_clear * Δ(sqrt(clamp(chips/target, 0, 1)))
```

The score-progress term is potential-based: it pays only positive changes in normalized target
progress and caps total shaping per blind at 25% of the clear reward. This adds a dense tactical
signal without scaling rewards by enormous raw Ante targets. Free ordering moves pay `-0.001`;
terminal failure pays `-0.10`. The square-root curve makes Ante 12 worth more than Ante 8 and keeps
the total inside the critic's 32-point range. Ante 8 has no separate landmark bonus.

## Four-stage, 200M-decision continuation schedule

| Stage | Scope | Decision limit | Cumulative budget | Muon / Adam LR |
| --- | --- | ---: | ---: | --- |
| White calibration | White endless, 15 decks | 5,000 | 20M | 5e-4 / 2.5e-4 |
| White mid | White endless, 15 decks | 8,000 | 60M | 3e-4 / 1.5e-4 |
| White long | White endless, 15 decks | 10,000 | 120M | 2e-4 / 1e-4 |
| White deep | White endless, 15 decks | 12,000 | 200M | 1.25e-4 / 6.25e-5 |

Each stage uses one zero-LR update followed by 20 linear warmup increments. Evaluation is also
endless, over all 15 decks, and reports mean/max Ante plus cleared blinds. A resumable checkpoint is
written every 250 PPO updates (`10M` decisions), in addition to each stage-final checkpoint.
The live dashboard records both the average final Blind score of each completed training batch and
the highest public Blind score observed during training, plotting each against global steps.

In endless mode, `best.pt` is selected by mean final Ante first and Ante-8 win rate only as a
tie-breaker. This keeps checkpoint selection aligned with the actual objective of reaching deeper
Antes rather than merely maximizing the Ante-8 completion rate.

## Train from Flash

Warm starting preserves the Flash policy and EMA. Because endless returns use a wider value range,
the tactical and macro critic heads are reinitialized while every representation/policy parameter
is retained:

```bash
cd ppo
.venv/bin/python -m prnt.Joker_Zero_Flash_Inf.curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-200M-20261212 \
  --init-checkpoint runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt
```

Omit `--init-checkpoint` to train the variant from scratch.

## Blue deck from scratch

The independent 2B Blue/White endless profile is documented in
[`BLUE_SCRATCH_2B.md`](BLUE_SCRATCH_2B.md). It starts from random initialization using the
original from-scratch PRNT learning-rate schedule and the dense score-progress reward.

The 1B Gold-stake continuation with 20% easier-stake replay is documented in
[`GOLDEN_CONTINUATION_1B.md`](GOLDEN_CONTINUATION_1B.md). It resumes the current Blue policy,
optimizer state, and EMA without resetting the model.
