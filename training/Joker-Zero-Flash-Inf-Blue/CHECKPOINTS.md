# Joker-Zero-Flash-Inf Blue checkpoints

## Current verified best

Release: [`joker-zero-flash-inf-blue-best-1060m-20261216`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-1060m-20261216)

This Release is explicitly labeled as the current best checkpoint, not merely the latest training
step. It was revalidated across every stage `best.pt` after training passed 1.10B decisions, using
mean final Ante first and Ante-8 win rate as the tie-breaker.

```text
global step: 1,060,000,000
update: 26,500
DEV-32 mean final Ante: 11.21875
DEV-32 Ante-8 win rate: 96.875%
original SHA-256: 1af86c35c26a98d3dd0880804b463d7d1368637c5f8336ff6c7cd18d413e8364
```

Independent TEST-256 greedy evaluation with `batch_envs=32`:

```text
Ante-8 win rate: 92.97% (238 / 256)
mean final Ante: 10.88
mean final score: 2,600,002
maximum final score: 247,247,904
maximum single-Blind score: 939,771,422
maximum single-hand score: 704,242,095
maximum Ante: 13
```

The Release includes the complete EMA checkpoint, nine reconstruction parts, checksums,
`BEST_SELECTION.json`, the full TEST-256 evaluation report, the 2B curriculum, training-stage
configuration, reconstruction instructions, strict-load metadata, and inference commands.

Download and verify the complete checkpoint:

```bash
gh release download joker-zero-flash-inf-blue-best-1060m-20261216 \
  --repo DYHAI/Joker-Zero \
  --dir inf-blue-best-1060m \
  --pattern 'Joker-Zero-Flash-Inf-Blue-BEST-step-1060000000.pt'

cd inf-blue-best-1060m
sha256sum Joker-Zero-Flash-Inf-Blue-BEST-step-1060000000.pt
```

## Previous best

Release: [`joker-zero-flash-inf-blue-best-900m-20261215`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-900m-20261215)

```text
global step: 900,000,000
update: 22,500
DEV-32 mean final Ante: 11.09375
DEV-32 Ante-8 win rate: 93.75%
original SHA-256: 057887eacc6af278f06c8b4b1e327f7eef303482ce83efbb61923f3ccf87b851
```

## Earlier historical best

Release: [`joker-zero-flash-inf-blue-best-610m-20261214`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-610m-20261214)

```text
global step: 610,000,000
update: 15,250
mean final Ante: 10.9375
Ante-8 win rate: 96.875%
original SHA-256: dbb8ac26f81b542307d67e6a91c249a1eb78f0ac6d5b6f6d78e14fb2d137f871
```

## Early historical best

Release: [`joker-zero-flash-inf-blue-best-480m-20261213`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-480m-20261213)

```text
global step: 480,000,000
update: 12,000
mean final Ante: 10.1875
Ante-8 win rate: 93.75%
original SHA-256: d590a31cc4daa40360ca1e65a08e76a510e674ff652935ba33610733e31b98a0
```

This Release is retained as a historical best for comparison and reproducibility.

## Earlier resumable checkpoint

Release: [`joker-zero-flash-inf-blue-current-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-current-20261212)

```bash
global step: 167,480,000
update: 4,187
model: JokerZeroFlashInfNet
original SHA-256: 0c2e47d6e5f005a22d9b5a6db48503a162f4f75db0974c158973d9d5980f1352
```

This is retained as an earlier resumable snapshot. It has been superseded by the 1.06B current
best checkpoint above.

Training continues beyond 1.06B. The complete 2B final checkpoint will be added after training
finishes; `latest.pt` is local and must not be confused with the selected `best.pt`.
