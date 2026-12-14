# Joker-Zero-Flash-Inf Blue checkpoints

## Current verified best

Release: [`joker-zero-flash-inf-blue-best-610m-20261214`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-610m-20261214)

This Release is explicitly labeled as the current best checkpoint, not merely the latest training
step. It was revalidated across every stage `best.pt` after training passed 660M decisions, using
mean final Ante first and Ante-8 win rate as the tie-breaker.

```text
global step: 610,000,000
update: 15,250
mean final Ante: 10.9375
Ante-8 win rate: 96.875%
original SHA-256: dbb8ac26f81b542307d67e6a91c249a1eb78f0ac6d5b6f6d78e14fb2d137f871
```

The Release includes the complete EMA checkpoint, nine reconstruction parts, checksums,
`BEST_SELECTION.json`, the 2B curriculum, training-stage configuration, reconstruction instructions,
strict-load metadata, and inference commands.

Download and verify the complete checkpoint:

```bash
gh release download joker-zero-flash-inf-blue-best-610m-20261214 \
  --repo DYHAI/Joker-Zero \
  --dir inf-blue-best-610m \
  --pattern 'Joker-Zero-Flash-Inf-Blue-BEST-step-610000000.pt'

cd inf-blue-best-610m
sha256sum Joker-Zero-Flash-Inf-Blue-BEST-step-610000000.pt
```

## Previous best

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

This is retained as an earlier resumable snapshot. It has been superseded by the 480M best
checkpoint above.

Training continues beyond 480M. The complete 2B final checkpoint will be added after training
finishes; `latest.pt` is local and must not be confused with the selected `best.pt`.
