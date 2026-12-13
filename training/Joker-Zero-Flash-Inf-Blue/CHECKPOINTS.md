# Joker-Zero-Flash-Inf Blue checkpoints

## Current verified best

Release: [`joker-zero-flash-inf-blue-best-20261213`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-20261213)

This Release is explicitly labeled as the current best checkpoint, not merely the latest training
step. It was selected across every stage `best.pt` using mean final Ante first and Ante-8 win rate
as the tie-breaker.

```text
global step: 370,000,000
update: 9,250
mean final Ante: 10.125
Ante-8 win rate: 87.5%
original SHA-256: e9802d7e385ff4f04cc8e256314053f8ff7ba75fe9c19883dbe41264a22e0575
```

The Release includes nine checkpoint parts, checksums, `BEST_SELECTION.json`, the exact curriculum,
and inference commands.

## Current checkpoint

Release: [`joker-zero-flash-inf-blue-current-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-current-20261212)

```text
global step: 167,480,000 / 300,000,000
update: 4,187
model: JokerZeroFlashInfNet
original SHA-256: 0c2e47d6e5f005a22d9b5a6db48503a162f4f75db0974c158973d9d5980f1352
```

This is the latest resumable checkpoint, not the final 300M checkpoint. The checkpoint is split
into nine 8 MB release assets to avoid GitHub single-file upload timeouts.

```bash
gh release download joker-zero-flash-inf-blue-current-20261212 \
  --repo DYHAI/Joker-Zero \
  --dir inf-blue-current

cd inf-blue-current
cat Joker-Zero-Flash-Inf-Blue-current-step-167480000.pt.part-* \
  > Joker-Zero-Flash-Inf-Blue-current-step-167480000.pt
sha256sum -c SHA256SUMS.txt
```

The Release also contains `COMBINE.txt`, `INFERENCE_COMMAND.txt`,
`checkpoint_metadata.json`, and the exact stage training configuration.

The complete 1B final checkpoint will be added after training finishes.
