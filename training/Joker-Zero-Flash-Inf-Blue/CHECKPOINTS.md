# Joker-Zero-Flash-Inf Blue checkpoints

## Current verified best

Release: [`joker-zero-flash-inf-blue-best-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-20261212)

This Release is explicitly labeled as the current best checkpoint, not merely the latest training
step. It was selected across every stage `best.pt` using mean final Ante first and Ante-8 win rate
as the tie-breaker.

```text
global step: 170,000,000
update: 4,250
mean final Ante: 9.59375
Ante-8 win rate: 75.0%
original SHA-256: f5cc6ec7934cf3054a9f4cbe8950ac0fc884ed7c2bde333b35a437a880131295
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
