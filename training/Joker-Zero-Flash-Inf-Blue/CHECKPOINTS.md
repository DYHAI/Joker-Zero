# Joker-Zero-Flash-Inf Blue checkpoints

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

The complete 300M final checkpoint will be appended after training finishes.
