# Joker-Zero-Flash-Inf checkpoints

Release: [`flash-inf-checkpoints-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/flash-inf-checkpoints-20261212)

## Flash initialization checkpoint

```text
global step: 122,520,000
update: 3,063
original SHA-256: b9d53c5443d0c4c3b70e90368e946015fe43df5d8bc59a17fc0cc3751318d4a7
```

GitHub's single-file upload repeatedly timed out for this 70.6 MiB file, so the Release stores nine
8 MiB parts. Download every part plus `SHA256SUMS.txt` and `COMBINE.txt`, then reconstruct:

```bash
cat Joker-Zero-Flash-orange-paused-step-122520000.pt.part-* \
  > Joker-Zero-Flash-orange-paused-step-122520000.pt
sha256sum -c SHA256SUMS.txt
```

`CHECKPOINTS.md` will be updated with stage-final and periodic Inf checkpoints as training
progresses.
