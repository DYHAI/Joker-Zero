# Golden continuation checkpoints

## First immutable checkpoint

Release:
[`joker-zero-flash-inf-blue-golden-first-1480m-20261217`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-golden-first-1480m-20261217)

```text
absolute global step: 1,480,000,000
update: 37,000
added Golden decisions: 8,000,000
policy: EMA
parameters: 5,182,104
original SHA-256: b68489508f6fcb22ae8e97878ef8aa983065d064592ef95622ef04975eb5ef65
```

This checkpoint was saved at the first update-aligned evaluation point after continuation. The
Release includes the complete checkpoint, nine 8 MiB parts, checksums, the exact Golden curriculum,
stage/model configuration, strict-load metadata and inference command, plus the eight-Stake
TEST-256 evaluation, the 1.472B baseline and their per-Stake comparison.

### Blue-deck endless TEST-256

| Stake | Win rate | Δ vs 1.472B |
| --- | ---: | ---: |
| White | 93.36% | -0.78 pp |
| Red | 85.16% | -3.91 pp |
| Green | 66.02% | +6.25 pp |
| Black | 52.73% | +35.94 pp |
| Blue | 42.58% | +39.45 pp |
| Purple | 21.48% | +5.47 pp |
| Orange | 15.23% | +7.42 pp |
| Gold | 6.64% | +4.30 pp |

Download and verify the complete checkpoint:

```bash
gh release download joker-zero-flash-inf-blue-golden-first-1480m-20261217 \
  --repo DYHAI/Joker-Zero \
  --dir golden-first-1480m \
  --pattern 'Joker-Zero-Flash-Inf-Blue-Golden-step-1480000000.pt'

cd golden-first-1480m
sha256sum Joker-Zero-Flash-Inf-Blue-Golden-step-1480000000.pt
```
