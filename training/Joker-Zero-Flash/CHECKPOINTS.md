# Joker-Zero-Flash stage checkpoints

Release: [`flash-v1-stage-checkpoints-20261211`](https://github.com/DYHAI/Joker-Zero/releases/tag/flash-v1-stage-checkpoints-20261211)

Every checkpoint is a resumable final-stage checkpoint containing the policy, EMA, Muon and
AdamW state, training step, update index, evaluation state, LR-warmup state, and strict model /
observation / action metadata.

## Published stages

| Stage | Global step | Release asset | SHA-256 |
| --- | ---: | --- | --- |
| White | 20M | `Joker-Zero-Flash-white-final-step-020000000.pt` | `0c9b895559b4cd5e9d0634f5bd38c98ced1c5d7e487e55a589217934b33d144c` |
| Red | 40M | `Joker-Zero-Flash-red-final-step-040000000.pt` | `d77630467c9fb2773cdacd9db2fa7cc0ba2a90e9a22f1851aca6355237dfe0dd` |
| Green | 60M | `Joker-Zero-Flash-green-final-step-060000000.pt` | `abf52e7d85ef478f9b5f145012850eac101d3c53d51d4eb353a6e71dc135470a` |
| Black | 80M | `Joker-Zero-Flash-black-final-step-080000000.pt` | `4fccd04763aaf62f7678db50cb904588098d1d333532cf6693000f07bac6df0e` |
| Blue | 100M | `Joker-Zero-Flash-blue-final-step-100000000.pt` | `eb19f5fae7ffae3772d46a2fdb476a1c019374566387eaa0dbb7c2c212c40300` |

The release also contains `CHECKPOINT_SHA256SUMS.txt`.

## Download and verify

```bash
gh release download flash-v1-stage-checkpoints-20261211 \
  --repo DYHAI/Joker-Zero \
  --dir flash-checkpoints

cd flash-checkpoints
sha256sum -c CHECKPOINT_SHA256SUMS.txt
```

## Future stages

Purple (120M), Orange (140M), and Gold (300M) final checkpoints will be added to the same release
after each stage completes and its checkpoint has been validated.
