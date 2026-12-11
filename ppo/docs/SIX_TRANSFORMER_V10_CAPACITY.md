# Six Transformer v10 capacity and bucket scheduling

## Motivation

Balatro does not impose a small global cap on Negative consumables. Perkeo can copy a consumable
as Negative and Negative copies expand capacity; Blueprint and Brainstorm can duplicate Perkeo's
end-of-shop trigger. The former six-consumable slot therefore caused a valid Gold-stage state to
fail the lossless observation assertion.

v10 removes the fixed six-consumable action slice and raises the configured semantic capacity to
255 entity slots plus one Global Token.

## Token layout

| Zone | Offset | Capacity |
| --- | ---: | ---: |
| Hand | 0 | 48 |
| Joker | 48 | 32 |
| Consumable | 80 | 126 |
| Shop card | 206 | 6 |
| Voucher | 212 | 33 |
| Booster | 245 | 4 |
| Pack card | 249 | 6 |
| Total entity slots | | **255** |
| With Global Token | | **256** |

The existing execution buckets remain as a prefix:

```text
12 / 16 / 24 / 32 / 48 / 64 / 80 / 96 / 116
```

Long-tail buckets are appended:

```text
128 / 160 / 192 / 224 / 256
```

Active entities are compacted into the smallest bucket that fits before any transformer block or
semantic pairwise computation. Trunk outputs are scattered back to canonical entity positions for
the policy heads. This keeps frequent 12-48 token decisions small.

## Unified entity action pointer

v10 replaces separate fixed shop/Joker/consumable ranges with an action-type by global-token
matrix. The eight action types are:

1. buy shop card
2. buy and use
3. redeem voucher
4. open booster
5. pick pack card
6. sell Joker
7. sell consumable
8. use consumable

The flat action space is 3,451 IDs. A single pointer head scores every active entity for all eight
action types, and the exact legality mask disables combinations whose entity kind or phase does
not match.

## Per-bucket microbatch

The production schedule was measured on an NVIDIA RTX 5060 Ti 16 GB:

| Bucket | Microbatch |
| ---: | ---: |
| 12 | 896 |
| 16 | 896 |
| 24 | 896 |
| 32 | 896 |
| 48 | 896 |
| 64 | 768 |
| 80 | 640 |
| 96 | 512 |
| 116 | 512 |
| 128 | 448 |
| 160 | 256 |
| 192 | 160 |
| 224 | 112 |
| 256 | 80 |

PPO first groups each minibatch by exact execution bucket, then slices each group by its own
microbatch size. Gradient accumulation still covers the complete 8,192-sample minibatch, so the
optimizer update remains one PPO minibatch.

Representative measurements:

| Active sequence | Microbatch | Peak allocated GiB |
| ---: | ---: | ---: |
| 12 | 896 | 3.79 compiled |
| 48 | 896 | 11.59 |
| 80 | 640 | 12.51 |
| 116 | 512 | 14.12 |
| 128 | 448 | 13.61 |
| 160 | 256 | 9.82 |
| 192 | 160 | 7.51 |
| 224 | 112 | 6.28 |
| 256 | 80 | 5.26 |

The initial formal v10 updates, after torch compilation, ran at roughly 2,950-3,100 environment
decisions per second. The initial compilation update is excluded from that range.

## Overflow contract

255 is a configured model capacity, not a claim that vanilla Balatro mathematically bounds
Negative-card growth. The Rust encoder still fails loudly if a future state exceeds a configured
zone. It never silently truncates tokens or legal actions. Increasing the capacity again requires
a new observation/action schema and a new from-scratch checkpoint.
