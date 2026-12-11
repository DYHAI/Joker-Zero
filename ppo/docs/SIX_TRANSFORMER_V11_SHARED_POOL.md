# Six Transformer v11 shared entity pool

## Change

v11 removes the fixed observation slices for Hand, Joker, Consumable, Shop, Voucher, Booster, and
Pack. There is one 255-position entity pool. The encoder packs active entities contiguously by
kind, and `tok_kind` determines their semantic type.

This means the model does not reserve inherited Hand/Joker/Consumable/Shop slices in every
state. Perkeo-generated Negative consumables, shop candidates, Voucher Tags, Boosters, and pack
choices all consume the same pool as Jokers and Hand cards, up to the configured safety bound.

## Action contract

The flat action space is 4,090. Entity actions use an action-type by runtime-token pointer:

- buy shop card
- buy and use
- redeem voucher
- open booster
- pick pack card
- sell Joker
- sell consumable
- use consumable
- target hand card
- swap Joker right
- swap hand right

The action mask and model head use the same action-major layout. Token indices are decoded against
the current packed-token counts, not against a global zone offset. The final audit removed the
last legacy `6 shop / 33 voucher / 4 booster / 6 pack` guards from both Rust masking and the live
BalatroBot filter. Every currently legal local index is mapped from its actual runtime area size.

## Buckets and microbatches

The execution buckets remain:

```text
12 / 16 / 24 / 32 / 48 / 64 / 80 / 96 / 116 / 128 / 160 / 192 / 224 / 256
```

The corresponding production microbatch sizes are:

```text
896 / 896 / 896 / 896 / 896 / 768 / 640 / 512 / 512 / 448 / 256 / 160 / 112 / 80
```

PPO groups each minibatch by exact execution bucket before slicing it into microbatches. The
remaining 255-position capacity is a configured safety bound, not a mathematical limit of the
Balatro rules. Any future state exceeding it fails loudly rather than being silently truncated.

## Representation audit

The public `player_view` audit also added:

- all 20 challenge categories plus the no-challenge case;
- `win_ante`, `won`, total run hands played, and `bankrupt_at`;
- all 12 poker-hand visibility flags;
- cumulative Tarot/Planet/Spectral/Tarot-Planet/All usage, which directly drives Fortune Teller;
- the active Blind's `boss` flag;
- last-play presence, played/scoring/event counts, and starting level;
- a 255-record public deck set instead of 128 records.

The global vector is now 2,284 values: 435 core values, `255 x 7` deck records, and 64 ordered
held Tags. Entity tokens remain 88 floats. The production model has 7,921,368 parameters.
