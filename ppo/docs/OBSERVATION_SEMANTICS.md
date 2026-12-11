# Semantic P0 observation contract

The `Six_Tranformer_Rep` policy receives fixed-capacity arrays written by `balatro-fast`. The
contract is intentionally about **public player information**, not the complete simulator state:
unseen deck order, RNG streams, face-down identities, and event-local mutation flags must remain
hidden.

## Input channels

| Channel | Shape per environment | Consumer |
| --- | --- | --- |
| `global_feats` | `1315 float32` | scalar context, a 128-slot deck set, and ordered Tag records |
| `tok_valid` | `255 bool` | key-padding mask and pointer-action validity |
| `tok_kind` | `255 int16` | entity-kind embedding |
| `tok_center` | `255 int16` | center embedding plus static content projection |
| `tok_slot` | `255 int16` | ordered Joker slot only; Hand is treated as a set |
| `tok_feats` | `255 x 46 float32` | dynamic card projection plus semantic effect tags |
| `play_previews` | `637 x 16 float32` | exact play-subset scoring head |
| `action_mask` | `3451 bool` | strict legal-action masking |

Both the global vector and every token-feature column participate in a gradient of the policy and
value heads. A regression test verifies this rather than relying on visual inspection.
The encoder also asserts that every entity zone fits its fixed capacity; a legal state can never
be silently truncated.

Production v10 dynamic training uses observation schema v9 and compacts the active entities before
every forward:

```text
1 Global Token + active entities, padded to a fixed bucket
```

Buckets are `12, 16, 24, 32, 48, 64, 80, 96, 116, 128, 160, 192, 224, 256`. Trunk outputs are
scattered back to the fixed 255 entity slots before action heads run. A 256-token sequence is the
supported worst case. Legal per-run Negative/Joker growth above this configured capacity remains
an explicit overflow condition rather than being silently truncated.

## Global feature blocks

The first 272 values retain the AlphaDefect-compatible layout. In particular, `256:272` is the
15-deck one-hot plus fallback, and indices `0:7` are the phase one-hot.

Indices `272:387` add public context that was absent from the legacy block:

| Index | Meaning |
| ---: | --- |
| 272 | interest per five dollars, scaled |
| 273 | shop discount percent |
| 274 | inflation |
| 275 | rental rate |
| 276 | unused discards |
| 277 | base reroll cost |
| 278 | starting deck size |
| 279 | pack size |
| 280 | Ectoplasm hand-size penalty counter |
| 281 | maximum shop Jokers |
| 282 | first Buffoon Pack already generated |
| 283 | Boss Blind was rerolled |
| 284-285 | pending next-round hands/discards |
| 286 | current reroll-cost increase |
| 287 | Jokers purchased this shop |
| 288-299 | one-hot last completed poker hand |
| 300 | at least one hand has been completed |
| 301-305 | open pack type: Arcana, Celestial, Spectral, Standard, Buffoon |
| 306 | current blind triggered |
| 307 | current blind prepped |
| 308-309 | blind-imposed discard/hand subtraction |
| 310-311 | current blind multiplier/dollar effect |
| 312-314 | Small/Big/Boss Blind choice IDs |
| 315-317 | Small/Big/Boss Blind select states |
| 318-320 | Small/Big/Boss Blind chip targets |
| 321-323 | Small/Big/Boss Blind skip Tags |
| 324-326 | Orbital Tag target hand for each Blind |
| 327-378 | remaining rank x suit card counts (52 base-card cells) |
| 379-384 | last hand score: chips, mult, total, dollars, presence, debuff |
| 385-386 | draw-pile and discard-pile sizes |

Indices `387:1283` are a canonical 128-slot deck set. Each seven-float record contains:

| Slot | Meaning |
| ---: | --- |
| 0 | valid deck-view card |
| 1 | base card identity |
| 2 | enhancement center |
| 3 | edition |
| 4 | seal |
| 5 | permanent bonus |
| 6 | remaining in the draw distribution |

Records are sorted before encoding, so hidden draw-pile order is not observable. The model fuses
this set through a masked, permutation-invariant deck encoder rather than a dense projection of
the flattened layout.

Indices `1283:1315` preserve up to 32 held Tags in trigger order. Tag identity uses the same
embedding table as the BlindSelect Tags, while the raw ordered records also remain available.

## Card feature blocks

Indices `0:29` retain the original visible-card, enhancement, edition, seal, economy, and scoring
summary fields. The audit changed the remaining features so that no strategic value is overwritten:

| Index | Meaning |
| ---: | --- |
| 29-31 | all three numeric `ability.extra` table values, independently |
| 32 | active runtime tally (Temperance/Invisible/Yorick/Loyalty), selected by center semantics |
| 33 | Perishable remaining rounds, normalized by the run's configured duration |
| 34 | current To Do List target hand |
| 35 | accumulated `extra_value` |
| 36-39 | held-card/round conditioning multipliers and dollar probabilities |
| 40 | card was played this ante |
| 41-45 | separate `mult`, `t_mult`, `t_chips`, `bonus`, and `perma_bonus` |

All fields after the early return for a face-down card are hidden. Visible shape, forced selection,
sellability, shaking, target selection, and face-down status remain available through the public
prefix.

## Perishable lifecycle

Perishable uses two independent features:

- `tok_feats[..., 19]` is `1` whenever the sticker exists, including after expiry.
- `tok_feats[..., 33]` is `tally / perishable_rounds`; it is `0` when the sticker is absent or the
  countdown has reached zero.

Therefore an exhausted Perishable is distinguishable from a card that never had the sticker. The
semantic layer additionally exposes `perishable_urgency` when the remaining countdown is at most
one round. Face-down cards force all semantic effects to zero.

The Rust engine decrements Perishable after a completed round. At `5` it survives four completed
rounds, reaches `1`, then the next completed round sets it to `0`, applies a permanent debuff, and
removes the Joker's passive effects. The serialized value is part of live-shadow synchronization.

## Deliberate exclusions

The observation is lossless over public, decision-relevant fields; it is not a serialization of
the full game state. It deliberately excludes:

- unseen draw-pile order and future RNG outcomes;
- face-down rank, suit, center, stickers, ability values, and static effects;
- render-only labels, animation timestamps, and card `sort_id`;
- transient within-step flags that are fully resolved before the next decision;
- derived fields already exactly recoverable from their source fields.

The audit covered the engine's `jackdaw.player_view/1` output. Its phase, run, scalar game state,
current round, three BlindSelect choices, active Blind, hand levels, vouchers, ordered held Tags,
hand/Jokers/consumables, shop, pack, exact public deck-view set, and last-score summary all feed
the model. The following presentation/history outputs are not separate inputs:

- keyed card view IDs, which exist to track identity across the UI;
- the per-event `last_play` trace, whose future-relevant result is already summarized;
- cumulative consumable-usage counters, which do not alter future transitions;
- the transient `play` animation area, which contains no decision state at action boundaries.

The hidden-resampling test checks byte-for-byte equality of every observation channel after deck
and RNG resampling, so these exclusions do not become accidental leakage channels.

The Rust extension exports both feature-name lists, and the Python model consumes those exact
names. The lists are copied into checkpoint metadata, so a schema change cannot be resumed under
an older model by accident.
