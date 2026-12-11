# Joker-Zero v11 observation contract

The `Six_Tranformer_Rep` policy receives arrays written directly by `balatro-fast`. The contract
covers every decision-relevant field in the pinned engine's public
`jackdaw.player_view/1` output while excluding hidden deck order, RNG state, future shop
contents, face-down identities, and presentation-only identifiers.

## Input channels

| Channel | Shape per environment | Consumer |
| --- | --- | --- |
| `global_feats` | `2284 float32` | scalar context, a 255-record public deck set, and 64 ordered held-Tag records |
| `tok_valid` | `255 bool` | active-entity mask and shared pointer-action validity |
| `tok_kind` | `255 int16` | entity-kind embedding and type-relation bias |
| `tok_center` | `255 int16` | center embedding plus static content projection |
| `tok_slot` | `255 int16` | Joker trigger order only; Hand is a set |
| `tok_feats` | `255 x 88 float32` | dynamic card projection and semantic effect tags |
| `play_previews` | `637 x 16 float32` | exact legal play-subset scoring previews |
| `action_mask` | `4090 bool` | exact Rust legality mask |

All channels participate in a gradient regression test. The encoder fails loudly on an
observation overflow or an unresolved Play-area card instead of truncating silently.

## Shared entity pool

There are no preallocated Hand, Joker, Consumable, Shop, Voucher, Booster, or Pack slices. Active
entities are packed contiguously and their type comes from `tok_kind`. Hand cards remain first so
the ten-card subset window keeps its existing local indices. Jokers retain their local trigger
order; every other kind is treated as an unordered entity set.

The configured capacity is 255 active entities. It is shared across every entity kind rather
than divided into legacy zones. The action contract is:

```text
637 play + 637 discard + 9 meta
+ 11 entity action types x 255 runtime-token pointers
+ target confirm/cancel
= 4090 actions
```

Entity action IDs use action-type-major order:
`action_type * MAX_TOKENS + runtime_token_index`.

## Dynamic execution buckets

The transformer observes one Global Token plus the active entity tokens, padded to:

```text
12 / 16 / 24 / 32 / 48 / 64 / 80 / 96 / 116 / 128 / 160 / 192 / 224 / 256
```

PPO groups each minibatch by exact bucket before gradient accumulation. Measured production
microbatches on the 16 GiB target GPU are:

```text
896 / 896 / 896 / 896 / 896 / 768 / 640 / 512 / 512 / 448 / 256 / 160 / 112 / 80
```

On the RTX 5060 Ti used for final verification, the compiled 12-token path ran at about
8,510 states/s with 3.8 GiB reserved, while the 116-token path ran at about 937 states/s with
8.7 GiB reserved. The 256-token worst-case path used about 3.1 GiB reserved at microbatch 80.

## Global layout

The global vector is split as follows:

| Range | Meaning |
| --- | --- |
| `0:272` | AlphaDefect-compatible scalar, deck, economy, hand-level, and score layout |
| `272:387` | v10 public context and the three BlindSelect choices |
| `387:408` | Challenge category: no challenge plus the 20 pinned engine challenges |
| `408:412` | `win_ante`, `won`, total `hands_played`, and `bankrupt_at` |
| `412:424` | `visible` flag for each of the 12 poker hands |
| `424:429` | Cumulative consumable usage: Tarot, Planet, Spectral, Tarot/Planet, All |
| `429` | Active Blind's public `boss` flag |
| `430:435` | Last play: presence, played/scoring/event counts, and starting level |
| `435:2220` | Canonical 255-record public deck-view set |
| `2220:2284` | 64 ordered held-Tag records |

The pre-existing `272:387` block contains economy rates, current rerolls, all three Blind
choices, states, chip targets, Tags, Orbital targets, held Boss mutations, exact poker-hand
levels, vouchers, the unseen-card multiset, shop/pack context, deck one-hot, and last-score
summary. The three Blind slots are not left to the ordered interpretation of one scalar: the
model decodes each choice, state, Tag, and Orbital hand into dedicated categorical embeddings.

### Public deck set

Each seven-float deck record contains:

| Slot | Meaning |
| ---: | --- |
| 0 | valid public deck-view card |
| 1 | base card identity |
| 2 | enhancement center |
| 3 | edition |
| 4 | seal |
| 5 | permanent bonus |
| 6 | counts as remaining in the deck view |

The set includes draw pile, discard pile, hand, and resolving public card records exactly as the
public deck view does. It is sorted before encoding, so hidden pile order is not observable. The
model uses a masked permutation-invariant set encoder, not a dense positional projection.

The configured deck-record bound is 255. A legal state beyond that bound fails before training;
it is never silently truncated. Raising the bound changes `D_GLOBAL`, checkpoint schema, and the
global encoder size, so it requires a new run.

### Card-token features

The 88 dynamic features cover:

- face-down, forced, sellable, shaking, target-selected, and visible card shape;
- rank, suit, nominal value, face-card status, Stone, enhancement, edition, seal, and debuff;
- Eternal, Perishable, Rental, and pinned stickers;
- cost, sell value, affordability, and the 25-dollar reserve check;
- all three numeric `ability.extra` table values;
- independent `mult`, `t_mult`, `t_chips`, `bonus`, `perma_bonus`, held Mult/XMult, dollar
  probabilities, extra value, current hand type, size modifiers, and creation-time history;
- Invisible, Yorick, Loyalty, Caino, Tally, played-this-ante, Coupon, permanent-debuff,
  queued-Negative-removal, and runtime flags;
- one-hot rank, suit, enhancement, and seal categories, retained alongside normalized values.

Face-down cards expose only fields also present in `player_view`: shape, sellable state, shaking,
and forced selection. Their center, stickers, and ability values are zeroed.

## Perishable semantics

Perishable presence and remaining rounds are separate:

- feature 19 is one whenever the sticker exists, including after expiry;
- feature 33 is `perish_tally / perishable_rounds`.

An expired, permanently debuffed Joker therefore remains distinguishable from a card that never
had the sticker. The semantic effect layer additionally exposes Perishable urgency.

## Public player-view audit

The following `player_view` groups are represented:

- run, challenge, stake, deck, win target, win state, economy, slots, probabilities, history,
  current round, shop/reroll state, BlindSelect status, and active Boss mutations;
- all twelve hand levels and visibility flags;
- all held vouchers, ordered held Tags, and cumulative consumable-usage totals;
- Hand, Joker, Consumable, Shop, Booster, Pack, and deck-view card records;
- active Blind behavior, three Blind choices, skip Tags, and Orbital hand targets;
- last score, and a summary of the last play trace.

Scoring trace recording is explicitly enabled on fresh, reset and restored environments, so the
last-play presence, played/scoring/event counts and starting level are populated rather than
remaining zero. The trace lives beside the run and does not alter snapshots, actions or rewards.

The following are deliberate exclusions:

- opaque keyed card IDs, which are UI tracking handles rather than gameplay attributes;
- hidden draw-pile order, RNG streams, and future shop/pack contents;
- face-down rank, suit, center, stickers, and ability contents;
- per-event scoring animation detail; its future-relevant result is represented by the complete
  last-score summary plus the recorded last-play counts and level;
- the transient Play animation area, which must resolve before an action-boundary observation.

These exclusions are covered by hidden-state resampling tests that require byte-identical inputs.
