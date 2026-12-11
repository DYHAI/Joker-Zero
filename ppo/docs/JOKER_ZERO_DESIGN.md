# Joker-Zero design and differences from PRNT

Joker-Zero is inspired by PRNT and borrows selected Entity Transformer, two-timescale PPO, and
engineering ideas from it. The following are the concrete differences of this repository. They
describe this implementation, not claims about every historical or experimental PRNT branch.

## 1. Looped six-block Entity Transformer

PRNT's published all-deck model is a compact four-layer Entity Transformer. Joker-Zero uses six
distinct blocks and reuses a recurrent core:

```text
1 prelude + (4 recurrent core blocks x 2) + 1 coda = 10 effective block applications
```

The prelude and coda run once. The four core blocks share parameters across the second pass, and
half the prelude representation is re-injected before the loop. This increases effective depth
and iterative relational processing without allocating a second copy of the core.

Every physical block also receives:

- its own FiLM modulation from run context;
- source/target entity-type relation bias;
- Joker-order relation bias;
- token-dependent semantic effect Q/K bias.

The parameter-shared core is the key distinction from simply stacking more independently
parameterized layers.

## 2. A substantially larger public observation

The first 272 global values retain the PRNT/AlphaDefect-compatible core. Joker-Zero extends the
contract to 2,284 values:

- 272 legacy-compatible global values;
- 163 appended public context values;
- a 255-record x 7-feature complete public deck-view set;
- 64 ordered held-Tag records.

The appended context includes:

- previous-hand result and score summary;
- economic rates, discount, inflation, rent, and reroll history;
- all three Blind choices, states, chip targets, Tags, and Orbital targets;
- the complete remaining rank x suit multiset;
- draw-pile and discard-pile sizes;
- Boss-trigger, prepped, subtraction, multiplier, and dollar effects.
- challenge, win state, total hands played, bankruptcy line, and hand visibility;
- cumulative consumable usage, including the Tarot counter used by Fortune Teller;
- last-play count and level summary.

### Entity observations

Joker-Zero uses one shared 255-slot v11 capacity and 88 dynamic card features. Active entities
are compacted into fixed execution buckets before the transformer trunk and scattered back to
their original runtime positions before action heads. Rust action masks and the live BalatroBot
filter derive every local index from the actual current area size, with no inherited shop,
Voucher, Booster, or Pack cap.

Important dynamic card fields that are explicit in Joker-Zero include:

- Perishable presence, remaining rounds, and urgency;
- all three numeric `ability.extra` values without field overlap;
- To Do List's current target;
- `played_this_ante` for The Pillar and related rules;
- independent `mult`, `t_mult`, `t_chips`, `bonus`, and `perma_bonus`;
- hold-card, probability-dollar, Invisible, Yorick, and Loyalty runtime counts;
- exact play-subset preview scores from the leak-free Rust engine.

## 3. Structured fusion instead of flatten-and-project

Joker-Zero keeps semantic structure through specialized encoders:

- **Deck set encoder:** each public deck record is embedded independently, then fused with
  masked sum pooling. This preserves the deck as a multiset and keeps rare enhanced cards from
  being diluted by mean pooling.
- **Blind slot encoder:** each Small/Big/Boss slot combines choice, state, Tag, Orbital target,
  and slot position through a nonlinear per-slot encoder.
- **Ordered Tag encoder:** each held Tag combines identity and position embeddings before a
  masked slot encoder, preserving trigger order.
- **Context embeddings:** Stake, Deck, Boss, target center, and last Tarot/Planet have dedicated
  categorical embeddings.
- **FiLM conditioning:** learned run context modulates the global token in every Transformer
  block while the zero-initialized adapters preserve the original initialization.
- **Hand/Joker structure:** Hand is a set with no relative-order bias; Joker order is retained
  because Blueprint, Brainstorm, and trigger-order effects depend on it.

## 4. Semantic effect representation

Joker-Zero exposes 28 public semantic dimensions, including:

- scoring/XMult, retriggers, economy, copying, deck manipulation, hand size;
- enhancement, seal, edition, rental, Perishable, Eternal;
- consumable/Tarot/Planet/Spectral behavior;
- modification/conversion/randomization and rule bending;
- shop-Joker and shop-Hand synergy;
- targeting and enhancement gates;
- explicit Perishable urgency.

Static tags use stable center keys and are validated against the pinned engine catalog. Dynamic
state is admitted only for face-up cards. Face-down effects are zeroed to preserve zero leakage.

Randomization coverage includes Space Joker, 8 Ball, Business Card, Hallucination, Oops! All 6s,
Lucky/Glass cards, and Wheel of Fortune in addition to data-detected odds fields.

## 5. All-deck eight-stage curriculum

The formal curriculum trains one model from scratch for all 15 decks:

| Stage | Stake | Train until |
| --- | --- | ---: |
| White | 100% White | 20M decisions |
| Red | 90% Red + 10% White | 40M |
| Green | 90% Green + 10% White/Red | 60M |
| Black | 90% Black + 10% White-Green | 80M |
| Blue | 90% Blue + 10% White-Black | 100M |
| Purple | 90% Purple + 10% White-Blue | 120M |
| Orange | 90% Orange + 10% White-Purple | 140M |
| Gold | 90% Gold + 10% easier stakes | 300M |

The first seven stages each add 20M decisions (140M total); Gold adds 160M to finish at 300M.
Every stage samples all 15 decks, and each stage resumes from the immediately preceding stage's
`latest.pt`. Learning rates follow PRNT's decaying schedule, and saved-state late-Ante replay
remains disabled.

## 6. Reliability and reproducibility work

Joker-Zero adds or hardens:

- strict observation/action/model schema versioning in checkpoints;
- atomic checkpoint writes with fsync;
- capacity assertions instead of silent slot truncation;
- a shared Rust source of truth for action and token offsets;
- live/replay evaluators using the same strict checkpoint loader as training;
- a 4,090-action space backed by an action-type by runtime-token pointer;
- active-token bucket shapes
  `12/16/24/32/48/64/80/96/116/128/160/192/224/256` with fixed-slot scatter;
- full public deck and Tag-set preservation;
- hidden deck/RNG resampling tests that require byte-identical observations;
- three consecutive full regression runs before formal training.

## 7. Measured tuning

Production-shape tuning selected:

- microbatch is selected per execution bucket, from 896 for small buckets down to 80 for the
  256-token bucket;
- PRNT Muon/Adam schedule `1e-3/5e-4` through `1.25e-4/6.25e-5`;
- tactical/macro entropy `0.003 / 0.004`;
- target KL `0.025`;
- PPO 2 epochs, minibatch 8,192;
- 160 environments, 250 rollout steps, 40,000 decisions/update.

The previous v7 configuration completed a 1.28M-decision boundary regression before exposing a
shop with more than eight Voucher candidates. The v8 capacity and safe restart are documented in
`SIX_TRANSFORMER_TUNING_20261210.md`.

The final v11 verification measured compiled PPO paths from about 8,510 states/s on the 12-token
bucket to about 937 states/s on the 116-token bucket. Peak reserved memory was 8.7 GiB for
microbatch 512 at 116 tokens and 3.1 GiB for microbatch 80 at the 256-token worst case.

Every curriculum stage now performs a zero-LR update followed by a twenty-step linear warmup to
that stage's scheduled learning rate. Stage resumes preserve the remaining warmup; crossing a
stage boundary resets it.
