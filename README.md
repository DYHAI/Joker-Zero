# Joker-Zero

Joker-Zero is an independent, from-scratch reinforcement-learning project for Balatro. It
contains the audited `Six_Tranformer_Rep` model, the Rust vectorized environment, PPO curriculum,
evaluation tools, tests, and deployment tooling needed to reproduce the training run.

The current model trains all 15 standard decks across all eight stakes for a total of 300M
environment decisions.

## Inspiration and attribution

Joker-Zero is inspired by and builds on ideas from
[PRNT](https://github.com/njiedev/PRNT). We borrow parts of its Entity Transformer and
two-timescale PPO training approach, and reuse MIT-licensed engineering components. The
observation contract, semantic representation, action capacities, curriculum configuration,
audits, tuning, and current training run are independently developed for Joker-Zero.

Joker-Zero is not an official PRNT release, is not affiliated with the PRNT maintainers, and
does not claim to reproduce PRNT's published benchmark results.

### Key differences from PRNT

- **Looped depth:** six physical Entity blocks with a four-block recurrent core run twice,
  producing ten effective block applications without duplicating core parameters.
- **Expanded observation:** the legacy 272-value core is extended to 1,315 values, with a
  128-record public deck set and 32 ordered Tag records.
- **Richer Entity state:** 58 slots and 46 dynamic features per entity; Perishable, dynamic
  ability tables, To Do List targets, anti-boss history, and exact play previews are explicit.
- **Structured fusion:** dedicated deck-set, Blind-slot, ordered-Tag, Stake/Deck/Boss/context
  embeddings and FiLM conditioning replace a single flatten-and-project representation.
- **Semantic effects:** 28 effect dimensions model scoring, economy, copying, modification,
  randomization, synergy, targeting, and Perishable urgency.
- **All-deck curriculum:** all 15 decks advance through an eight-stage 300M-decision curriculum,
  ending with a 90/10 Gold-to-earlier-stake mix.
- **Measured tuning and reliability:** production microbatch benchmarking selected 1,536;
  White-stage LR is `1e-3 / 5e-4`; schema checks, capacity assertions, atomic saves, and strict
  live/eval loaders are used for reproducible training.

The full design comparison is in
[`grpo/docs/JOKER_ZERO_DESIGN.md`](grpo/docs/JOKER_ZERO_DESIGN.md).

## Model

- Six distinct Entity Transformer blocks: one prelude, four recurrent core blocks executed
  twice, and one coda.
- `d_model=256`, `n_heads=4`, `d_ff=672`, `d_subset=64`.
- 8,281,880 parameters.
- 1,315 global context values, including a 128-card public deck set and 32 ordered Tag records.
- 58 entity slots with 46 dynamic card features each.
- 637 x 16 exact legal-play score previews.
- 1,381 semantic actions.
- Two-timescale SMDP PPO with Muon/AdamW and EMA checkpoint selection.

The representation contract is documented in
[`grpo/docs/OBSERVATION_SEMANTICS.md`](grpo/docs/OBSERVATION_SEMANTICS.md). The formal training
protocol is in [`grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md`](grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md),
and the measured tuning study is in
[`grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md`](grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md).

## Reproduce

Requirements: Python 3.12, Rust 1.88+, `uv`, and an NVIDIA GPU for training.

```bash
cd grpo
uv sync
uv run pytest -q
```

Start the 300M-step curriculum:

```bash
./training/run.sh
```

The script creates `training/runs/Six_Tranformer_Rep-v1-20261210`. Checkpoints, run logs, and
evaluation output are intentionally excluded from Git and should be published separately.

## Evaluate

```bash
cd grpo
uv run python scripts/eval_matrix.py path/to/latest.pt --split DEV-500 --no-ema
```

The strict checkpoint loader rejects incompatible model, observation, or action schemas.

## Provenance

The training and simulation machinery originated from the MIT-licensed PRNT project and uses the
MIT-licensed `jackdaw-balatro` rules engine as its pinned Rust dependency. See `NOTICE.md`.

Balatro is a game by LocalThunk/Playstack. Joker-Zero is an independent research project and is
not affiliated with or endorsed by them.
