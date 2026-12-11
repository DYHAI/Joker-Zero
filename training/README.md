# Formal training

Joker-Zero-Flash has an independent run/config folder at
[`Joker-Zero-Flash/`](Joker-Zero-Flash/) and is the current first-pass training branch. The
original Joker-Zero configuration below remains unchanged and can be resumed independently.

Joker-Zero-Flash-Inf has two independent profiles. The earlier 15-deck continuation stopped at
10.88M decisions. The current formal profile is
[`Joker-Zero-Flash-Inf-Blue/`](Joker-Zero-Flash-Inf-Blue/): Blue deck only, White stake, endless,
300M decisions from random initialization, original PRNT LR decay, and dense normalized
score-progress shaping.

The checked-in `curriculum_config.json` is the exact configuration generated for:

```text
../training/runs/Six_Tranformer_Rep-v11-shared-20261211
```

It records all eight stages, stake mixtures, deck lists, seeds, learning rates, entropy
coefficients, evaluation cadence, checkpoint cadence, and optimizer settings.

The 300M-step curriculum is:

```text
White   ->  20M
Red     ->  40M
Green   ->  60M
Black   ->  80M
Blue    -> 100M
Purple  -> 120M
Orange  -> 140M
Gold    -> 300M
```

The first seven stages each add 20M decisions (140M total). Gold adds the remaining 160M.

All stages sample all 15 decks. White uses 100% White; every later stage uses 90% of its current
Stake plus 10% uniformly replayed earlier stakes. Gold therefore uses 90% Gold plus 10%
White-Orange.

The production optimizer uses PRNT's decaying Muon/Adam schedule:
`1e-3/5e-4` in White down to `1.25e-4/6.25e-5` in Purple-Gold. Every stage starts with one zero-LR
update and then ramps through 5/10/.../90/95/100% of its target rate.
Saved-state late-Ante replay and Boss Practice are disabled.

Fresh-machine requirements are Python 3.12, Rust 1.88+, `uv`, a C/C++ linker, network access for
the first dependency build, about 30 GB free disk, at least 32 GB RAM, and a 16 GB NVIDIA GPU for
the measured v11 microbatch schedule. The 255-slot entity pool is shared dynamically; Hand,
Joker, Consumable, Shop, Voucher, Booster, and Pack are not preallocated into fixed slices.

Active entities are compacted into `12/16/24/32/48/64/80/96/116/128/160/192/224/256` buckets
before the transformer. Inventory actions use a shared action-type by global-token pointer. The
microbatch schedule is `896,896,896,896,896,768,640,512,512,448,256,160,112,80` in matching
bucket order.

Every stage, including White, uses a zero-LR update followed by a twenty-increment linear warmup to
the stage's configured Muon/Adam rate. A same-stage resume preserves warmup progress; a new stage
resets it.

Each DEV-500 evaluation records per-deck win rate/CI/wins/seeds/mean Ante/max Ante/mean rounds in
flat `eval_deck_*` metric keys and in the nested `evaluation.per_deck` diagnostics object.

The live training directory is excluded from Git. It contains `latest.pt`, `best.pt`,
optimizer/EMA state, metrics, diagnostics, and stage manifests.

Completed-stage checkpoints and the latest in-progress stage checkpoint are published through
GitHub Releases. File names, steps, checksums, evaluation commands, and resume semantics are
documented in [`CHECKPOINTS.md`](CHECKPOINTS.md).

The v9 Release remains the historical publication through the Orange 70M checkpoint. The active
v11 run is a new schema and must not resume from v9 or v10 weights.
