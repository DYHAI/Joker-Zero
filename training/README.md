# Formal training

The checked-in `curriculum_config.json` is the exact configuration generated for:

```text
runs/Six_Tranformer_Rep-v9-dynamic-20261211
```

It records all eight stages, stake mixtures, deck lists, seeds, learning rates, entropy
coefficients, evaluation cadence, checkpoint cadence, and optimizer settings.

The 300M-step curriculum is:

```text
White   ->  10M
Red     ->  20M
Green   ->  30M
Black   ->  40M
Blue    ->  50M
Purple  ->  60M
Orange  ->  70M
Gold    -> 300M
```

All stages sample all 15 decks. White uses 100% White; every later stage uses 90% of its current
Stake plus 10% uniformly replayed earlier stakes. Gold therefore uses 90% Gold plus 10%
White-Orange.

The production optimizer uses PRNT's decaying Muon/Adam schedule:
`1e-3/5e-4` in White down to `1.25e-4/6.25e-5` in Purple-Gold.
Saved-state late-Ante replay and Boss Practice are disabled.

Fresh-machine requirements are Python 3.12, Rust 1.88+, `uv`, a C/C++ linker, network access for
the first dependency build, about 30 GB free disk, at least 32 GB RAM, and a 16 GB NVIDIA GPU for
the default microbatch 896 and 116-token worst case.

Active entities are compacted into `12/16/24/32/48/64/80/96/116` buckets before the transformer and
scattered back to fixed action slots. The dashboard reports active-token statistics and the
dynamic execution bucket in real time.

The live training directory is excluded from Git. It contains `latest.pt`, `best.pt`,
optimizer/EMA state, metrics, diagnostics, and stage manifests.

Completed-stage checkpoints and the latest in-progress stage checkpoint are published through
GitHub Releases. File names, steps, checksums, evaluation commands, and resume semantics are
documented in [`CHECKPOINTS.md`](CHECKPOINTS.md).

The current publication contains every final checkpoint through Orange at global step 70M. Gold
has no separate periodic checkpoint yet; it saves every 250 updates, so its first periodic
checkpoint is expected at 80M. The Orange final asset is therefore the latest safe resume point.
