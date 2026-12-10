# Formal training

The checked-in `curriculum_config.json` is the exact configuration generated for:

```text
runs/Six_Tranformer_Rep-v1-20261210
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

All stages sample all 15 decks. Gold uses 90% Gold Stake plus 10% uniformly replayed White-Orange
stakes.

The live training directory is excluded from Git. It contains `latest.pt`, `best.pt`,
optimizer/EMA state, metrics, diagnostics, and stage manifests.
