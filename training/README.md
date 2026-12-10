# Formal training

The checked-in `curriculum_config.json` is the exact configuration generated for:

```text
runs/Six_Tranformer_Rep-v5-20261210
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

The White-stage production learning rate selected after the 24-slot sweep is
Muon/Adam `2e-3 / 1e-3`. This point gave substantially faster early curriculum progress than
`1e-3 / 5e-4`, while retaining materially better value calibration than the faster 2.4e-3 and
2.8e-3 arms.

The live training directory is excluded from Git. It contains `latest.pt`, `best.pt`,
optimizer/EMA state, metrics, diagnostics, and stage manifests.
