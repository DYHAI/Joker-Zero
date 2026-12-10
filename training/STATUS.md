# Training status

- Run: `Six_Tranformer_Rep-v7-20261210`
- Started: 2026-12-10 23:05 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6-layer Loop Transformer, 8,290,072 parameters
- Hand capacity: 48 cards, 90 entity slots, 1,445 actions
- Muon/Adam LR: fixed `2e-3 / 1e-3` for all eight stages
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded progress: 160,000 / 300,000,000 decisions (update 4)
- Last recorded White-stage metrics: mean Ante 1.0004, mean rounds 0.0292, KL 0.00722,
  value ECE 0.00048
- Repository-run configuration SHA-256:
  `fdee69620483f823cbeb133c6bcdfccb671b69015740d9e54d3f32a346124da7`
- Active source-run configuration SHA-256:
  `369aa181be6d60d2fef26825a3c9e2bd046996a5580f333f0570ba30e3d5d43d`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ only because their `run_dir`
prefixes are `runs/...` and `../training/runs/...` respectively. All training and model
parameters are identical.
