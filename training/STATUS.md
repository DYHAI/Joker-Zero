# Training status

- Run: `Six_Tranformer_Rep-v6-20261210`
- Started: 2026-12-10 22:23 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6-layer Loop Transformer, 8,283,928 parameters
- Hand capacity: 24 cards, 66 entity slots, 1,397 actions
- Muon/Adam LR: fixed `2e-3 / 1e-3` for all eight stages
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Audit restart: resumed from the v6-local checkpoint at 1.04M after disabling plateau LR decay
- Last recorded progress: 2,360,000 / 300,000,000 decisions (update 59)
- Last recorded White-stage metrics: mean Ante 4.20, mean rounds 11.62, KL 0.0040,
  value ECE 0.030
- Repository-run configuration SHA-256:
  `49963d58f23c9c404312358bdfe641aceafc4bac1a9e2249c30976d59af9c829`
- Active source-run configuration SHA-256:
  `0d25dc7bcfe231c20b6130182dbe7c35fa90182861cdfab28b906929cf4c475b`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ only because their `run_dir`
prefixes are `runs/...` and `../training/runs/...` respectively. All training and model
parameters are identical.
