# Training status

- Run: `Six_Tranformer_Rep-v9-20261211`
- Started: 2026-12-11 00:22 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6 physical Loop Transformer blocks, 10 effective block passes, 8,290,072 params
- Observation schema: v8
- Model release: v9
- Fixed sequence: `1 Global + 115 entities = 116` Token on every forward
- Voucher capacity: one shop slot plus 32 held Voucher Tags, for 33 candidates/actions
- Action space: 1,470
- PPO: minibatch 8,192, microbatch 896
- Muon/Adam LR: fixed `2e-3 / 1e-3` for all eight curriculum stages
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded progress: 80,000 / 300,000,000 decisions (update 2)
- Last recorded White-stage metrics: mean Ante 1.001, mean rounds 0.016, KL 0.00620,
  value ECE 0.00138
- Last recorded Token telemetry: mean 7.78 active tokens, P95 12, peak 19, fixed sequence 116
- Repository-run configuration SHA-256:
  `248949da0190318c2cbbbaadac57fedc7c50f157fc9da4343c29d811ac2e7d38`
- Active source-run configuration SHA-256:
  `27705f2e5711e00875f21788618038e74144f2c3c39495199787502685a925cc`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ only because their `run_dir`
prefixes are `runs/...` and `../training/runs/...` respectively. All training and model
parameters are identical.
