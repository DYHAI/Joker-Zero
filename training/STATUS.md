# Training status

- Run: `Six_Tranformer_Rep-v9-dynamic-20261211`
- Started: 2026-12-11 00:46 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6 physical Loop Transformer blocks, 10 effective block passes, 8,290,072 params
- Observation schema: v8
- Model release: v9 dynamic
- Token execution: `16/32/48/64/80/96/116` active-token buckets, 116 worst case
- Voucher capacity: one shop slot plus 32 held Voucher Tags, for 33 candidates/actions
- Action space: 1,470
- PPO: minibatch 8,192, microbatch 896
- Muon/Adam schedule: `1e-3/5e-4`, `5e-4/2.5e-4`, `3e-4/1.5e-4`,
  `2.5e-4/1.25e-4`, then `1.25e-4/6.25e-5`
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded progress: 40,000 / 300,000,000 decisions (update 1)
- Last recorded White-stage metrics: mean Ante 1.001, mean rounds 0.018, KL 0.00783,
  value ECE 0.006
- Repository-run configuration SHA-256:
  `bdd1cf18e9804dd4865410189c3f882d327818b912626bd0d0ebad7515fdec85`
- Active source-run configuration SHA-256:
  `2bac774347601663f728afaa0b24d68e484d885149a2f45605e6090e34eef2fe`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ only because their `run_dir`
prefixes are `runs/...` and `../training/runs/...` respectively. All training and model
parameters are identical.
