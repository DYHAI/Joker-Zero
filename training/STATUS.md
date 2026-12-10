# Training status

- Run: `Six_Tranformer_Rep-v8-20261210`
- Started: 2026-12-10 23:59 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6 physical Loop Transformer blocks, 10 effective block passes, 8,290,072 params
- Observation schema: v8
- Fixed entity capacity: 115 slots with 46 dynamic features each
- Active-token buckets: `16 / 32 / 48 / 64 / 80 / 96 / 116`
- Voucher capacity: one shop slot plus 32 held Voucher Tags, for 33 candidates/actions
- Action space: 1,470
- PPO: minibatch 8,192, microbatch 896 for the 116-token worst case
- Muon/Adam LR: fixed `2e-3 / 1e-3` for all eight curriculum stages
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded progress: 600,000 / 300,000,000 decisions (update 15)
- Last recorded White-stage metrics: mean Ante 1.604, mean rounds 2.312, KL 0.00444,
  value ECE 0.06492
- Last recorded Token packing: mean 9.57 active tokens, P95 15, peak 25, maximum bucket 32
- Repository-run configuration SHA-256:
  `117695dc2b892838f1224e7e0760ea4631ca61ce49b812c9bcd160294ea66209`
- Active source-run configuration SHA-256:
  `c867d74d01788487d822218dd3e467c01931cc89356ff2dbe0432c79c3e3567d`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ only because their `run_dir`
prefixes are `runs/...` and `../training/runs/...` respectively. All training and model
parameters are identical.
