# Training status

- Run: `Six_Tranformer_Rep-v10-dynamic-20261211`
- Started: 2026-12-11 09:57 Asia/Shanghai
- State: active White stage, started from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6 physical Loop Transformer blocks, 10 effective block passes, 7,962,712 params
- Observation schema: v9
- Model release: v10 dynamic
- Entity capacity: 255 entity slots plus one Global Token, 256 sequence maximum
- Token execution: `12/16/24/32/48/64/80/96/116/128/160/192/224/256`
- Voucher capacity: one shop slot plus 32 held Voucher Tags, for 33 candidates/actions
- Action space: 3,451, using shared action-type x global-entity pointers
- PPO: minibatch 8,192; per-bucket microbatch
  `896,896,896,896,896,768,640,512,512,448,256,160,112,80`
- Muon/Adam schedule: `1e-3/5e-4`, `5e-4/2.5e-4`, `3e-4/1.5e-4`,
  `2.5e-4/1.25e-4`, then `1.25e-4/6.25e-5`
- Saved-state/Boss Practice: disabled
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Current snapshot: 1,000,000 / 300,000,000 decisions (update 25), White stage
- Current training speed normally ranges roughly 2,500-3,100 decisions/sec after the one-time
  compilation update; temporary validation runs can reduce the observed instantaneous rate
- Historical v9 Release:
  `v9-dynamic-stage-checkpoints-20261211` contains all final checkpoints through Orange
- Repository-run configuration SHA-256:
  `85c54eac43c0085860651506b524da08697f98a90747a870d8f974178c8a9785`
- Active source-run configuration SHA-256:
  `a7042fab328e22d09260f2225581d85ebb53a29e3cffdfee7c25e64c4037a5b5`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ because their `run_dir` prefixes
are `runs/...` and `../training/runs/...` respectively. All training and model parameters are
identical.
