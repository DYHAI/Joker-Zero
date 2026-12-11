# Training status

- Run: `Six_Tranformer_Rep-v11-shared-20261211`
- Started: 2026-12-11 11:25 Asia/Shanghai
- State: active White stage, started from scratch with the 20M-stage schedule
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6 physical Loop Transformer blocks, 10 effective block passes, 7,921,368 params
- Observation schema: v11
- Model release: v11 shared dynamic pool
- Entity capacity: one shared 255-slot pool plus one Global Token, 256 sequence maximum
- Entity packing: contiguous by runtime kind; no preallocated Hand/Joker/Consumable zone slices
- Token execution: `12/16/24/32/48/64/80/96/116/128/160/192/224/256`
- Entity action masking: actual runtime area sizes; no legacy shop/Voucher/Booster/Pack caps
- Action space: 4,090, using shared action-type x runtime-token pointers for inventory,
  swaps, and target selection
- PPO: minibatch 8,192; per-bucket microbatch
  `896,896,896,896,896,768,640,512,512,448,256,160,112,80`
- Stage warmup: every stage uses 1 zero-LR update plus 10 linear increments, recorded in checkpoints
- Muon/Adam schedule: `1e-3/5e-4`, `5e-4/2.5e-4`, `3e-4/1.5e-4`,
  `2.5e-4/1.25e-4`, then `1.25e-4/6.25e-5`
- Saved-state/Boss Practice: disabled
- Curriculum: seven 20M stages through Orange (140M), then 160M Gold (300M total)
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded snapshot: 120,000 / 300,000,000 decisions (update 3), White stage
- Current throughput: about 2,800 decisions/sec after the one-time compilation update
- Previous 10M-stage run: preserved at
  `runs/Six_Tranformer_Rep-v11-10m-stage-budget-20261211`
- Historical v9 Release:
  `v9-dynamic-stage-checkpoints-20261211` contains all final checkpoints through Orange
- Repository-run configuration SHA-256:
  `ad47f1a391f451917c4e0bbecc7c15a7d48e911200b28e3c2f6afbdd131ec266`
- Active source-run configuration SHA-256:
  `b2079f3eff86054e238e1352dfc8f9c2136ec928b449d746aa741846ec02c863`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ because their `run_dir` prefixes
are `runs/...` and `../training/runs/...` respectively. All training and model parameters are
identical.
