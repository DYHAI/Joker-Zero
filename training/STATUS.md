# Training status

- Run: `Six_Tranformer_Rep-v11-shared-20261211`
- Started: 2026-12-11 11:16 Asia/Shanghai
- State: active White stage, started from scratch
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
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded snapshot: 240,000 / 300,000,000 decisions (update 6), White stage
- Current throughput: about 2,500-2,850 decisions/sec after the one-time compilation update
- Active entity tokens: mean about 7.9, observed max 18; most states use the 12-token bucket
- Historical v9 Release:
  `v9-dynamic-stage-checkpoints-20261211` contains all final checkpoints through Orange
- Repository-run configuration SHA-256:
  `4af86871f569baaeb94f8357c69b4a2352b3f7999521fef3a9ed2889784a1148`
- Active source-run configuration SHA-256:
  `b9a761d1ae00046f04c7197f186aef9f61b32ad6f96a0e22e504b044d6090802`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ because their `run_dir` prefixes
are `runs/...` and `../training/runs/...` respectively. All training and model parameters are
identical.
