# Training status

- Run: `Joker-Zero-Flash-v1-20261211`
- Started: 2026-12-11 12:05 Asia/Shanghai
- State: Joker-Zero run archived; Joker-Zero-Flash is the active training branch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 3 physical Transformer blocks, 3 effective passes, no loop, 5,182,104 params
- Observation schema: v11
- Model release: v11 shared dynamic pool
- Entity capacity: one shared 255-slot pool plus one Global Token, 256 sequence maximum
- Entity packing: contiguous by runtime kind; no preallocated Hand/Joker/Consumable zone slices
- Token execution: `12/16/24/32/48/64/80/96/116/128/160/192/224/256`
- Entity action masking: actual runtime area sizes; no legacy shop/Voucher/Booster/Pack caps
- Scoring trace: enabled so the public last-play summary is populated
- Action space: 4,090, using shared action-type x runtime-token pointers for inventory,
  swaps, and target selection
- PPO: minibatch 8,192; per-bucket microbatch
  `896,896,896,896,896,768,640,512,512,448,256,160,112,80`
- Stage warmup: every stage uses 1 zero-LR update plus 20 linear increments, recorded in checkpoints
- Evaluation logging: per-deck win rate/CI/wins/seeds/Ante/rounds written to flat metrics and diagnostics
- Muon/Adam schedule: `1e-3/5e-4`, `5e-4/2.5e-4`, `3e-4/1.5e-4`,
  `2.5e-4/1.25e-4`, then `1.25e-4/6.25e-5`
- Saved-state/Boss Practice: disabled
- Curriculum: seven 20M stages through Orange (140M), then 160M Gold (300M total)
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Flash state: paused cleanly at `122,520,000 / 300,000,000`, update `3,063`.
- Completed final checkpoints: White 20M; Red 40M; Green 60M; Black 80M; Blue 100M.
- Published checkpoint assets: [`Joker-Zero-Flash/CHECKPOINTS.md`](Joker-Zero-Flash/CHECKPOINTS.md).
- Previous Inf continuation: stopped safely at `10,880,000 / update 272`.
- Active training: Joker-Zero-Flash-Inf Blue Scratch, White stake, Blue deck, endless, 300M
  decisions from random initialization.
- Active status: [`Joker-Zero-Flash-Inf-Blue/STATUS.md`](Joker-Zero-Flash-Inf-Blue/STATUS.md).
- Flash status: [`Joker-Zero-Flash/STATUS.md`](Joker-Zero-Flash/STATUS.md)
- Previous run: preserved at
  `runs/Six_Tranformer_Rep-v11-20m-warmup20-missing-deck-eval-20261211`
- Latest Joker-Zero run: preserved at
  `runs/Six_Tranformer_Rep-v11-superseded-by-flash-20261211`
- Previous 10-warmup run: preserved at
  `runs/Six_Tranformer_Rep-v11-20m-stages-10warmup-20261211`
- Historical v9 Release:
  `v9-dynamic-stage-checkpoints-20261211` contains all final checkpoints through Orange
- Repository-run configuration SHA-256:
  `0ab51c186d5cce44f68391f23ca99e2ef10bdde42a4af5ef451a3034b5ed64c5`
- Active source-run configuration SHA-256:
  `689348a637fb2068b5e237d629c182ddbd96e23f0ca1f1e836f5fdbe6f797a15`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.

The source-run and repository-run configuration hashes differ because their `run_dir` prefixes
are `runs/...` and `../training/runs/...` respectively. All training and model parameters are
identical.
