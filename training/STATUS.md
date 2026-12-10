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
- Last recorded progress: 200,000 / 300,000,000 decisions (update 5)
- Last recorded White-stage metrics: mean Ante 1.0018, mean rounds 0.0477, KL 0.00671,
  value ECE 0.00123
- Repository-run configuration SHA-256:
  `ac98608ce145720975b73d6dd06c7d52055ca03d0f52d332cba4884f5d345e40`
- Active source-run configuration SHA-256:
  `39ced06a747482b2d834d5eb11cb75837a5c33e2e52b415cc6c0cabf21bb63ca`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.
