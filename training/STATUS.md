# Training status

- Run: `Six_Tranformer_Rep-v5-20261210`
- Started: 2026-12-10 21:35 Asia/Shanghai
- State: active, from scratch
- Scope: all 15 standard decks, all 8 stakes, 300,000,000 decisions
- Backbone: 6-layer Loop Transformer, 8,283,928 parameters
- Hand capacity: 24 cards, 66 entity slots, 1,397 actions
- White-stage Muon/Adam LR: `2e-3 / 1e-3`
- Curriculum: White through Gold, 90/10 current-to-earlier Stake replay after White
- Runtime: NVIDIA RTX 5060 Ti 16 GB
- Last recorded progress: 120,000 / 300,000,000 decisions
- Last recorded White-stage metrics: mean Ante 1.0004, mean rounds 0.0231, KL 0.00855,
  value ECE 0.00142

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.
