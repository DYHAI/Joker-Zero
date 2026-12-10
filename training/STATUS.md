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
- Last recorded progress: 200,000 / 300,000,000 decisions (update 5)
- Last recorded White-stage metrics: mean Ante 1.0046, mean rounds 0.0527, KL 0.00398,
  value ECE 0.00209
- Live configuration SHA-256:
  `a764bd87416a2b9ce7da091ef04648f03d515358beca658cd7c143f5bb353e73`

The live run directory is intentionally not committed. Checkpoints and final evaluation artifacts
will be published separately after validated training milestones.
