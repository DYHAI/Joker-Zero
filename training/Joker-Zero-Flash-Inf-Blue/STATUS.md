# Joker-Zero-Flash-Inf Blue Scratch status

- State: active, from random initialization.
- Stake: White only.
- Deck: Blue (`b_blue`) only.
- Mode: endless after Ante 8.
- Budget: 2B decisions, extended from the original 300M and interim 1B plans.
- Reward: depth-scaled clear plus 25%-capped potential-based score progress.
- Initial LR: Muon `1.0e-3`, AdamW `5.0e-4`.
- Warmup: one zero-LR update plus 20 linear increments in stages 1-8; none thereafter.
- Checkpoint/evaluation cadence: every 250 updates / 10M decisions.
- Status snapshot: update `27,597`, step `1,103,880,000 / 2,000,000,000` (2026-12-16).
- Current verified best: step `1,060,000,000`, update `26,500`, DEV-32 mean final Ante `11.21875`,
  DEV-32 Ante-8 win rate `96.875%`.
- Current-best Release:
  [`joker-zero-flash-inf-blue-best-1060m-20261216`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-1060m-20261216)
- Best-checkpoint SHA-256:
  `1af86c35c26a98d3dd0880804b463d7d1368637c5f8336ff6c7cd18d413e8364`
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
