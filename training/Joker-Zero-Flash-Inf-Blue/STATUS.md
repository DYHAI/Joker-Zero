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
- Status snapshot: update `22,774`, step `910,960,000 / 2,000,000,000` (2026-12-15).
- Current verified best: step `900,000,000`, update `22,500`, DEV-32 mean final Ante `11.09375`,
  DEV-32 Ante-8 win rate `93.75%`.
- Current-best Release:
  [`joker-zero-flash-inf-blue-best-900m-20261215`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-900m-20261215)
- Best-checkpoint SHA-256:
  `057887eacc6af278f06c8b4b1e327f7eef303482ce83efbb61923f3ccf87b851`
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
