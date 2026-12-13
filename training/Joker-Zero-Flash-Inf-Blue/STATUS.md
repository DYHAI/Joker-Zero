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
- Status snapshot: update `13,005`, step `520,200,000 / 2,000,000,000` (2026-12-13 23:09 CST).
- Current verified best: step `480,000,000`, update `12,000`, mean final Ante `10.1875`,
  Ante-8 win rate `93.75%`.
- Current-best Release:
  [`joker-zero-flash-inf-blue-best-480m-20261213`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-480m-20261213)
- Best-checkpoint SHA-256:
  `d590a31cc4daa40360ca1e65a08e76a510e674ff652935ba33610733e31b98a0`
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
