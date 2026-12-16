# Joker-Zero-Flash-Inf Blue Scratch status

- State: temporarily paused at the end of update 31,512; resumable from the saved
  stage-13 `latest.pt`.
- Stake: White only.
- Deck: Blue (`b_blue`) only.
- Mode: endless after Ante 8.
- Budget: 2B decisions, extended from the original 300M and interim 1B plans.
- Reward: depth-scaled clear plus 25%-capped potential-based score progress.
- Initial LR: Muon `1.0e-3`, AdamW `5.0e-4`.
- Warmup: one zero-LR update plus 20 linear increments in stages 1-8; none thereafter.
- Checkpoint/evaluation cadence: every 250 updates / 10M decisions.
- Status snapshot: update `31,512`, step `1,260,480,000 / 2,000,000,000`, Stage 13
  (`Blue-1250M-Deep-Refinement`).
- Current locally verified best: step `1,120,000,000`, update `28,000`, DEV-32 mean final Ante
  `11.375`, DEV-32 Ante-8 win rate `100%`; TEST-256 win rate `94.53%`, mean final score
  `6,641,943`, maximum final score `407,924,960`.
- Best-checkpoint SHA-256:
  `ed7e9977593bceb1a6830e79f17640c63733f24c625e7724a2b4926b1d49b389`
- Latest uploaded Release:
  [`joker-zero-flash-inf-blue-best-1060m-20261216`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-1060m-20261216)
- Dashboard retained: `http://localhost:62825` and `http://localhost:8772`.
