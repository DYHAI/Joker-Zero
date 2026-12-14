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
- Status snapshot: update `16,513`, step `660,520,000 / 2,000,000,000` (2026-12-14 11:37 CST).
- Current verified best: step `610,000,000`, update `15,250`, mean final Ante `10.9375`,
  Ante-8 win rate `96.875%`.
- Current-best Release:
  [`joker-zero-flash-inf-blue-best-610m-20261214`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-610m-20261214)
- Best-checkpoint SHA-256:
  `dbb8ac26f81b542307d67e6a91c249a1eb78f0ac6d5b6f6d78e14fb2d137f871`
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
