# Joker-Zero-Flash-Inf Blue Scratch status

- State: active, from random initialization.
- Stake: White only.
- Deck: Blue (`b_blue`) only.
- Mode: endless after Ante 8.
- Budget: 1B decisions, extended from the original 300M plan.
- Reward: depth-scaled clear plus 25%-capped potential-based score progress.
- Initial LR: Muon `1.0e-3`, AdamW `5.0e-4`.
- Warmup: one zero-LR update plus 20 linear increments per stage.
- Checkpoint/evaluation cadence: every 250 updates / 10M decisions.
- Last checked: update `4,675`, step `187,000,000 / 1,000,000,000`.
- Current verified best: step `170,000,000`, update `4,250`, mean final Ante `9.59375`,
  Ante-8 win rate `75.0%`.
- Current checkpoint Release:
  [`joker-zero-flash-inf-blue-current-20261212`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-current-20261212)
- Checkpoint SHA-256:
  `0c2e47d6e5f005a22d9b5a6db48503a162f4f75db0974c158973d9d5980f1352`
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
