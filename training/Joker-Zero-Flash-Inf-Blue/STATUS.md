# Joker-Zero-Flash-Inf Blue Scratch status

- State: active, from random initialization.
- Stake: White only.
- Deck: Blue (`b_blue`) only.
- Mode: endless after Ante 8.
- Budget: 300M decisions.
- Reward: depth-scaled clear plus 25%-capped potential-based score progress.
- Initial LR: Muon `1.0e-3`, AdamW `5.0e-4`.
- Warmup: one zero-LR update plus 20 linear increments per stage.
- Checkpoint/evaluation cadence: every 250 updates / 10M decisions.
- Last checked: update `5`, step `200,000`, final-score mean about `126.48`.
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
