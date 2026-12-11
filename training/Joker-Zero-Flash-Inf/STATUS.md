# Joker-Zero-Flash-Inf status

- State: active White-stake endless continuation.
- Source model: Joker-Zero-Flash, 5,182,104 parameters, three blocks, one forward pass, no loop.
- Initialization checkpoint: `runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt`
- Flash checkpoint step/update: `122,520,000 / 3,063`
- Initialization SHA-256: `b9d53c5443d0c4c3b70e90368e946015fe43df5d8bc59a17fc0cc3751318d4a7`
- Stake: White only.
- Decks: all 15 uniformly mixed.
- Reward: Ante-depth `sqrt` clear reward, Boss multiplier, one-time Ante-8 landmark.
- Training horizon: 200M additional decisions.
- Stage boundaries: 20M, 60M, 120M, 200M.
- Save cadence: every 250 updates / 10M decisions plus stage finals.
- Evaluation: endless DEV-500, 16 seeds per deck, all 15 decks.
- Boss Practice: disabled.
- Plateau decay: disabled.
- Started: 2026-12-12 Asia/Shanghai.
- Last checked: update `18`, global step `720,000`; mean Ante `8.58`, mean rounds `25.18`,
  train win rate `64.06%`, historical maximum observed score `3,901,249`.
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
- Audit fix: the external checkpoint loader now recognizes `JokerZeroFlashInfNet`, and every
  endless GameOver pays the configured terminal penalty, including runs that already cleared Ante
  8. Training resumed automatically from step `560,000` / update `14`.
