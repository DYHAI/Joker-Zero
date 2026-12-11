# Joker-Zero-Flash-Inf status

- State: stopped and superseded by `Joker-Zero-Flash-Inf-Blue`; final safe step
  `10,880,000 / update 272`.
- Source model: Joker-Zero-Flash, 5,182,104 parameters, three blocks, one forward pass, no loop.
- Initialization checkpoint: `runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt`
- Flash checkpoint step/update: `122,520,000 / 3,063`
- Initialization SHA-256: `b9d53c5443d0c4c3b70e90368e946015fe43df5d8bc59a17fc0cc3751318d4a7`
- Stake: White only.
- Decks: all 15 uniformly mixed.
- Reward: Ante-depth `sqrt` clear reward and Boss multiplier; no separate Ante-8 landmark bonus.
- Training horizon: 200M additional decisions.
- Stage boundaries: 20M, 60M, 120M, 200M.
- Save cadence: every 250 updates / 10M decisions plus stage finals.
- Evaluation: endless DEV-500, 16 seeds per deck, all 15 decks.
- Boss Practice: disabled.
- Plateau decay: disabled.
- Started: 2026-12-12 Asia/Shanghai.
- Last checked: update `44`, global step `1,760,000`; mean Ante `8.44`, historical maximum
  observed score `10,933,057`.
- Live dashboard: `http://localhost:62825` and `http://localhost:8772`.
- Audit fixes: the external checkpoint loader recognizes `JokerZeroFlashInfNet`; every endless
  GameOver pays the terminal penalty; `best.pt` prioritizes mean final Ante; post-Ante-8 GameOver
  is classified as failure; and Ante 8 has no separate `+2.0` landmark reward. Training resumed
  automatically from each saved checkpoint.
