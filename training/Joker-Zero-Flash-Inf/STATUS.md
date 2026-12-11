# Joker-Zero-Flash-Inf status

- State: preflight complete; ready for the 200M-decision continuation.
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
