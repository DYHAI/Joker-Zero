# Joker-Zero-Flash

Joker-Zero-Flash is a smaller first-pass training branch of Joker-Zero. It preserves the complete
Joker-Zero observation and training contract while replacing the six-block recurrent trunk with:

```text
3 independent semantic Entity Transformer blocks, executed once
no recurrent loop
no prelude-state re-injection
```

## Inherited unchanged

- v11 public observation schema: 2,284 global values, 255 public deck records, 64 ordered Tags;
- 255-slot shared entity pool and 88 dynamic card features;
- exact 637 x 16 play previews and 4,090-action shared pointer contract;
- all dedicated entity, Blind, Tag, Deck, Boss, Challenge, and center-conditioning embeddings;
- FP32 policy/value heads and all three model output groups;
- 160 environments, 250 rollout steps, 40,000 decisions/update;
- PRNT Muon/Adam learning-rate schedule;
- dynamic token buckets and per-bucket microbatch schedule;
- all 15 decks, eight-stage 300M curriculum, 90/10 Stake replay;
- 20-increment stage warmup after one zero-LR update;
- DEV-500 validation, per-deck evaluation logging, atomic checkpoints, EMA, and resume rules.

The only intentional model change is `n_layers: 6 -> 3` and removal of the loop.

## Run

```bash
cd ppo
python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir runs/Joker-Zero-Flash-v1-20261211
```
