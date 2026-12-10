# LLM-style 6-layer PPO branch

This branch is independent of all previously released checkpoints. Old weights cannot be
loaded because every Transformer block changed its normalization, attention, and FFN layout.

## Architecture

- Six Entity Transformer blocks: `1 prelude + 4 recurrent core + 1 coda`.
- The four core blocks execute twice; the first and final blocks execute once.
- The second core pass receives `x + 0.5 * prelude_x`.
- RMSNorm replaces LayerNorm.
- QK-Norm is applied over the 64-dimensional head space.
- A learned per-head output gate scales every attention head before the output projection.
- SwiGLU replaces the GELU MLP. `d_ff=672` keeps FFN parameters close to the old `1024` MLP.
- Four heads of dimension 64 replace eight heads of dimension 32.
- Attention receives a learned `source entity type x target entity type x head` bias.

Deck identity remains explicit. The public environment already provides a 15-deck one-hot in
`global_feats[:, 256:272]`; hiding it would force the policy to reconstruct known pre-game
information from observations.

## PPO budget

The curriculum uses 160 environments x 250 decisions = 40,000 decisions per update.
The PPO minibatch is 8,192 with 2,048-sample gradient-accumulation microbatches. The latter
is the largest setting that fits reliably on the 16 GB RTX 5060 Ti benchmark hardware.

| Stage | Stake | Stage target | LR Muon / Adam | Target KL |
| --- | ---: | ---: | ---: | ---: |
| White | 1 | 10M | `6.0e-4 / 3.0e-4` | 0.025 |
| Red | 2 | 20M | `5.0e-4 / 2.5e-4` | 0.025 |
| Green | 3 | 30M | `4.0e-4 / 2.0e-4` | 0.025 |
| Black | 4 | 40M | `3.5e-4 / 1.75e-4` | 0.025 |
| Blue | 5 | 50M | `3.0e-4 / 1.5e-4` | 0.0225 |
| Purple | 6 | 60M | `2.75e-4 / 1.375e-4` | 0.0225 |
| Orange | 7 | 70M | `2.5e-4 / 1.25e-4` | 0.020 |
| Gold | 8 + 10% earlier stakes | 300M | `2.0e-4 / 1.0e-4` | 0.020 |

Gold reset sampling uses 63 Gold entries and one entry for each stake 1-7, giving exactly
90% Gold and 10% replay of earlier difficulties. All stages randomly sample one of the 15
decks at each reset.

## Run

```bash
cd grpo
nohup .venv/bin/python -m prnt.llm6_arch.curriculum \
  --run-dir runs/llm6-stable-ppo-curriculum \
  > runs/llm6-stable-ppo-curriculum.log 2>&1 &
```

The course is resumable. Each stake writes its own metrics and `best.pt` under
`stages/<number>-<stake>/`, while every completed stage is copied to
`checkpoints/<stake>-step-<step>.pt`. Gold also preserves an evaluation checkpoint every
10M decisions.
