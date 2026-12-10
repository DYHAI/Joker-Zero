<p align="center">
  <img src="assets/logo.png" width="220" alt="PRNT logo: a purple pixel-art joker card">
</p>

<h1 align="center">PRNT</h1>

> **BalatroAI handoff note:** this directory is based on the MIT-licensed
> [PRNT](https://github.com/njiedev/PRNT) project and keeps its training/evaluation machinery.
> The 311M-step, all-deck results below are **upstream PRNT's published results**, not results
> reproduced by this repository. This repository is currently advancing **Blue Deck
> (`b_blue`)** through White, Red, Green, Black, Blue, Purple, Orange, and Gold Stakes. Use GitHub Releases for the
> exact `.pt` checkpoint that pairs with the Mac live setup.

## Six Transformer v7 architecture

The diagrams below are generated from the v7 model implementation and observation schema. They
show the 90-token entity stream, structured global and run-condition encodings, exact play
previews, the `1 prelude + 4 shared core blocks x 2 loops + 1 coda` transformer, and the separate
tactical and macro critic heads.

### English

![Joker-Zero v7 English architecture diagram](docs/assets/six_transformer_v7_architecture.png)

[Open the English PDF](docs/assets/six_transformer_v7_architecture.pdf) or
[SVG](docs/assets/six_transformer_v7_architecture.svg).

### 中文版

![Joker-Zero v7 中文模型结构图](docs/assets/six_transformer_v7_architecture_zh.png)

[打开中文 PDF](docs/assets/six_transformer_v7_architecture_zh.pdf) 或
[SVG](docs/assets/six_transformer_v7_architecture_zh.svg)。

## BalatroAI Blue Deck checkpoints

Gold Stake training selected the best checkpoint at global step 94,797,824 using fixed paired
seeds, EMA weights, and greedy actions:

| Checkpoint | White | Red | Green | Black | Blue | Purple | Orange | Gold |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue/White | 78.20% | 67.40% | 33.00% | 24.40% | 23.40% | 6.20% | 2.40% | 0.40% |
| Blue/Red | 88.40% | 82.60% | 52.00% | 39.40% | 33.80% | 10.00% | 2.00% | 0.40% |
| Blue/Green | 91.60% | 87.40% | 64.20% | 43.20% | 40.60% | 14.60% | 6.20% | 1.00% |
| Blue/Black | 87.80% | 82.80% | 62.20% | 56.80% | 50.40% | 22.20% | 8.80% | 1.80% |
| Blue/Blue | 92.60% | 86.00% | 63.00% | 57.40% | 52.60% | 26.20% | 10.40% | 3.80% |
| Blue/Purple | 90.20% | 87.00% | 63.20% | 56.20% | 52.60% | 30.20% | 12.80% | 4.00% |
| Blue/Orange | **88.40%** | **82.60%** | **62.20%** | **55.00%** | **53.00%** | **29.00%** | **18.40%** | 7.80% |
| **Blue/Gold** | 86.00% | 81.40% | 58.20% | 52.80% | 51.00% | 25.60% | 18.00% | **9.00%** |

| Checkpoint | White TEST-1000 | Red TEST-1000 | Green TEST-1000 | Black TEST-1000 | Blue TEST-1000 | Purple TEST-1000 | Orange TEST-1000 | Gold TEST-1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue/Purple | 89.60% | 83.60% | 61.00% | 53.70% | 48.70% | 26.10% | 11.80% | 4.10% |
| Blue/Orange | **88.40%** | **81.90%** | **57.50%** | **53.00%** | **47.30%** | **24.20%** | **15.00%** | 4.70% |
| **Blue/Gold** | 86.20% | 79.00% | 55.30% | 49.90% | 45.20% | 21.70% | 14.90% | **7.80%** |

### Looped Entity Transformer

`LoopBalatroEntityNet` reuses the original four-layer trunk without adding parameters.
The active Blue/Gold experiment resumes at step 154,632,192 with fixed
`min_loops=max_loops=4` and trains to 300,000,000 steps. The prelude runs once while the
two-block recurrent core and coda run each loop, giving `1 + 3r` layer applications:
7 at loop=2 and 13 at loop=4.

The looped checkpoint records its architecture in `model_experiment.json`, and both
`live_steam` and `eval_matrix` use that metadata when loading the model. The complete
training manifest is in
[`../loop-reasoning/configs/blue-gold-loop4.json`](../loop-reasoning/configs/blue-gold-loop4.json).
The loop=4 checkpoint remains experimental until its frozen TEST-1000 run completes.

The released [Blue Deck Gold Stake checkpoint](https://github.com/DYHAI/BalatroAI/releases/tag/model-blue-gold-best)
includes the full resume `.pt`, training/evaluation metadata, SHA-256, and 8x8 paired evaluation
reports. DEV-500 is used for checkpoint selection; TEST-1000 is a frozen stage milestone and is
not reused for tuning. Gold improves the target Gold Stake by 3.10 percentage points on
TEST-1000 (`p=0.0002444`), while Red falls by 2.90 percentage points (`p=0.03607`). The earlier
[Orange checkpoint](https://github.com/DYHAI/BalatroAI/releases/tag/model-blue-orange-best)
remains available for comparison.

Cross-stage tooling:

```bash
uv run python scripts/cross_stage_eval.py \
  --baseline runs/ppo-stage2-blue-white/latest.pt \
  --candidate runs/ppo-blue-stage-s2-red/latest.pt \
  --baseline-label white --candidate-label red \
  --back b_blue --stakes 1,2 --split DEV-500 \
  --out runs/ppo-blue-stage-s2-red/cross-white-red-dev500.json

uv run python scripts/eval_model_matrix.py \
  --model white=runs/ppo-stage2-blue-white/latest.pt \
  --model red=runs/ppo-blue-stage-s2-red/latest.pt \
  --back b_blue --stakes 1,2 --split DEV-500 \
  --out runs/ppo-blue-stage-s2-red/final-white-red-dev500.json
```

Evaluation dimensions are dynamic rather than fixed at 3x3. Add one `--model` per training
stage and extend `--stakes` to the new target; `eval_model_matrix.py` evaluates any N checkpoints
by M stakes and performs paired comparisons on the same seeds.

Expensive cells are content-addressed in `eval-cache/`. The cache key includes the checkpoint
SHA-256, deck, stake, split, seed count/hash, EMA-vs-raw weights, and evaluator settings. Re-running
with the same inputs only loads cached cells; a changed checkpoint or evaluation setting produces
a new key. Existing reports can seed the cache without replaying games:

```bash
uv run python scripts/import_eval_cache.py \
  models/blue-green-three-stage-dev500.json \
  models/blue-green-three-stage-test1000.json
```

Both `eval_model_matrix.py` and `cross_stage_eval.py` use `eval-cache/` by default. Use
`--cache-dir PATH` to relocate it, `--refresh-cache` to recompute selected cells, or `--no-cache`
for a clean run.

<p align="center"><b>Pure reinforcement learning agent for Balatro (Rust + PyTorch).</b></p>

Upstream PRNT plays all 15 decks and 8 stakes (every Joker, consumable, voucher, and boss) using a
4.4M-parameter transformer trained with PPO for 311M steps on an RTX 4060 laptop GPU (~20 hours).
It does not use scripted heuristics, a Joker-ordering solver, or lookahead search at play time.

<p align="center">
  <img src="assets/gold_stake.png" width="49%" alt="Gold Stake win rates: PRNT 17.7%, PRNT at 250M steps 16.8%, AnteZero v0.2 12.0%, LLMs untested">
  <img src="assets/white_stake.png" width="49%" alt="White Stake win rates: AnteZero 94%, PRNT 93%, Michael-OvO 70%, Gemini 3 Pro 60%, BalatroNET 48%, Gemini 3 Flash 33%, GPT-5.2 19%, Claude Opus 4.5 13%, taggarttufte 2.4%">
</p>

## Results

Evaluated on held-out seeds, averaged across all 15 decks:

| Difficulty | Games played | Win rate |
| :--- | ---: | ---: |
| Gold Stake (hardest) | 3,000 | **17.7%** ± 1.4% |
| White Stake (easiest) | 1,500 | **92.9%** ± 1.3% |

- [AnteZero](https://github.com/namecallfilter/antezero) (the previous best pure-RL result across
  all 15 decks) wins 12.0% on Gold Stake after 8.7B steps. PRNT reaches 17.7% in 311M steps (~28×
  fewer).
- Inference runs on CPU (4.4M parameters).
- In Endless Mode, it has reached Ante 12 despite only being trained through Ante 8.

<details>
<summary>Gold Stake win rate by deck</summary>

| Deck | Win rate | Deck | Win rate | Deck | Win rate |
| :--- | ---: | :--- | ---: | :--- | ---: |
| Yellow | 32.0% | Magic | 20.5% | Erratic | 14.0% |
| Blue | 29.0% | Abandoned | 19.5% | Anaglyph | 10.5% |
| Ghost | 25.0% | Checkered | 17.0% | Painted | 9.0% |
| Zodiac | 24.5% | Nebula | 14.5% | Plasma | 7.0% |
| Green | 23.5% | Red | 14.0% | Black | 5.0% |

</details>

<details>
<summary>About the other numbers in the charts</summary>

Other projects measure things differently, so the charts are a rough comparison:

- **AnteZero** averages all 15 decks, like PRNT.
- **Everyone else** only plays the Red Deck.
- **LLM** scores come from [BalatroBench](https://balatrobench.com), about 15 games each, so they
  can be off by ±25 points. No LLM has been tested on Gold Stake.
- **BalatroAI** reports 22.8% on Gold Stake (Red Deck only) but uses hand-written solvers to order
  cards and Jokers, so it isn't included. PRNT gets 14.0% on Red Deck Gold Stake without one.

</details>

## How it works

- **Simulator:** Wraps [jackdaw](https://github.com/TylerFlar/jackdaw-balatro) (a Rust
  implementation of Balatro's rules) in a parallel environment running ~4,200 steps/sec across 512
  envs.
- **Observation:** Cards, Jokers, shop state, money, blinds, and exact score previews for legal
  plays (with face-down cards hidden) so the policy doesn't have to memorize Balatro's scoring
  table from scratch.
- **Actions:** Play or discard card subsets, buy/sell/use shop and pack items, skip blinds, and
  swap Jokers or hand cards left/right so the policy learns ordering directly.
- **Architecture:** 4-layer Entity Transformer (`d_model=256`, 4.4M parameters) that embeds each
  card, Joker, and shop item as a separate token.
- **Training:** Two-timescale PPO (Muon + AdamW) rewarded for clearing blinds and winning Ante 8.
  In-round (tactical) and shop/blind (macro) decisions use separate value heads and GAE streams so
  early shop choices still get credit for late-ante wins.

## Getting started

You need [uv](https://docs.astral.sh/uv/), Rust 1.88 or newer, Python 3.12, Git, and a working
C/C++ linker toolchain such as `build-essential`. The first `uv sync` needs network access to PyPI
and the pinned `jackdaw-balatro` GitHub dependency.

The default v7 microbatch 1024 requires a 16 GB NVIDIA GPU (about 13.4 GiB is already in use) and
at least 32 GB system RAM. Reserve roughly 30 GB of disk for the environment, build files,
checkpoints, and logs. On an 8 GB GPU, reduce the microbatch and re-benchmark before training.

```bash
git clone https://github.com/DYHAI/Joker-Zero.git
cd Joker-Zero/ppo
uv sync        # builds the simulator and installs everything
uv run pytest  # runs the tests (about 20 seconds)
```

### Train

```bash
uv run python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir runs/Six_Tranformer_Rep-v7-20261210
```

This starts the formal from-scratch curriculum: all 15 decks progress through White, Red, Green,
Black, Blue, Purple, Orange, and Gold for 300M decisions. Every stage uses Muon/Adam learning
rates `2e-3 / 1e-3`; saved-state late-Ante replay and Boss Practice are disabled.

### Evaluate

```bash
uv run python scripts/eval_matrix.py runs/Six_Tranformer_Rep-v7-20261210/latest.pt --no-ema \
  --split final --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200
```

This plays every deck on White and Gold Stake using the same held-out seeds as the results above.

### Watch it play

```bash
uv run python -m prnt.dashboard   # open http://127.0.0.1:8770
```

The dashboard shows training progress live and can replay any game move by move.

PRNT can also play the real game through the [BalatroBot](https://github.com/coder/balatrobot)
mod. Install the mod, open Balatro, then run
`uv run python -m prnt.live_steam --checkpoint runs/stage1/latest.pt`.

## Project layout

```text
crates/balatro-fast/   Rust parallel environment and observation encoder
src/prnt/
  env.py               Python interface to the Rust games
  model.py             The neural network
  loop_model.py        Parameter-identical recurrent depth wrapper
  train.py, ppo.py     Training
  train_loop.py        Fixed or adaptive loop training entrypoint
  evaluate.py          Testing on held-out games
  seeds.py             Fixed sets of game seeds for fair testing
  dashboard.py         Web dashboard (with replay.py and dashboard_static/)
  live_steam.py        Playing the real game through BalatroBot
  boss_practice.py     Experiment that didn't help (off by default)
  search.py            Experiment that didn't help (off by default)
scripts/               Evaluation, benchmarks, and chart rendering
tests/                 Tests
```

## Credits

- [jackdaw](https://github.com/TylerFlar/jackdaw-balatro) by TylerFlar provides the game engine.
- [*AlphaDefect*](https://arxiv.org/abs/2611.31076) inspired the training method.
- [AnteZero](https://github.com/namecallfilter/antezero) set the benchmark PRNT compares against.

## License

MIT. See [LICENSE](LICENSE).

PRNT is an independent project and is not affiliated with LocalThunk or Playstack, who make
Balatro.
