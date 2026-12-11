<p align="center">
  <img src="assets/logo.png" width="220" alt="Joker-Zero logo">
</p>

# Joker-Zero

Joker-Zero is a pure-RL Balatro agent built on the Rust `jackdaw` simulator and PyTorch. It
treats one model as a policy over every public game entity: Hand cards, Jokers, consumables,
shop cards, Vouchers, Boosters, pack choices, Blind choices, Tags, and the public deck set.

Joker-Zero is **inspired by [PRNT](https://github.com/njiedev/PRNT)** and borrows selected
Entity Transformer, all-deck training, and two-timescale PPO ideas from that MIT-licensed project.
It is an independent implementation, not an official PRNT reproduction and not a claim about
every historical PRNT branch.

The formal v11 run starts from scratch for 300 million environment decisions. It uses all 15
standard decks through the eight-stake curriculum. No production stage uses lookahead search,
scripted Joker ordering, saved-state Boss Practice, or plateau LR decay.

## Architecture

![Joker-Zero v11 English architecture diagram](docs/assets/six_transformer_v11_architecture.png)

The formal entry point is `Six_Tranformer_Rep`:

- six physical Entity Transformer blocks;
- `1 prelude + 4 parameter-shared recurrent core blocks x 2 passes + 1 coda`;
- `d_model=256`, four attention heads, `d_ff=672`, and `d_subset=64`;
- 7,921,368 trained parameters;
- 2,284 global values: 435 core values, 255 deck records x 7 features, and 64 ordered Tags;
- one shared 255-entity pool with 88 dynamic features per entity;
- 4,090 actions through a shared `(action type, runtime token)` pointer head;
- exact 637-subset play/discard previews and separate tactical/macro HL-Gauss critics.

See [`docs/OBSERVATION_SEMANTICS.md`](docs/OBSERVATION_SEMANTICS.md) and
[`docs/JOKER_ZERO_DESIGN.md`](docs/JOKER_ZERO_DESIGN.md) for the complete state contract and the
design differences from PRNT.

## Joker-Zero-Flash

`Joker_Zero_Flash` is the smaller first-pass training branch. It keeps every Joker-Zero input,
semantic modifier, dynamic bucket, PPO setting, curriculum boundary, validation rule, and
20-increment stage warmup. The only model change is:

```text
Joker-Zero:       6 physical blocks, 1 + 4x2 + 1 = 10 effective passes
Joker-Zero-Flash: 3 physical blocks, 3 effective passes, no loop
```

Flash has 5,182,104 parameters versus 7,921,368 for Joker-Zero. It lives independently in
[`src/prnt/Joker_Zero_Flash`](src/prnt/Joker_Zero_Flash) and uses a separate run directory:

```bash
python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir runs/Joker-Zero-Flash-v1-20261211
```

![Joker-Zero-Flash live training dashboard](docs/assets/joker-zero-flash-training-dashboard.png)

## v11 representation audit

The public `player_view` audit removed the final inherited entity-zone caps and added the fields
that were missing from the model:

- all three Blind choices, states, target scores, Tags, and Orbital Tag hands;
- cumulative Tarot/Planet/Spectral/Tarot-Planet/All usage, including Fortune Teller's Tarot
  counter;
- challenge category, win target/state, total hands played, bankruptcy line, and all 12
  poker-hand visibility flags;
- face-down-safe shape, sellability, shaking, and forced-selection fields;
- Perishable presence and remaining rounds as separate non-overlapping features;
- all three numeric `ability.extra` values plus the explicit runtime fields required by
  Invisible, Yorick, Loyalty, Caino, Pillar, and related cards;
- a 255-record public deck multiset and 64 ordered held Tags.

Hand is modeled as a set. Joker order remains explicit because Blueprint, Brainstorm,
Ceremonial Dagger, and trigger order depend on it. Face-down identities, hidden draw order, RNG
state, and future shop/pack contents never enter the input.

The shared entity pool removes the old “6 shop / 33 Voucher / 4 Booster / 6 Pack” assumptions.
Rust legality masks and the live BalatroBot filter now map every legal local index from the
actual current area size. Observation or entity capacity overflow fails loudly instead of
silently truncating a legal state.

## Dynamic tokens with stable microbatch safety

Active entities are packed by `tok_kind`, prepended with one Global Token, and padded to:

```text
12 / 16 / 24 / 32 / 48 / 64 / 80 / 96 / 116 / 128 / 160 / 192 / 224 / 256
```

PPO groups each minibatch by exact bucket and uses the matching microbatch:

```text
896 / 896 / 896 / 896 / 896 / 768 / 640 / 512 / 512 / 448 / 256 / 160 / 112 / 80
```

Measured on the final RTX 5060 Ti verification machine:

| Active sequence | Microbatch | Peak reserved | Compiled PPO throughput |
| ---: | ---: | ---: | ---: |
| 12 | 896 | 3.78 GiB | 8,510 states/s |
| 116 | 512 | 8.66 GiB | 937 states/s |
| 256 | 80 | 3.12 GiB | 232 states/s |

## Curriculum and deck mixing

Every PPO update contains `160 environments x 250 rollout steps = 40,000` decisions.

| Stage | Stake mixture | Train until | Muon / Adam LR | Evaluation |
| --- | --- | ---: | ---: | ---: |
| White | 100% White | 20M | `1e-3 / 5e-4` | every 50 updates |
| Red | 90% Red + 10% White | 40M | `5e-4 / 2.5e-4` | every 50 |
| Green | 90% Green + 10% White-Red | 60M | `3e-4 / 1.5e-4` | every 50 |
| Black | 90% Black + 10% White-Green | 80M | `2.5e-4 / 1.25e-4` | every 50 |
| Blue | 90% Blue + 10% White-Black | 100M | `2.5e-4 / 1.25e-4` | every 50 |
| Purple | 90% Purple + 10% White-Blue | 120M | `1.25e-4 / 6.25e-5` | every 50 |
| Orange | 90% Orange + 10% White-Purple | 140M | `1.25e-4 / 6.25e-5` | every 50 |
| Gold | 90% Gold + 10% uniform White-Orange | 300M | `1.25e-4 / 6.25e-5` | every 250 |

“90% Orange + 10% White-Purple” means each reset has a 90% chance of the current target Stake
and a 10% chance distributed uniformly over every easier Stake. The exact sampler is discrete:
for example, stage 7 uses 63 Orange samples and one sample from each of White through Purple in
its 70-entry stake table. The 90/10 mix prevents catastrophic forgetting while keeping the
current Stake dominant.

The first seven stages each add 20M decisions, for 140M total. Gold then adds 160M decisions to
finish at 300M. All 15 decks are independently sampled uniformly at every reset, including automatic resets
after an episode. Deck and Stake are sampled separately. Evaluation still reports every deck
separately on fixed DEV-500 seeds.

### Stage LR warmup

Every new stage starts with a zero-LR PPO update and then ramps linearly to its scheduled LR:

```text
stage transition -> 0% -> 5% -> 10% -> ... -> 90% -> 95% -> 100%
```

This is one zero-rate update plus twenty nominal warmup increments, or 800K decisions at 40K
decisions/update. Resuming an interrupted stage preserves `warmup_updates_done`; crossing a
stage boundary resets it to zero. The optimizer state is retained, so the warmup smooths
re-engagement without discarding accumulated momentum.

## Training algorithm

- Pure PPO with two-timescale tactical/macro value heads and SMDP GAE.
- Muon for hidden 2D Transformer matrices; AdamW for embeddings, norms, adapters, semantic
  projections, attention priors, and output heads.
- Two PPO epochs, 8,192-decision minibatch, clip `0.2`, target KL `0.025`, max grad norm `1.0`.
- Milestone reward: blind clears, Boss bonus, terminal win reward, and a bounded terminal
  progress signal.
- EMA evaluation and atomic, fsynced checkpoints containing policy, EMA, both optimizers, global
  step, evaluation state, plateau state, and LR-warmup state.

## Run

Requirements: Python 3.12, `uv`, Rust 1.88+, and a working C/C++ toolchain.

```bash
git clone https://github.com/DYHAI/Joker-Zero.git
cd Joker-Zero/ppo
uv sync
uv run pytest

uv run python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir runs/Joker-Zero-Flash-v1-20261211
```

Evaluate:

```bash
uv run python scripts/eval_matrix.py \
  runs/Joker-Zero-Flash-v1-20261211/latest.pt --no-ema \
  --split final --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200
```

Watch training:

```bash
uv run python scripts/training_dashboard/server.py \
  --run-dir runs/Joker-Zero-Flash-v1-20261211 --port 8772
```

## Credits and license

- [PRNT](https://github.com/njiedev/PRNT) is the MIT-licensed inspiration for the all-deck
  Entity Transformer and two-timescale PPO direction.
- [jackdaw](https://github.com/TylerFlar/jackdaw-balatro) provides the pinned Rust Balatro
  engine.
- AlphaDefect inspired parts of the Entity-Transformer RL design.
- Joker-Zero is not affiliated with LocalThunk or Playstack.

MIT. See [LICENSE](LICENSE).

---

# Joker-Zero 中文说明

Joker-Zero 是一个基于 Rust `jackdaw` 模拟器和 PyTorch 的纯强化学习 Balatro 智能体。模型把
手牌、Joker、消耗牌、商店卡牌、Voucher、Booster、卡包候选、盲注选择、Tag 和公开牌组集合
统一建模为游戏实体，不使用运行时脚本规则、Joker 排序求解器或前瞻搜索。

本项目**受到 [PRNT](https://github.com/njiedev/PRNT) 启发**，借鉴了其 MIT 许可下的 Entity
Transformer、全牌组训练和双时间尺度 PPO 思路。Joker-Zero 是独立实现，并非 PRNT 的官方复刻。

## 模型结构

![Joker-Zero v11 中文模型结构图](docs/assets/six_transformer_v11_architecture_zh.png)

- 6 个独立实体 Transformer Block：`1 Prelude + 4 个参数共享循环核心 × 2 次 + 1 Coda`；
- `d_model=256`、4 个注意力头、`d_ff=672`、`d_subset=64`；
- 7,921,368 个可训练参数；
- 全局输入 2,284 维：435 个核心状态、255 条牌组记录 × 7 特征、64 个有序 Tag；
- 单一共享 255 实体池，每个实体 88 个动态特征；
- 4,090 个动作，使用“动作类型 × 运行时 Token 指针”的统一输出；
- 637 个出牌子集精确预览，以及独立的战术价值头和宏观价值头。

### 相比 PRNT 的主要创新

1. **循环六块 Transformer**：物理参数仍是 6 个 Block，但 4 个核心 Block 重复两次，实际执行
   10 个 Block pass，并在第二轮重新注入 Prelude 表示。
2. **更大的公开观测**：补全三个盲注完整选择、状态、目标分、Tag、Orbital 手牌、经济状态、
   手牌等级和可见性、累计消耗牌使用数、公开牌组多重集等。
3. **共享动态实体池**：不再预分配手牌/Joker/消耗牌/商店区域，避免旧区域上限误屏蔽合法动作。
4. **88 维卡牌语义**：易腐存在性和剩余回合分离；补齐 runtime tally、额外数值、结算历史、
   Sticker、One-hot Rank/Suit/Enhancement/Seal 等字段。
5. **动态 Token 桶**：小状态用大 microbatch，大状态自动使用更小 microbatch，兼顾速度和显存。
6. **严格公开信息边界**：隐藏牌序、RNG、未来商店内容和背面牌身份永不进入输入。

完整观测契约见 [`docs/OBSERVATION_SEMANTICS.md`](docs/OBSERVATION_SEMANTICS.md)，创新与工程差异见
[`docs/JOKER_ZERO_DESIGN.md`](docs/JOKER_ZERO_DESIGN.md)。

### Joker-Zero-Flash

`Joker_Zero_Flash` 是优先训练的小模型版本。它完整继承 Joker-Zero 的所有输入表征、语义效果、
动态 Token 桶、PPO 配置、课程边界、验证规则和每阶段 20 段 warmup。唯一改变是模型主干：

```text
Joker-Zero：       6 个物理 Block，1 + 4×2 + 1 = 10 次有效执行
Joker-Zero-Flash： 3 个物理 Block，单次执行 3 个 Block，不使用 loop
```

Flash 参数量为 5,182,104，Joker-Zero 为 7,921,368。Flash 使用独立目录
[`src/prnt/Joker_Zero_Flash`](src/prnt/Joker_Zero_Flash) 和独立训练目录，不覆盖原模型。

![Joker-Zero-Flash 实时训练面板](docs/assets/joker-zero-flash-training-dashboard.png)

## 课程训练与 15 牌组混训

每个 PPO update 固定为 `160 环境 × 250 rollout 步 = 40,000 决策`。模型从零开始，依次完成：

| 阶段 | Stake 采样 | 训练到 | Muon / Adam 学习率 | 评估/保存 |
| --- | --- | ---: | ---: | ---: |
| White | 100% White | 20M | `1e-3 / 5e-4` | 每 50 updates |
| Red | 90% Red + 10% White | 40M | `5e-4 / 2.5e-4` | 每 50 |
| Green | 90% Green + 10% White-Red | 60M | `3e-4 / 1.5e-4` | 每 50 |
| Black | 90% Black + 10% White-Green | 80M | `2.5e-4 / 1.25e-4` | 每 50 |
| Blue | 90% Blue + 10% White-Black | 100M | `2.5e-4 / 1.25e-4` | 每 50 |
| Purple | 90% Purple + 10% White-Blue | 120M | `1.25e-4 / 6.25e-5` | 每 50 |
| Orange | 90% Orange + 10% White-Purple | 140M | `1.25e-4 / 6.25e-5` | 每 50 |
| Gold | 90% Gold + 10% White-Orange 均匀 | 300M | `1.25e-4 / 6.25e-5` | 每 250 |

“90% Orange + 10% White–Purple”表示每次 reset 有 90% 概率使用当前目标 Orange Stake，剩余
10% 在所有更简单 Stake 之间均匀分配。例如第 7 阶段使用 63 个 Orange 与 White、Red、Green、
Black、Blue、Purple 各一个，共 70 个 Stake 采样项。这样既能专注当前难度，也能减少灾难性遗忘。

前七个阶段各增加 2,000 万决策，共 1.4 亿；Gold 再增加 1.6 亿，最终仍为 3 亿决策。
全部 8 个阶段都同时混训 15 个标准牌组。每次 reset 独立均匀抽样牌组，再独立按当前阶段抽样
Stake；阶段开始时只恢复上一阶段的 `latest.pt`，不会从更早实验的权重继续训练。

### 阶段切换学习率 warmup

每次进入新阶段，学习率先归零，然后线性上升：

```text
阶段切换 -> 0% -> 5% -> 10% -> ... -> 90% -> 95% -> 100%
```

即 1 个零学习率 update，加上 20 个增量 update；在每 update 40,000 决策下共 warmup 80 万决策。
同一阶段断点续训会保留已完成 warmup 进度；切换阶段则重新从零开始。优化器动量不会重置，
因此既保持策略连续，又避免突然用目标学习率冲击新 Stake 数据。

## 训练、验证与复现

```bash
git clone https://github.com/DYHAI/Joker-Zero.git
cd Joker-Zero/ppo
uv sync
uv run pytest

uv run python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir runs/Joker-Zero-Flash-v1-20261211
```

训练过程会保存：

- `latest.pt`、`best.pt`、周期评估权重和阶段最终权重；
- Policy、EMA、Muon、AdamW、全局 step、update index、评估状态和 warmup 状态；
- `metrics.jsonl`、`diagnostics.jsonl`、课程 manifest 与完整 `curriculum_config.json`；
- 15 牌组分别评估结果及失败原因分组。

权重使用临时文件、`fsync` 和原子替换写入。Boss Practice、远后期状态回放和 plateau 降学习率
在所有正式阶段均关闭。

## 许可证

MIT。Joker-Zero 与 LocalThunk、Playstack 无关联。
