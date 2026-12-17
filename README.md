# Joker-Zero

**English** | [中文](#joker-zero-中文版)

Joker-Zero is an independent, from-scratch reinforcement-learning project for Balatro. It
contains the audited `Six_Tranformer_Rep` model, the Rust vectorized environment, PPO curriculum,
evaluation tools, tests, and deployment tooling needed to reproduce the training run.

The current model trains all 15 standard decks across all eight stakes for a total of 300M
environment decisions.

## Inspiration and attribution

Joker-Zero is inspired by and builds on ideas from
[PRNT](https://github.com/njiedev/PRNT). We borrow parts of its Entity Transformer and
two-timescale PPO training approach, and reuse MIT-licensed engineering components. The
observation contract, semantic representation, action capacities, curriculum configuration,
audits, tuning, and current training run are independently developed for Joker-Zero.

Joker-Zero is not an official PRNT release, is not affiliated with the PRNT maintainers, and
does not claim to reproduce PRNT's published benchmark results.

### Key differences from PRNT

- **Looped depth:** six physical Entity blocks with a four-block recurrent core run twice,
  producing ten effective block applications without duplicating core parameters.
- **Expanded observation:** the legacy 272-value core is extended to 2,284 values, with a
  255-record public deck set and 64 ordered Tag records.
- **Richer Entity state:** one shared 255-slot entity pool with 88 dynamic features per entity,
  executed as a `1 Global + up to 255 entity = 256` sequence; Perishable, dynamic
  ability tables, To Do List targets, anti-boss history, and exact play previews are explicit.
- **Structured fusion:** dedicated deck-set, Blind-slot, ordered-Tag, Stake/Deck/Boss/context
  embeddings and FiLM conditioning replace a single flatten-and-project representation.
- **Semantic effects:** 28 effect dimensions model scoring, economy, copying, modification,
  randomization, synergy, targeting, and Perishable urgency.
- **All-deck curriculum:** all 15 decks advance through an eight-stage 300M-decision curriculum,
  ending with a 90/10 Gold-to-earlier-stake mix.
- **Measured tuning and reliability:** the shared runtime-token/action pointer supports a
  255-entity pool without preallocated zone slices. Active tokens use the existing small buckets
  plus `128/160/192/224/256` tail buckets, and microbatch size follows the execution bucket.
- **Post-audit fixes:** every entity action is masked from its actual runtime area size, all
  public `player_view` decision fields are represented, Muon is restricted to hidden block
  matrices, and saved-state replay is disabled for the production curriculum.

## Model architecture

The diagrams below document the current v11 implementation and observation schema. They show
dynamic entity buckets up to 256 positions, structured global and run-condition encodings, exact play
previews, the `1 prelude + 4 shared core blocks x 2 loops + 1 coda` transformer, and the separate
tactical and macro critic heads.

### English

![Joker-Zero v11 English architecture diagram](ppo/docs/assets/six_transformer_v11_architecture.png)

### 中文版

![Joker-Zero v11 中文模型结构图](ppo/docs/assets/six_transformer_v11_architecture_zh.png)

The full design comparison is in
[`ppo/docs/JOKER_ZERO_DESIGN.md`](ppo/docs/JOKER_ZERO_DESIGN.md).

## Joker-Zero-Flash

Joker-Zero-Flash is an independent smaller training branch inside this repository. It preserves
the complete Joker-Zero observation contract, conditioning, semantic effects, shared entity
pool, action heads, dynamic Token buckets, PPO settings, curriculum boundaries, validation, and
20-increment stage warmup. The only model change is:

```text
Joker-Zero:       6 physical blocks, recurrent core twice = 10 effective passes
Joker-Zero-Flash: 3 physical blocks, executed once = 3 effective passes, no loop
```

| Model | Physical blocks | Loop | Effective passes | Parameters |
| --- | ---: | --- | ---: | ---: |
| Joker-Zero | 6 | fixed recurrent core x2 | 10 | 7,921,368 |
| Joker-Zero-Flash | 3 | none | 3 | 5,182,104 |

Flash lives in [`ppo/src/prnt/Joker_Zero_Flash`](ppo/src/prnt/Joker_Zero_Flash) with a separate
training run directory and does not overwrite the original Joker-Zero model.

### Live training dashboard

![Joker-Zero-Flash live training dashboard](ppo/docs/assets/joker-zero-flash-training-dashboard.png)

## Joker-Zero-Flash-Inf

Joker-Zero-Flash-Inf is the White-stake endless specialization. The current formal run starts from
random initialization, trains only the Blue deck, and continues after Ante 8 until Game Over or its
decision limit. The earlier 15-deck continuation run is preserved as a separate historical run.

```text
normal blind clear = 0.08 * sqrt(Ante)
Boss blind clear   = 1.5 * normal clear reward
score progress     = 0.25 * clear reward * delta(sqrt(chips/target))
terminal failure   = -0.10
free ordering move = -0.001
```

The 2B-decision Blue run begins at `1e-3/5e-4` Muon/Adam, then decays to
`1.25e-4/6.25e-5` for 300–500M, `1.0e-4/5.0e-5` for 500–750M, and
`7.5e-5/3.75e-5` for 750M–1B. The extension then uses `6e-5/3e-5` for 1–1.25B,
`5e-5/2.5e-5` for 1.25–1.5B, `4e-5/2e-5` for 1.5–1.75B, and `3e-5/1.5e-5`
for 1.75–2B. Stages 1–8 use twenty warmup increments; all refinement stages apply their target LR
immediately. Checkpoints and endless Blue-deck DEV-500 validation run every 10M decisions.

Code lives independently in
[`ppo/src/prnt/Joker_Zero_Flash_Inf`](ppo/src/prnt/Joker_Zero_Flash_Inf), with run details in
[`training/Joker-Zero-Flash-Inf-Blue`](training/Joker-Zero-Flash-Inf-Blue).

### Golden 1B continuation

The active continuation starts from the latest Blue checkpoint at absolute step `1.472B` and adds
another `1B` decisions. It is Blue-only and remains endless:

- Training Stake mix: **80% Gold + 20% uniformly sampled White–Orange**.
- Exact table: 28 Gold entries plus one entry for each lower Stake in a 35-entry sampler.
- Validation: Gold Stake, Blue, DEV-32 every 10M decisions.
- Learning rates: `1e-4/5e-5` for the first 250M with 20-update warmup, then
  `7.5e-5/3.75e-5`, `5e-5/2.5e-5`, and `3e-5/1.5e-5` at 250M intervals.
- Model, EMA, optimizers, and absolute global step continue without reset.
- The dashboard shows the additional Golden budget as `0 / 1B`.
- First published checkpoint:
  [`joker-zero-flash-inf-blue-golden-first-1480m-20261217`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-golden-first-1480m-20261217).

Configuration and status:
[`training/Joker-Zero-Flash-Inf-Blue-Golden`](training/Joker-Zero-Flash-Inf-Blue-Golden).

The currently verified best checkpoint is the 1.06B-step Blue endless policy:

- Release:
  [`joker-zero-flash-inf-blue-best-1060m-20261216`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-best-1060m-20261216)
- DEV-32 mean final Ante: `11.21875`
- DEV-32 Ante-8 completion rate: `96.875%`
- TEST-256 Ante-8 completion rate: `92.97%`
- TEST-256 mean final score: `2,600,002`
- TEST-256 maximum final score: `247,247,904`
- TEST-256 maximum single-Blind score: `939,771,422`
- SHA-256:
  `1af86c35c26a98d3dd0880804b463d7d1368637c5f8336ff6c7cd18d413e8364`

## Model

- Six distinct Entity Transformer blocks: one prelude, four recurrent core blocks executed
  twice, and one coda.
- `d_model=256`, `n_heads=4`, `d_ff=672`, `d_subset=64`.
- 7,921,368 parameters.
- 2,284 global context values, including a 255-card public deck set and 64 ordered Tag records.
- A shared 255-entity pool with 88 dynamic card features each, plus one Global Token. Entity kind
  is carried by `tok_kind`; no zone receives a fixed preallocated offset.
- 637 x 16 exact legal-play score previews.
- 4,090 semantic actions, using a shared action-type x runtime-token pointer for inventory,
  ordering, and target selection.
- Two-timescale SMDP PPO with Muon/AdamW and EMA checkpoint selection.

The representation contract is documented in
[`ppo/docs/OBSERVATION_SEMANTICS.md`](ppo/docs/OBSERVATION_SEMANTICS.md). The formal training
protocol is in [`ppo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md`](ppo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md),
the v11 shared-pool/microbatch study is in
[`ppo/docs/SIX_TRANSFORMER_V11_SHARED_POOL.md`](ppo/docs/SIX_TRANSFORMER_V11_SHARED_POOL.md), and
the measured tuning study is in
[`ppo/docs/SIX_TRANSFORMER_TUNING_20261210.md`](ppo/docs/SIX_TRANSFORMER_TUNING_20261210.md).

## Curriculum execution

The exact 300M-decision curriculum used by the current run is:

| Stage | Target Stake behavior | Train until | Evaluation / save cadence |
| --- | --- | ---: | ---: |
| White | 100% White, all 15 decks | 20M | every 50 updates |
| Red | 90% Red + 10% White, all 15 decks | 40M | every 50 updates |
| Green | 90% Green + 10% White/Red, all 15 decks | 60M | every 50 updates |
| Black | 90% Black + 10% White-Green, all 15 decks | 80M | every 50 updates |
| Blue | 90% Blue + 10% White-Black, all 15 decks | 100M | every 50 updates |
| Purple | 90% Purple + 10% White-Blue, all 15 decks | 120M | every 50 updates |
| Orange | 90% Orange + 10% White-Purple, all 15 decks | 140M | every 50 updates |
| Gold | 90% Gold + 10% uniform White-Orange | 300M | every 250 updates |

The first seven stages each add 20M decisions, for 140M total. Gold adds the remaining 160M and
finishes at 300M.

### Mixed-deck training

- Every stage trains all 15 decks; the curriculum changes Stake difficulty, not deck identity.
- On every environment reset, including automatic episode reset, the deck is sampled uniformly
  from all 15 standard decks: Red, Blue, Yellow, Green, Black, Magic, Nebula, Ghost, Abandoned,
  Checkered, Zodiac, Painted, Anaglyph, Plasma, and Erratic.
- Deck sampling and Stake sampling are independent. Gold therefore combines a uniform 15-deck
  sampler with its 90/10 Gold-versus-earlier-Stake sampler.
- Rollouts are mixed within each 40,000-decision update rather than assembling separate
  per-deck phases. Episode lengths differ naturally between decks.
- The sampler sequence is deterministic for a fixed environment seed, while distinct
  environments keep independent RNG streams.
- Evaluation is exhaustive: every checkpoint is evaluated on fixed seeds for each of the 15
  decks, so one deck cannot hide poor performance behind the mixed-deck aggregate.
- Every per-deck result is persisted: `metrics.jsonl` gets flat `eval_deck_*` fields and
  `diagnostics.jsonl` gets the same structured data under `evaluation.per_deck`.

### Stage LR warmup

Every new stage starts at zero LR, then uses
`0 → 5% → 10% → ... → 90% → 95% → 100%` of its scheduled
Muon/Adam rates. This is one zero-rate update plus twenty nominal warmup increments, or 800K
decisions at 40K decisions/update. The optimizer state is retained. A same-stage resume preserves
the warmup counter; crossing a stage boundary resets it.

### Stage lifecycle

1. **Stage 1:** initialize a fresh `SixTransformerRepNet`, create the stage directory, and train
   White from step 0 to 20M.
2. **Every following stage:** resume only from the preceding stage's `latest.pt`, reset
   stage-specific evaluation history, apply that stage's entropy, target-KL, and scheduled
   learning rate, and restart LR warmup from zero.
3. **Within each stage:** run 160 environments x 250 decisions = 40,000 decisions per PPO
   update. Every reset samples one of all 15 decks and the stage's Stake sampler.
4. **Evaluation:** evaluate the EMA policy every 50 updates (White-Orange) or 250 updates (Gold)
   using 32 fixed DEV-500 seeds for each of the 15 decks.
5. **Selection and save:** `best.pt` is selected by win rate then mean Ante; `latest.pt` is
   saved for safe continuation. Gold also retains periodic evaluation checkpoints.
6. **Stage completion:** copy the final `latest.pt` to
   `checkpoints/NN-step-XXXXXXXXXXXX.pt`, update the run-level checkpoint, and then start the
   next stage from that exact checkpoint.
7. **Gold specialization:** use the 90/10 Gold-to-earlier-Stake reset sampler without changing
   the learning rate. Saved-state late-Ante replay remains disabled.
8. **Interruption recovery:** rerunning the curriculum recovers completed stages from
   `checkpoints/` or resumes an interrupted stage from its `stages/NN-stake/latest.pt`.

### Update pipeline

1. **Rollout:** each PPO update runs 160 parallel environments for 250 sequential decisions,
   yielding 40,000 environment decisions. Every reset independently samples one of the 15 decks
   and the configured Stake distribution. Completed episodes are automatically reset.
2. **Observation and reward collection:** the Rust environment writes global features, Entity
   tokens, exact legal-play previews, action masks, phase labels, rewards, terminal flags, and
   episode metrics directly into preallocated buffers. Training copies these rows into pinned
   host memory before moving microbatches to the GPU.
3. **Two-timescale GAE:** tactical in-blind decisions and slow shop/blind/pack decisions receive
   separate value heads and GAE traces. Macro GAE skips through tactical steps, while tactical
   GAE cuts and bootstraps at each macro boundary.
4. **PPO update:** advantages are standardized separately for tactical and macro decisions.
   PPO runs for two epochs with minibatch 8,192 and per-bucket gradient accumulation. The small
   12-48 token buckets retain microbatch 896; tail sizes are 768/640/512/512/448/256/160/112/80
   for 64/80/96/116/128/160/192/224/256.
5. **Optimization:** Muon updates hidden 2D Transformer matrices; AdamW updates embeddings,
   norms, FiLM adapters, relation biases, and policy/value heads. EMA tracks the evaluated
   policy.
6. **Evaluation and selection:** the EMA model is evaluated every 50 updates in White-Orange
   stages and every 250 updates in Gold. Each DEV-500 evaluation uses 32 fixed seeds per deck,
   covering all 15 decks. Win rate selects `best.pt`; `latest.pt` is used for safe resume.
7. **Checkpointing:** policy, EMA, both optimizer states, global step, update index, evaluation
   state, LR scale, model config, observation schema, action schema, and curriculum metadata are
   saved atomically and fsynced.
8. **Stage progression:** each stage resumes from the immediately preceding stage's `latest.pt`
   and trains to its global step boundary. Every new stage uses a zero-LR update followed by a
   twenty-step linear ramp to its scheduled rate; same-stage resumes preserve warmup progress. Gold uses a reset
   sampler of 90% Gold and 10% uniformly replayed earlier stakes.

The currently active formal run is `Joker-Zero-Flash-v1-20261211`. Its exact generated
configuration is committed in
[`training/Joker-Zero-Flash/curriculum_config.json`](training/Joker-Zero-Flash/curriculum_config.json),
and launch/progress notes are in
[`training/Joker-Zero-Flash/STATUS.md`](training/Joker-Zero-Flash/STATUS.md). The original
Joker-Zero configuration and code remain unchanged and independently resumable.

## Reproduce

Requirements: Python 3.12, Rust 1.88+, `uv`, Git, a C/C++ linker toolchain, network access for the
first dependency build, at least 32 GB RAM, and roughly 30 GB free disk. The measured tail
microbatch schedule keeps the 256-token capacity within a 16 GB NVIDIA GPU.

```bash
cd ppo
uv sync
uv run pytest -q
```

Start the 300M-step curriculum:

```bash
./training/Joker-Zero-Flash/run.sh
```

The script creates `training/runs/Joker-Zero-Flash-v1-20261211`. Checkpoints, run logs,
and
evaluation output are intentionally excluded from Git and should be published separately.
Stage checkpoints are published in
[`training/CHECKPOINTS.md`](training/CHECKPOINTS.md).

## Evaluate

```bash
cd ppo
uv run python scripts/eval_matrix.py path/to/latest.pt --split DEV-500 --no-ema
```

The strict checkpoint loader rejects incompatible model, observation, or action schemas.

## Provenance

The training and simulation machinery originated from the MIT-licensed PRNT project and uses the
MIT-licensed `jackdaw-balatro` rules engine as its pinned Rust dependency. See `NOTICE.md`.

Balatro is a game by LocalThunk/Playstack. Joker-Zero is an independent research project and is
not affiliated with or endorsed by them.

---

# Joker-Zero 中文版

[English](#joker-zero) | **中文**

Joker-Zero 是一个独立、从零训练的 Balatro 强化学习项目。仓库包含经过审计的
`Six_Tranformer_Rep` 模型、Rust 向量化环境、PPO 课程、评估工具、测试和部署代码，用于复现本轮
训练。

当前模型覆盖全部 15 个标准牌组和 8 个 Stake，总训练预算为 3 亿个环境决策。

## 灵感与归属

Joker-Zero 受 [PRNT](https://github.com/njiedev/PRNT) 启发，并借鉴其部分 Entity Transformer
和 two-timescale PPO 训练思路，同时复用其 MIT 许可下的部分工程组件。Joker-Zero 的观测契约、
语义表征、动作容量、课程配置、审计、调参和当前训练运行均在本仓库中独立开发和验证。

Joker-Zero 不是 PRNT 的官方版本，与 PRNT 维护者没有隶属关系，也不声称复现 PRNT 已公开的
benchmark 结果。

### 相对 PRNT 的核心差异

- **循环深度：** 使用 6 个物理 Entity Transformer block，其中 4 个核心 block 共享参数并执行
  两次，共产生 10 次有效 block application，同时不复制核心参数。
- **扩展观测：** 在 272 维兼容核心上扩展到 2,284 维，并加入 255 条公开牌组记录和 64 个有序
  Tag 记录。
- **更丰富的实体状态：** 单一共享 255 槽实体池、每槽 88 个动态特征，并支持
  `1 Global + 最多 255 实体 = 256 Token` 序列；显式表示 Perishable、动态 ability、To Do List 目标、
  Pillar 历史出牌和精确出牌预览。
- **结构化融合：** 使用独立的 deck-set、Blind-slot、有序 Tag、Stake/Deck/Boss/context
  embedding 和 FiLM，而不是单一 flatten-and-project 表示。
- **语义效果：** 使用 28 个 effect 维度表达计分、经济、复制、修改、随机性、联动、目标选择
  和 Perishable 紧急度。
- **全牌组课程：** 15 个牌组共同通过 8 阶段、3 亿决策课程，最后以 90% Gold + 10% 早期 Stake
  的混合继续训练。
- **实测调参与可靠性：** 共享实体池不再固定切分 Hand/Joker/Consumable 区段，并支持原有小桶与
  `128/160/192/224/256` 长尾桶；
  microbatch 按执行桶动态调整，小桶保持 896；Muon/Adam 使用 PRNT 递减学习率。
- **审计修复：** 所有实体动作都按运行时实际区域大小构造掩码；公开 `player_view` 的决策字段
  已补齐；Muon 只接收隐藏 block 矩阵；正式课程关闭保存状态回放。

完整设计对比见
[`ppo/docs/JOKER_ZERO_DESIGN.md`](ppo/docs/JOKER_ZERO_DESIGN.md)。

## Joker-Zero-Flash

Joker-Zero-Flash 是仓库中的独立小模型训练分支。它完整继承 Joker-Zero 的观测、条件融合、
语义效果、共享实体池、动作头、动态 Token 桶、PPO、课程边界、验证和每阶段 20 段 warmup。
唯一改变是：

```text
Joker-Zero：       6 个物理 Block，核心循环 2 次，共 10 次有效执行
Joker-Zero-Flash： 3 个物理 Block，单次执行，共 3 次有效执行，不使用 loop
```

| 模型 | 物理 Block | Loop | 有效执行次数 | 参数量 |
| --- | ---: | --- | ---: | ---: |
| Joker-Zero | 6 | 固定核心循环 2 次 | 10 | 7,921,368 |
| Joker-Zero-Flash | 3 | 无 | 3 | 5,182,104 |

Flash 使用独立目录 [`ppo/src/prnt/Joker_Zero_Flash`](ppo/src/prnt/Joker_Zero_Flash)，不会覆盖
原有 Joker-Zero 模型或训练配置。

### 实时训练面板

![Joker-Zero-Flash 实时训练面板](ppo/docs/assets/joker-zero-flash-training-dashboard.png)

## Joker-Zero-Flash-Inf

Joker-Zero-Flash-Inf 是 White stake 无尽模式。当前正式训练从随机初始化开始，只训练蓝色牌组，
并在 Ante 8 之后继续打到 Game Over 或决策上限；此前的 15 牌组续训作为独立历史运行保留。

```text
普通 Blind 通关 = 0.08 × sqrt(当前 Ante)
Boss Blind 通关 = 普通奖励 × 1.5
分数进度奖励    = 0.25 × 通关奖励 × Δ(sqrt(chips / target))
失败终局        = -0.10
空闲排序动作    = -0.001
```

Blue 从零训练共 2B decisions，Muon/Adam 初始为 `1e-3/5e-4`，并在 300–500M 使用
`1.25e-4/6.25e-5`、500–750M 使用 `1.0e-4/5.0e-5`、750M–1B 使用
`7.5e-5/3.75e-5`。1B 后继续使用 `6e-5/3e-5`、`5e-5/2.5e-5`、
`4e-5/2e-5`、`3e-5/1.5e-5`，每 250M 降一档，直到 2B。前 8 阶段执行 20 段线性
warmup，后续细分阶段均直接使用目标学习率，不再 warmup；每 10M decisions 保存
checkpoint，并执行 Blue 牌组的无尽 DEV-500 验证。实时面板显示 Ante、胜率、Rounds、平均终局
分数、历史最高分和动态 Token 桶。

代码位于独立目录
[`ppo/src/prnt/Joker_Zero_Flash_Inf`](ppo/src/prnt/Joker_Zero_Flash_Inf)，训练配置和说明位于
[`training/Joker-Zero-Flash-Inf-Blue`](training/Joker-Zero-Flash-Inf-Blue)。

### Golden 1B 续训

当前新阶段从绝对步数 `1.472B` 的最新 Blue 权重继续，再增加 `1B` decisions；仍然只训练 Blue
牌组并保持无尽模式：

- 训练 Stake 混合：**80% Gold + 20% 均匀抽取 White–Orange**。
- 精确实现：35 项采样表中 28 项为 Gold，其余 7 个低难度各 1 项。
- 验证：每 10M steps 在 Gold Stake、Blue 牌组上执行 DEV-32 无尽验证。
- 学习率：前 250M 为 `1e-4/5e-5` 并使用 20-update warmup，之后每 250M 降为
  `7.5e-5/3.75e-5`、`5e-5/2.5e-5`、`3e-5/1.5e-5`。
- 模型、EMA、优化器与绝对全局步数连续保留，不重置模型。
- 监控台将新追加预算显示为 `0 / 1B`。
- 已发布的第一个 Golden 检查点：
  [`joker-zero-flash-inf-blue-golden-first-1480m-20261217`](https://github.com/DYHAI/Joker-Zero/releases/tag/joker-zero-flash-inf-blue-golden-first-1480m-20261217)。

配置与状态：
[`training/Joker-Zero-Flash-Inf-Blue-Golden`](training/Joker-Zero-Flash-Inf-Blue-Golden)。

## 模型

- 6 个不同的 Entity Transformer block：1 个 prelude、4 个执行两次的 recurrent core、1 个 coda。
- `d_model=256`、`n_heads=4`、`d_ff=672`、`d_subset=64`。
- 7,921,368 个参数。
- 2,284 维全局上下文，包括 255 张公开 deck set 和 64 个有序 Tag。
- 单一共享 255 槽实体池，每槽 88 个动态卡牌特征，加 1 个 Global Token；实体类型由
  `tok_kind` 表示，不再为各类型预分配固定偏移；有效 Token 动态压缩到
  `12/16/24/32/48/64/80/96/116/128/160/192/224/256` 长度桶。
- 637 × 16 维合法出牌精确分数预览。
- 4,090 个语义动作，其中库存、排序和目标选择动作统一使用“动作类型 × 运行时 Token 指针”。
- Two-timescale SMDP PPO、Muon/AdamW 和 EMA checkpoint 选择。

表征契约见
[`ppo/docs/OBSERVATION_SEMANTICS.md`](ppo/docs/OBSERVATION_SEMANTICS.md)。正式训练协议见
[`ppo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md`](ppo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md)，
v11 共享实体池与动态 microbatch 研究见
[`ppo/docs/SIX_TRANSFORMER_V11_SHARED_POOL.md`](ppo/docs/SIX_TRANSFORMER_V11_SHARED_POOL.md)，
实测调参研究见
[`ppo/docs/SIX_TRANSFORMER_TUNING_20261210.md`](ppo/docs/SIX_TRANSFORMER_TUNING_20261210.md)。

## 课程训练过程

当前正式运行所使用的完整 3 亿决策课程如下：

| 阶段 | 目标 Stake 行为 | 训练到 | 评估/保存频率 |
| --- | --- | ---: | ---: |
| White | 100% White，全部 15 牌组 | 20M | 每 50 updates |
| Red | 90% Red + 10% White，全部 15 牌组 | 40M | 每 50 updates |
| Green | 90% Green + 10% White/Red，全部 15 牌组 | 60M | 每 50 updates |
| Black | 90% Black + 10% White–Green，全部 15 牌组 | 80M | 每 50 updates |
| Blue | 90% Blue + 10% White–Black，全部 15 牌组 | 100M | 每 50 updates |
| Purple | 90% Purple + 10% White–Blue，全部 15 牌组 | 120M | 每 50 updates |
| Orange | 90% Orange + 10% White–Purple，全部 15 牌组 | 140M | 每 50 updates |
| Gold | 90% Gold + 10% 均匀 White–Orange | 300M | 每 250 updates |

前七个阶段各增加 20M 决策，共 140M；Gold 再增加 160M，最终仍为 300M。

### 15 牌组混训

- 每个阶段都混训全部 15 个牌组；课程改变的是 Stake 难度，而不是把牌组拆成不同训练阶段。
- 每次环境 reset，包括 episode 自动 reset，都会从 15 个标准牌组中均匀独立采样：Red、Blue、
  Yellow、Green、Black、Magic、Nebula、Ghost、Abandoned、Checkered、Zodiac、Painted、
  Anaglyph、Plasma、Erratic。
- 牌组 sampler 与 Stake sampler 相互独立。到 Gold 阶段时，就是“15 牌组均匀采样”叠加
  “90% Gold + 10% 早期 Stake”采样。
- 每个 40,000 决策 update 的 rollout 本身就是混合牌组数据，不会按牌组拆成独立训练块；
  不同牌组的 episode 长度自然不同。
- 对固定 environment seed，采样序列可复现；不同并行环境维持独立 RNG stream。
- 评估不会只看混合牌组总胜率，而是在 15 个牌组上分别使用固定 seed 评估，避免某个牌组
  被总体指标掩盖。
- 每个牌组的独立结果都会持久化：`metrics.jsonl` 保存 `eval_deck_*` 扁平字段，
  `diagnostics.jsonl` 同时在 `evaluation.per_deck` 下保存结构化结果。

### 阶段学习率 warmup

每次进入新阶段，学习率先归零，再按目标 Muon/Adam 学习率的
`0 → 5% → 10% → ... → 90% → 95% → 100%` 线性上升。
即 1 个零学习率 update 加 20 个增量 update；每 update 40,000 决策时共 80 万决策。
优化器状态保留；同阶段续训保留 warmup 进度，切换阶段
则重新归零。

### 阶段执行流程

1. **第一阶段：** 全新初始化 `SixTransformerRepNet`，创建 White stage 目录，从全局 step 0
   训练到 10M。
2. **后续每个阶段：** 只从上一阶段的 `latest.pt` 继续，重置该阶段的评估历史，并应用该阶段的
   entropy、target-KL 和学习率；新阶段从零学习率重新 warmup。
3. **阶段内部：** 每次 PPO update 使用 160 个环境 × 250 决策 = 40,000 个决策。每次 reset
   从全部 15 个牌组中采样，并按照当前阶段的 Stake sampler 采样难度。
4. **评估：** White–Orange 每 50 updates 评估一次，Gold 每 250 updates 评估一次；每个牌组
   使用 DEV-500 中固定 32 个 seed，总计覆盖 15 个牌组。
5. **选模与保存：** 先按胜率、再按平均 Ante 选择 `best.pt`；`latest.pt` 用于安全续训。
   Gold 额外保留周期性 evaluation checkpoint。
6. **阶段完成：** 将阶段最终 `latest.pt` 复制为
   `checkpoints/NN-step-XXXXXXXXXXXX.pt`，更新 run 级 checkpoint，再从该精确 checkpoint
   进入下一阶段。
7. **Gold 特殊训练：** 使用 90% Gold + 10% 早期 Stake 的 reset sampler，学习率保持不变；
   保存状态的高 Ante 回放保持关闭。
8. **中断恢复：** 再次运行 curriculum 时，会从 `checkpoints/` 恢复已完成阶段，或从
   `stages/NN-stake/latest.pt` 恢复当前中断阶段。

### 单次 Update 内部流程

1. **Rollout：** 每次 PPO update 使用 160 个并行环境，每个环境连续决策 250 步，共收集
   40,000 个环境决策。每次 reset 都会独立采样 15 个牌组之一和当前阶段配置的 Stake 分布；
   结束的 episode 自动 reset。
2. **观测与奖励收集：** Rust 环境把全局特征、Entity token、合法出牌精确预览、动作 mask、
   阶段标签、reward、终止标记和 episode 指标直接写入预分配 buffer。训练先复制到 pinned
   host memory，再按 microbatch 搬到 GPU。
3. **Two-timescale GAE：** blind 内的 tactical 动作与 shop/blind/pack 的 macro 动作使用独立
   value head 和 GAE trace。Macro GAE 跨过中间 tactical 步；Tactical GAE 在 macro 边界切断
   并 bootstrap。
4. **PPO 更新：** tactical 与 macro advantage 分别标准化。PPO 训练 2 epochs，minibatch 为
   8,192，并按 Token 桶分组后动态设置 microbatch；12-48 Token 小桶保持 896，长尾桶按
   768/640/512/512/448/256/160/112/80 依次降低；同时应用 clipping、target-KL 提前停止、
   entropy、value loss 和 gradient clipping。
5. **优化器：** Muon 更新 Transformer 隐藏二维矩阵；AdamW 更新 embedding、norm、FiLM
   adapter、relation bias 和 policy/value heads。EMA 保存用于评估和选模的平滑策略。
6. **评估与选模：** White–Orange 阶段每 50 updates 评估一次，Gold 每 250 updates 评估一次。
   每次在 DEV-500 上固定抽取每个牌组 32 个 seed，覆盖全部 15 个牌组。按胜率选择
   `best.pt`，`latest.pt` 用于安全恢复。
7. **Checkpoint：** 原子保存并 fsync policy、EMA、两个 optimizer state、global step、
   update index、评估状态、LR scale、model config、observation schema、action schema 和课程元数据。
8. **阶段切换：** 每个阶段只从上一阶段 `latest.pt` 继续，并训练到自己的全局 step 边界。
   每次切换先执行 1 个零学习率 update，再用 20 个增量线性升至该阶段目标学习率；同阶段续训
   保留 warmup 进度。Gold reset 采样为 90% Gold + 10% 均匀重放的早期 Stake。

当前正式运行名为 `Joker-Zero-Flash-v1-20261211`。完整生成配置已提交到
[`training/Joker-Zero-Flash/curriculum_config.json`](training/Joker-Zero-Flash/curriculum_config.json)，
启动和进度记录见 [`training/Joker-Zero-Flash/STATUS.md`](training/Joker-Zero-Flash/STATUS.md)。
原 Joker-Zero 的代码和配置保持不变，仍可独立恢复。

## 复现

要求：Python 3.12、Rust 1.88+、`uv`、Git、C/C++ 链接工具链，首次构建依赖时需要网络访问；
建议至少 32 GB 内存和约 30 GB 可用磁盘。v11 按 Token 桶动态使用 microbatch，
从小桶 896 逐步降低到 256 Token 桶的 80，已按 16 GB NVIDIA GPU 实测。

```bash
cd ppo
uv sync
uv run pytest -q
```

启动 3 亿步课程：

```bash
./training/Joker-Zero-Flash/run.sh
```

脚本会创建 `training/runs/Joker-Zero-Flash-v1-20261211`。checkpoint、运行日志和评估输出
不进入 Git，应单独发布。

## 评估

```bash
cd ppo
uv run python scripts/eval_matrix.py path/to/latest.pt --split DEV-500 --no-ema
```

严格 checkpoint loader 会拒绝不兼容的模型、观测或动作 schema。

## 来源说明

训练和模拟基础设施源自 MIT 许可的 PRNT 项目，并固定使用 MIT 许可的 `jackdaw-balatro`
规则引擎作为 Rust 依赖。详见 `NOTICE.md`。

Balatro 由 LocalThunk/Playstack 开发。Joker-Zero 是独立研究项目，与上述主体没有隶属或背书关系。
