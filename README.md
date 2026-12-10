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
- **Expanded observation:** the legacy 272-value core is extended to 1,315 values, with a
  128-record public deck set and 32 ordered Tag records.
- **Richer Entity state:** 58 slots and 46 dynamic features per entity; Perishable, dynamic
  ability tables, To Do List targets, anti-boss history, and exact play previews are explicit.
- **Structured fusion:** dedicated deck-set, Blind-slot, ordered-Tag, Stake/Deck/Boss/context
  embeddings and FiLM conditioning replace a single flatten-and-project representation.
- **Semantic effects:** 28 effect dimensions model scoring, economy, copying, modification,
  randomization, synergy, targeting, and Perishable urgency.
- **All-deck curriculum:** all 15 decks advance through an eight-stage 300M-decision curriculum,
  ending with a 90/10 Gold-to-earlier-stake mix.
- **Measured tuning and reliability:** production microbatch benchmarking selected 1,536;
  White-stage LR is `1e-3 / 5e-4`; schema checks, capacity assertions, atomic saves, and strict
  live/eval loaders are used for reproducible training.

The full design comparison is in
[`grpo/docs/JOKER_ZERO_DESIGN.md`](grpo/docs/JOKER_ZERO_DESIGN.md).

## Model

- Six distinct Entity Transformer blocks: one prelude, four recurrent core blocks executed
  twice, and one coda.
- `d_model=256`, `n_heads=4`, `d_ff=672`, `d_subset=64`.
- 8,281,880 parameters.
- 1,315 global context values, including a 128-card public deck set and 32 ordered Tag records.
- 58 entity slots with 46 dynamic card features each.
- 637 x 16 exact legal-play score previews.
- 1,381 semantic actions.
- Two-timescale SMDP PPO with Muon/AdamW and EMA checkpoint selection.

The representation contract is documented in
[`grpo/docs/OBSERVATION_SEMANTICS.md`](grpo/docs/OBSERVATION_SEMANTICS.md). The formal training
protocol is in [`grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md`](grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md),
and the measured tuning study is in
[`grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md`](grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md).

## Training process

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
   PPO runs for two epochs with minibatch 8,192 and gradient accumulation in microbatches of
   1,536. Clipping, target-KL early stopping, entropy regularization, value loss, and gradient
   clipping are applied exactly as recorded in the curriculum.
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
   and trains to its global step boundary. Gold adds late-Ante Boss practice and plateau LR
   decay; its reset sampler is 90% Gold and 10% uniformly replayed earlier stakes.

The currently active formal run is `Six_Tranformer_Rep-v1-20261210`. Its exact generated
configuration is committed in [`training/curriculum_config.json`](training/curriculum_config.json),
and launch/progress notes are in [`training/STATUS.md`](training/STATUS.md).

## Reproduce

Requirements: Python 3.12, Rust 1.88+, `uv`, and an NVIDIA GPU for training.

```bash
cd grpo
uv sync
uv run pytest -q
```

Start the 300M-step curriculum:

```bash
./training/run.sh
```

The script creates `training/runs/Six_Tranformer_Rep-v1-20261210`. Checkpoints, run logs, and
evaluation output are intentionally excluded from Git and should be published separately.

## Evaluate

```bash
cd grpo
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
- **扩展观测：** 在 272 维兼容核心上扩展到 1,315 维，并加入 128 条公开牌组记录和 32 个有序
  Tag 记录。
- **更丰富的实体状态：** 58 个实体槽、每槽 46 个动态特征；显式表示 Perishable、动态 ability、
  To Do List 目标、Pillar 历史出牌和精确出牌预览。
- **结构化融合：** 使用独立的 deck-set、Blind-slot、有序 Tag、Stake/Deck/Boss/context
  embedding 和 FiLM，而不是单一 flatten-and-project 表示。
- **语义效果：** 使用 28 个 effect 维度表达计分、经济、复制、修改、随机性、联动、目标选择
  和 Perishable 紧急度。
- **全牌组课程：** 15 个牌组共同通过 8 阶段、3 亿决策课程，最后以 90% Gold + 10% 早期 Stake
  的混合继续训练。
- **实测调参与可靠性：** 生产形状测试选择 microbatch 1536；White 阶段学习率为
  `1e-3 / 5e-4`；使用 schema 校验、容量断言、原子保存和统一的严格评估/直播加载器保证可复现性。

完整设计对比见
[`grpo/docs/JOKER_ZERO_DESIGN.md`](grpo/docs/JOKER_ZERO_DESIGN.md)。

## 模型

- 6 个不同的 Entity Transformer block：1 个 prelude、4 个执行两次的 recurrent core、1 个 coda。
- `d_model=256`、`n_heads=4`、`d_ff=672`、`d_subset=64`。
- 8,281,880 个参数。
- 1,315 维全局上下文，包括 128 张公开 deck set 和 32 个有序 Tag。
- 58 个实体槽，每槽 46 个动态卡牌特征。
- 637 × 16 维合法出牌精确分数预览。
- 1,381 个语义动作。
- Two-timescale SMDP PPO、Muon/AdamW 和 EMA checkpoint 选择。

表征契约见
[`grpo/docs/OBSERVATION_SEMANTICS.md`](grpo/docs/OBSERVATION_SEMANTICS.md)。正式训练协议见
[`grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md`](grpo/docs/SIX_TRANSFORMER_TRAINING_PROTOCOL.md)，
实测调参研究见
[`grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md`](grpo/docs/SIX_TRANSFORMER_TUNING_20261210.md)。

## 训练流程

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
   8,192，并用 1,536 microbatch 做梯度累积；同时应用 clipping、target-KL 提前停止、
   entropy、value loss 和 gradient clipping。
5. **优化器：** Muon 更新 Transformer 隐藏二维矩阵；AdamW 更新 embedding、norm、FiLM
   adapter、relation bias 和 policy/value heads。EMA 保存用于评估和选模的平滑策略。
6. **评估与选模：** White–Orange 阶段每 50 updates 评估一次，Gold 每 250 updates 评估一次。
   每次在 DEV-500 上固定抽取每个牌组 32 个 seed，覆盖全部 15 个牌组。按胜率选择
   `best.pt`，`latest.pt` 用于安全恢复。
7. **Checkpoint：** 原子保存并 fsync policy、EMA、两个 optimizer state、global step、
   update index、评估状态、LR scale、model config、observation schema、action schema 和课程元数据。
8. **阶段切换：** 每个阶段只从上一阶段 `latest.pt` 继续，并训练到自己的全局 step 边界。
   Gold 阶段增加高 Ante Boss practice 和 plateau LR decay；reset 采样为 90% Gold +
   10% 均匀重放的早期 Stake。

当前正式运行名为 `Six_Tranformer_Rep-v1-20261210`。完整生成配置已提交到
[`training/curriculum_config.json`](training/curriculum_config.json)，启动和进度记录见
[`training/STATUS.md`](training/STATUS.md)。

## 复现

要求：Python 3.12、Rust 1.88+、`uv`，训练需要 NVIDIA GPU。

```bash
cd grpo
uv sync
uv run pytest -q
```

启动 3 亿步课程：

```bash
./training/run.sh
```

脚本会创建 `training/runs/Six_Tranformer_Rep-v1-20261210`。checkpoint、运行日志和评估输出
不进入 Git，应单独发布。

## 评估

```bash
cd grpo
uv run python scripts/eval_matrix.py path/to/latest.pt --split DEV-500 --no-ema
```

严格 checkpoint loader 会拒绝不兼容的模型、观测或动作 schema。

## 来源说明

训练和模拟基础设施源自 MIT 许可的 PRNT 项目，并固定使用 MIT 许可的 `jackdaw-balatro`
规则引擎作为 Rust 依赖。详见 `NOTICE.md`。

Balatro 由 LocalThunk/Playstack 开发。Joker-Zero 是独立研究项目，与上述主体没有隶属或背书关系。
