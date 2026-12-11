# V9 dynamic stage checkpoints

Release tag: `v9-dynamic-stage-checkpoints-20261211`

Release page:
[DYHAI/Joker-Zero v9 dynamic stage checkpoints](https://github.com/DYHAI/Joker-Zero/releases/tag/v9-dynamic-stage-checkpoints-20261211)

These files are distributed as GitHub Release assets because each resumable checkpoint is about
110 MiB, above GitHub's normal 100 MiB Git-file limit. They are not stored in Git history. Every
completed stage has one final checkpoint. At publication time, Orange had just completed and Gold
had started from the Orange final checkpoint.

## Checkpoint contract

- Model: `SixTransformerRepNet`, release v9
- Observation schema: v8
- Parameters: 8,290,072
- Entity capacity: 115 fixed slots plus one Global Token
- Token execution: dynamic `12/16/24/32/48/64/80/96/116` buckets
- Action space: 1,470
- PPO: 2 epochs, minibatch 8,192, microbatch 896
- Learning rates: PRNT decay schedule from `1e-3/5e-4` to `1.25e-4/6.25e-5`
- Checkpoint contents: policy, EMA, Muon state, AdamW state, global step, update index,
  model/observation/action metadata, evaluation history, and resume state

## Files

| Stage | Kind | Global step | Update | Release asset |
| --- | --- | ---: | ---: | --- |
| White | Final | 10,000,000 | 250 | [`v9-dynamic-white-final-step-010000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-white-final-step-010000000.pt) |
| Red | Final | 20,000,000 | 500 | [`v9-dynamic-red-final-step-020000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-red-final-step-020000000.pt) |
| Green | Final | 30,000,000 | 750 | [`v9-dynamic-green-final-step-030000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-green-final-step-030000000.pt) |
| Black | Final | 40,000,000 | 1,000 | [`v9-dynamic-black-final-step-040000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-black-final-step-040000000.pt) |
| Blue | Final | 50,000,000 | 1,250 | [`v9-dynamic-blue-final-step-050000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-blue-final-step-050000000.pt) |
| Purple | Final | 60,000,000 | 1,500 | [`v9-dynamic-purple-final-step-060000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-purple-final-step-060000000.pt) |
| Orange | Final / Gold start | 70,000,000 | 1,750 | [`v9-dynamic-orange-final-step-070000000.pt`](https://github.com/DYHAI/Joker-Zero/releases/download/v9-dynamic-stage-checkpoints-20261211/v9-dynamic-orange-final-step-070000000.pt) |

Gold saves every 250 updates, or 10,000,000 decisions. Its first periodic checkpoint is therefore
expected at 80M. Until then, the Orange final asset is the most recent safely written checkpoint
and the exact policy from which Gold started.

## Download

Authenticate once for this private repository, then download every asset:

```bash
gh auth login
gh release download v9-dynamic-stage-checkpoints-20261211 \
  --repo DYHAI/Joker-Zero \
  --pattern '*.pt' \
  --dir v9-checkpoints
gh release download v9-dynamic-stage-checkpoints-20261211 \
  --repo DYHAI/Joker-Zero \
  --pattern CHECKPOINT_SHA256SUMS.txt \
  --dir v9-checkpoints
```

Verify all downloaded files from the download directory:

```bash
cd v9-checkpoints
sha256sum -c CHECKPOINT_SHA256SUMS.txt
```

GitHub also exposes the same SHA-256 digest for each uploaded Release asset. The checksum file is
committed as `training/CHECKPOINT_SHA256SUMS.txt` and uploaded alongside the checkpoints.

## Evaluation

```bash
cd ppo
uv run python scripts/eval_matrix.py path/to/checkpoint.pt --no-ema \
  --split final --stake-seeds 0 --deck-seeds 100 --gold-deck-seeds 200
```

## Resume

Checkpoint-based resume restores policy, EMA, optimizers, step, evaluation state, and learning-rate
scale. Environment trajectories and RNG streams are recreated from the configured seed; resume is
policy-level rather than bit-exact environment replay.

To resume the original run directory, rerun the curriculum command; it prefers the interrupted
stage's `latest.pt` and then the latest completed stage checkpoint:

```bash
uv run python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir path/to/original-run
```

To reconstruct the published run on a new machine, download all stage finals, copy them into the
new run's `checkpoints/` directory using the curriculum's canonical names
`01-step-000010000000.pt` through `07-step-000070000000.pt`, then run the command above. For an
interrupted current stage, place its latest checkpoint at
`stages/NN-name/latest.pt`; completed earlier stages must still be present in `checkpoints/`.
Do not place a later-stage checkpoint at the run-level `latest.pt`, because the curriculum uses
that file while initializing earlier stages.

The strict loader rejects incompatible model, observation, or action schemas.

## 中文说明

七个已完成阶段（White、Red、Green、Black、Blue、Purple、Orange）的最终权重都保存在同一个
GitHub Release 中。每个约 110 MiB，超过普通 Git 文件的 100 MiB 限制，因此没有写入 Git
历史。文件包含策略、EMA、Muon/AdamW 优化器、全局步数、update、评估历史和严格恢复所需的
schema 元数据。

Orange 已在 70M 决策完成，Gold 已从该权重开始继续。Gold 每 250 updates（10M 决策）保存一次，
所以 Gold 的第一个独立周期权重预计在 80M；在此之前，70M 的 Orange 最终权重就是当前最新的
安全恢复点。

下载后必须在同一目录执行 `sha256sum -c CHECKPOINT_SHA256SUMS.txt`。评估使用
`scripts/eval_matrix.py`；恢复训练时不要只把任意阶段权重放到 run 根目录的 `latest.pt`，
应先按规范恢复已完成阶段的 `checkpoints/`，再把当前阶段中断权重放到对应
`stages/NN-name/latest.pt`。恢复能还原策略、EMA、优化器和步数，但环境轨迹会按配置种子重新
采样，不是逐动作完全一致的 replay。
