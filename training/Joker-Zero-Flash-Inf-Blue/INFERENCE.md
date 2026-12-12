# Inf Blue endless inference

Checkpoint loading is strict: the loader verifies `JokerZeroFlashInfNet`, model configuration,
observation schema, action schema, Stake, and Blue-deck inference settings.

After reconstructing the checkpoint from [`CHECKPOINTS.md`](CHECKPOINTS.md):

For the explicitly marked current-best checkpoint, use the same command with:

```text
Joker-Zero-Flash-Inf-Blue-BEST-step-170000000.pt
```

```bash
cd ppo

uv run python scripts/eval_endless.py \
  /path/to/Joker-Zero-Flash-Inf-Blue-current-step-167480000.pt \
  --backs b_blue \
  --stake 1 \
  --split DEV-500 \
  --limit 20 \
  --batch-envs 20 \
  --num-threads 8 \
  --max-steps 12000 \
  --ema \
  --top-replays 3 \
  --out endless-blue-report.json
```

Outputs include:

- Ante 8 completion rate;
- final Ante and reached-Ante histogram;
- cleared Blind count;
- deepest replay traces;
- top-run Joker builds and peak hand scores.

`--ema` uses the EMA policy; omit it to infer the raw policy weights.
