# Training dashboard

Live browser view for a `Six_Tranformer_Rep` curriculum run.

```bash
cd ppo
.venv/bin/python scripts/training_dashboard/server.py \
  --run-dir runs/Six_Tranformer_Rep-v7-20261210 \
  --port 8772
```

Open `http://127.0.0.1:8772`.

The dashboard reads every stage's `metrics.jsonl`, curriculum targets, model parameter count, the
training log, `nvidia-smi`, `/proc`, and the Intel RAPL package energy counter. The current-stage
card reports progress within that stage, while the global card and curves use cumulative training
steps. Curves retain all completed stages and mark stage boundaries; resource sparklines keep a
short browser-side rolling history. A Token card shows mean, P95, peak active-token counts and the
fixed 116-position execution length. A fourth training curve plots active-token mean and the fixed
used sequence length against cumulative global steps. Data refreshes every 1.5 seconds.
