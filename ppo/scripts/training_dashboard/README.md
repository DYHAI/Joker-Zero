# Training dashboard

Live browser view for a `Six_Tranformer_Rep` curriculum run.

```bash
cd ppo
.venv/bin/python scripts/training_dashboard/server.py \
  --run-dir runs/Six_Tranformer_Rep-v6-20261210 \
  --port 8772
```

Open `http://127.0.0.1:8772`.

The dashboard reads the active stage's `metrics.jsonl`, curriculum targets, model parameter count,
the training log, `nvidia-smi`, `/proc`, and the Intel RAPL package energy counter. It refreshes
training curves every 1.5 seconds and keeps a short browser-side history for resource sparklines.
