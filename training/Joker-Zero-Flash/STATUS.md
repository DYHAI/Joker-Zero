# Joker-Zero-Flash status

- Model: `JokerZeroFlashNet`
- Trunk: 3 blocks, single pass, no recurrent loop
- Parameters: 5,182,104
- Observation schema: Joker-Zero v11
- Curriculum: 300,000,000 decisions with 20M stages through Orange and 160M Gold
- Warmup: one zero-LR update plus twenty linear increments per stage
- Training source: `runs/Joker-Zero-Flash-v1-20261211`
- Repository-run config SHA-256: `e9a61c8eeafcd08d9b37ad6486207b4c481ca38930c0d14ef0899d71a6914e5d`
- Started: 2026-12-11 12:05 Asia/Shanghai
- Current state: active Green stage
- Completed stages: White final at 20M; Red final at 40M
- Last recorded snapshot: 42,280,000 / 300,000,000 decisions (update 1,057)
- Current Green-stage progress: 2.28M / 20M (11.4%)
- Latest Green DEV-500: 21.46% win rate, mean Ante 5.74, mean rounds 16.49
- Recent throughput: about 3,300 decisions/sec
