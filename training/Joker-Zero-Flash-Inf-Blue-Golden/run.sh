#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../ppo"

uv run python -m prnt.Joker_Zero_Flash_Inf.golden_curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-Blue-Golden-1B-20261217 \
  --init-checkpoint runs/Joker-Zero-Flash-Inf-Blue-Scratch-300M-20261212/stages/13-blue-1250m-deep-refinement/latest.pt
