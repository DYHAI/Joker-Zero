#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}/ppo"

uv sync
exec uv run python -m prnt.Joker_Zero_Flash_Inf.curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-200M-20261212 \
  --init-checkpoint runs/Joker-Zero-Flash-v1-20261211/stages/07-orange/latest.pt
