#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}/ppo"

uv sync
exec uv run python -m prnt.Joker_Zero_Flash_Inf.blue_curriculum \
  --run-dir runs/Joker-Zero-Flash-Inf-Blue-Scratch-300M-20261212
