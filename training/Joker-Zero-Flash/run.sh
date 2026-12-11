#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}/ppo"

uv sync
mkdir -p ../training/runs
exec uv run python -m prnt.Joker_Zero_Flash.curriculum \
  --run-dir ../training/runs/Joker-Zero-Flash-v1-20261211
