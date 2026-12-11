#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}/ppo"

uv sync
mkdir -p ../training/runs
exec uv run python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir ../training/runs/Six_Tranformer_Rep-v10-dynamic-20261211
