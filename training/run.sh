#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}/grpo"

uv sync
mkdir -p ../training/runs
exec uv run python -m prnt.Six_Tranformer_Rep.curriculum \
  --run-dir ../training/runs/Six_Tranformer_Rep-v1-20261210
