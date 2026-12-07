#!/usr/bin/env bash
set -euo pipefail

ARGS=()
if [[ $# -eq 0 ]]; then
  ARGS=("examples/late_night_deploys.csv")
elif [[ "${1:-}" != -* ]]; then
  ARGS=("$1")
  shift
fi

exec .venv/bin/python -m bradley_custom_harness.crew_cli "${ARGS[@]}" \
  --pm-model openrouter/x-ai/grok-4.3 \
  --ds-model openrouter/deepseek/deepseek-v3.2 \
  --designer-model openrouter/qwen/qwen3-coder-next \
  --goal "make it slightly unhinged" \
  -y \
  "$@"
