#!/usr/bin/env bash
set -euo pipefail

ARGS=()
if [[ $# -eq 0 ]]; then
  ARGS=("data/fmcsa_sample_3k.csv")
elif [[ "${1:-}" != -* ]]; then
  ARGS=("$1")
  shift
fi

exec .venv/bin/python -m bradley_custom_harness.crew_cli ${ARGS[@]+"${ARGS[@]}"} \
  --pm-model openrouter/mistralai/mistral-large-4-0 \
  --ds-model openrouter/deepseek/deepseek-v3.2 \
  --designer-model openrouter/openai/gpt-5-mini \
  --reviewer-model openrouter/openai/gpt-5-mini \
  -y \
  "$@"
