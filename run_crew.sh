#!/usr/bin/env bash
set -euo pipefail

CSV="${1:-examples/late_night_deploys.csv}"
shift || true

exec .venv/bin/python -m bradley_custom_harness.crew_cli "$CSV" \
  --pm-model openrouter/x-ai/grok-4.3 \
  --ds-model openrouter/deepseek/deepseek-v3.2 \
  --designer-model openrouter/google/gemini-3.6-flash \
  --goal "make it slightly unhinged" \
  -y \
  "$@"
