#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
python -m mixdet prepare --engines upstream,project "$@"
python -m mixdet check --cpu
python -m mixdet serve --model k2-think-v2 --mode ready-only --dry-run
python -m mixdet bench --suite main --model llama31-8b --dry-run
