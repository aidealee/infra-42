#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
python -m mixdet prepare --engines upstream,project "$@"
python -m mixdet check --cpu
q=(--model qwen3-235b-thinking-2507 --profile h100-tp8)
bash scripts/container.sh --profile h100-tp8 --dry-run
python -m mixdet gpu-prepare "${q[@]}" --dry-run
python -m mixdet serve "${q[@]}" --mode ready-only --dry-run
python -m mixdet compat "${q[@]}" --stage load --dry-run
python -m mixdet verify "${q[@]}" --audit-kv --dry-run
python -m mixdet verify "${q[@]}" --suite qwen-correctness --dry-run
python -m mixdet bench "${q[@]}" --suite qwen-main --size full --repeats 3 --dry-run
python -m mixdet bench "${q[@]}" --suite qwen-grouping --size full --repeats 3 --dry-run
python -m mixdet bench "${q[@]}" --suite qwen-profile --size full --repeats 1 --dry-run
python -m mixdet.moe_probe --mode ready-only --dry-run
python -m mixdet serve --model k2-think-v2 --mode ready-only --dry-run
python -m mixdet bench --suite main --model llama31-8b --dry-run
