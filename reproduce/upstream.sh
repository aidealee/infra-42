#!/usr/bin/env bash
# Run in the dedicated four-GPU container after gpu-prepare for llama31-8b.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
src="${MIXDET_ENGINE_ROOT:-$root/.cache/engines}/upstream"
python -c 'from mixdet.engine import check_runtime,launch_spec; check_runtime(launch_spec("llama31-8b","upstream-dvr"))'
export PATH="$root/.cache/venvs/upstream/bin:$PATH" PYTHONPATH="$src/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 TP_SIZE=4 HOST=127.0.0.1
export MODEL="${MODEL_ROOT:-/models}/llama31-8b" NUM_PROMPTS=256
export CONFIG_NAMES=sglang_non_deterministic,sglang_global_deterministic,llm42_ws_64_bs_8
export DATASET_CONFIGS_LIST=random_in2048_out256 LLM42_RATIOS=0.1
mkdir -p "$root/runs/upstream"
run=$(mktemp -d "$root/runs/upstream/tp4-XXXXXX")
export RESULTS_ROOT="$run/results" SERVER_LOG_DIR="$run/server_logs"
# The fixed artifact takes ownership of its port. Choose an unused container-local port.
BASE_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
export BASE_PORT
bash "$src/sosp-artifact/6-figure10/run_balanced_benchmark.sh" 2>&1 | tee "$run/artifact.log"
python - "$RESULTS_ROOT" <<'PY'
import json, os, sys
from pathlib import Path
rows = [json.loads(line) for f in Path(sys.argv[1]).rglob("benchmark_results.jsonl")
        for line in f.read_text().splitlines() if line.strip()]
if ({r["config_name"] for r in rows} != set(os.environ["CONFIG_NAMES"].split(","))
        or len(rows) != 3 or any(r.get("completed") != 256 for r in rows)):
    raise SystemExit("Incomplete upstream run; inspect artifact.log and server_logs")
print(f"Original artifact: {len(rows)} complete cells. Results: {sys.argv[1]}")
PY
