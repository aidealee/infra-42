#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL_ROOT:?Set MODEL_ROOT to the host directory containing the pinned model snapshots}"
weights=$(cd "$MODEL_ROOT" && pwd)
image=${MIXDET_IMAGE_DIGEST:-lmsysorg/sglang:v0.5.4}
docker pull "$image"
digest=$(docker image inspect "$image" --format '{{index .RepoDigests 0}}')
exec docker run --rm -it --gpus '"device=0,1,2,3"' --ipc=host \
  --mount "type=bind,src=$root,dst=/workspace" \
  --mount "type=bind,src=$weights,dst=/models,readonly" \
  -e MIXDET_IMAGE_DIGEST="$digest" -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e MODEL_ROOT=/models -w /workspace "$digest" bash
