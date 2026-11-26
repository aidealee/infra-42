#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
profile=h100-tp4
dry_run=false
while (($#)); do
  case "$1" in
    --profile) profile=${2:?Missing hardware profile}; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    -h|--help) echo 'Usage: container.sh [--profile h100-tp8|h100-tp4] [--dry-run]'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$profile" in h100-tp8|h100-tp4) ;; *) echo "Unknown hardware profile: $profile" >&2; exit 2 ;; esac
python_bin=$(command -v python || command -v python3)
devices=$("$python_bin" -c 'import json,sys; print(",".join(map(str,range(json.load(open(sys.argv[1]))["tp_size"]))))' \
  "$root/configs/$profile/common.json")
image=${MIXDET_IMAGE_DIGEST:-lmsysorg/sglang:v0.5.4}
if "$dry_run"; then
  echo "profile=$profile image=$image CUDA_VISIBLE_DEVICES=$devices mount=/models:ro"
  exit 0
fi
: "${MODEL_ROOT:?Set MODEL_ROOT to the host directory containing the pinned model snapshots}"
weights=$(cd "$MODEL_ROOT" && pwd)
docker pull "$image"
digest=$(docker image inspect "$image" --format '{{index .RepoDigests 0}}')
exec docker run --rm -it --gpus "\"device=$devices\"" --ipc=host \
  --mount "type=bind,src=$root,dst=/workspace" \
  --mount "type=bind,src=$weights,dst=/models,readonly" \
  -e MIXDET_IMAGE_DIGEST="$digest" -e CUDA_VISIBLE_DEVICES="$devices" -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e MODEL_ROOT=/models -w /workspace "$digest" bash
