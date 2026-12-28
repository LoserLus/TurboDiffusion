#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MODEL_DIR:=/public/share/rogon_admin/models}"
: "${WEIGHT_DIR:=$(dirname "$PWD")/test-output/reference-weights}"
: "${OUTPUT_DIR:=$PWD/outputs/bw1000}"
mkdir -p "$OUTPUT_DIR"
docker run --pull never -d --name "${CONTAINER:-td-bw1000}" \
  --device /dev/kfd --device /dev/dri --group-add video --shm-size 128g \
  --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,readonly \
  --mount "type=bind,src=$PWD,dst=/workspace/TurboDiffusion" \
  --mount "type=bind,src=$MODEL_DIR,dst=/workspace/models,readonly" \
  --mount "type=bind,src=$WEIGHT_DIR,dst=/workspace/reference-weights,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/workspace/results" \
  --entrypoint sleep "${IMAGE:-local/turbodiffusion:bw1000-gfx936}" infinity
