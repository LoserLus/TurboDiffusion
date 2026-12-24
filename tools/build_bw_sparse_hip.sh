#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/build/native"}
mkdir -p "$OUT"
: "${GPU_ARCH:=gfx936}"
hipcc -shared -fPIC -O3 --offload-arch="$GPU_ARCH" \
  "$ROOT/turbodiffusion/h3/sparse/bw_sparse_hip.cu" \
  -o "$OUT/libbw_sparse_hip.so"
printf %sn "$OUT/libbw_sparse_hip.so"
