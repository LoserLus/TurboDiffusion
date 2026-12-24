#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/build/native"}
GPU_ARCH=${GPU_ARCH:-gfx936}
HIPCC=${HIPCC:-hipcc}
mkdir -p "$OUT"

"$HIPCC" -shared -fPIC -O3 --offload-arch="$GPU_ARCH" \
  "$ROOT/turbodiffusion/h3/sparse/bw_sparse_hip.cu" \
  -o "$OUT/libbw_sparse_hip.so"

"$HIPCC" -shared -fPIC -O3 --offload-arch="$GPU_ARCH" \
  "$ROOT/turbodiffusion/h3/sparse/bw_sparse_int.cu" \
  -o "$OUT/libbw_sparse_int_fp16.so"
"$HIPCC" -shared -fPIC -O3 --offload-arch="$GPU_ARCH" \
  -DBW_SPARSE_TAIL52=1 \
  "$ROOT/turbodiffusion/h3/sparse/bw_sparse_int.cu" \
  -o "$OUT/libbw_sparse_int_fp16_tail52.so"
ln -sfn libbw_sparse_int_fp16.so "$OUT/libbw_sparse_int.so"

"$HIPCC" -shared -fPIC -O3 --offload-arch="$GPU_ARCH" \
  "$ROOT/turbodiffusion/h3/sparse/bw_sparse_pv.cu" \
  -o "$OUT/libint8_pv.so"

printf '%s\n' "$OUT/libbw_sparse_hip.so" "$OUT/libbw_sparse_int_fp16.so" \
  "$OUT/libbw_sparse_int_fp16_tail52.so" "$OUT/libint8_pv.so"
