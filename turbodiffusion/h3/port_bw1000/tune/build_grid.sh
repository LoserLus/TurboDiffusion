#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmpdir=$(mktemp -d)
trap 'rm -f "$tmpdir/core.cuh" "$tmpdir/variant.cu"; rmdir "$tmpdir"' EXIT
repo=humming-das/humming
src=$repo/csrc/hip/w8a8_n32.cu
sed '/^\/\/ 5\. Persistent Sliders/,$d' "$src" | sed 's/sb_ptr + int64_t(expert) \* n + col_base;/sb_ptr + int64_t(expert) * n + min(col_base,n);/' > "$tmpdir/core.cuh"
cat "$tmpdir/core.cuh" "${1:-grid}.cu" > "$tmpdir/variant.cu"
aicc -mcode-object-version=5 -mllvm -support-768-vgprs=true -fno-ident -O3 -std=c++17 -fPIC -shared -Wno-return-type --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} -I "$repo/include" -DHUMMING_TARGET_GFX936=1 "$tmpdir/variant.cu" -o "${1:-grid}.so"
sha256sum "${1:-grid}.so"
