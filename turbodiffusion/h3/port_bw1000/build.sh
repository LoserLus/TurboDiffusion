#!/bin/bash
set -eu
cd "$(dirname "$0")"
d=humming-das/humming
arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-}
flags=(-fno-ident -O3 -std=c++17 -fPIC -shared -Wno-return-type --offload-arch="$arch" -I "$d/include")
hipcc "${flags[@]}" "$d/csrc/hip/silu_quant.cu" -o silu.so &
pid=$!
cc=(hipcc -mllvm -enable-num-vgprs-768=true)
if command -v aicc; then cc=(aicc -mllvm -support-768-vgprs=true -mcode-object-version=5); fi
"${cc[@]}" "${flags[@]}" -DHUMMING_TARGET_GFX936=1 "$d/csrc/hip/w8a8_n32.cu" -o gemm.so
wait "$pid"
ls -lh *.so
