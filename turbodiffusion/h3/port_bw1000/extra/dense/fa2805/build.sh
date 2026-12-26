#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
aicc -Isrc -Iinclude -O3 -std=c++20 -DHCU_ASM -DDTK_ENV -DBF162FLOAT_USE_ASM -DHIP_ENABLE_WARP_SYNC_BUILTINS -DUSE_ROCM=1 -ffast-math -mno-fma -mllvm -enable-num-vgprs-512=true -fno-ident --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} -fPIC -shared -mcode-object-version=5 -mllvm=-disable-machine-sink -mllvm=-disable-code-sink -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false -fno-finite-math-only --gpu-max-threads-per-block=256 -mllvm=-unroll-threshold=10000 -w fa.cu -o h3_dense2805.so
