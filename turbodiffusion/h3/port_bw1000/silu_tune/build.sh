#!/bin/bash
set -eu
cd "$(dirname "$0")"
compiler=hipcc
flags=(-mllvm -enable-num-vgprs-768=true)
if command -v aicc >/dev/null; then
    compiler=aicc
    flags=(-mllvm -support-768-vgprs=true -mcode-object-version=5)
fi
"$compiler" -fno-ident -O3 -std=c++17 -ffp-contract=off -fPIC -shared --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} "${flags[@]}" swiglu.cu -o swiglu.so
