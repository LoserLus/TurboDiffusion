#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(mktemp --suffix=.cu /tmp/h3b.XXXXXXXX)
trap 'unlink "$src"' EXIT
python3 make.py "$src"
aicc -mcode-object-version=5 -mllvm -support-768-vgprs=true -fno-ident -O3 -std=c++17 -fPIC -shared -Wno-return-type --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} -I ../tune/humming-das/humming/include -DHUMMING_TARGET_GFX936=1 "$src" -o vae_bias.so
sha256sum vae_bias.so
