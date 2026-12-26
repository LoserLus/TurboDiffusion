#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
aicc -mcode-object-version=5 -mllvm -support-768-vgprs=true -O3 -std=c++17 -fPIC -fno-ident -ffp-contract=off --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} -shared inputs.cu -o inputs.so
sha256sum inputs.so
