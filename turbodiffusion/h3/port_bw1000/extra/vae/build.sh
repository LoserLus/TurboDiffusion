#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
aicc -mcode-object-version=5 -O3 -std=c++17 -fPIC -fno-ident -ffp-contract=off --offload-arch=${H3_PORT_ARCH:-gfx936:sramecc+:xnack-} -shared residual.cu -o libresidual.so
sha256sum libresidual.so
