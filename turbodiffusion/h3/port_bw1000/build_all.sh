#!/bin/bash
# Run in a writable, isolated source tree in the DTK image.
set -euo pipefail
cd "$(dirname "$0")"
command -v aicc >/dev/null
command -v hipcc >/dev/null
if [ -f ./env.sh ]; then source ./env.sh; fi
for script in build.sh tune/build_grid.sh silu_tune/build.sh bias_tune/build.sh overlap/quant/build.sh extra/build.sh extra/hot/gate/build.sh extra/dense/fa2805/build.sh; do
    printf '\nBuilding %s\n' "$script"
    bash "$script"
done
python3 - <<'EOF'
from ctypes import CDLL
from pathlib import Path
for path in ['gemm.so','silu.so','tune/grid.so','silu_tune/swiglu.so','bias_tune/vae_bias.so',
             'overlap/quant/inputs.so','extra/norm/rms.so','extra/vae/libresidual.so','extra/qpack/qpack.so',
             'extra/hot/gate/gate.so','extra/dense/fa2805/h3_dense2805.so']:
    CDLL(str(Path(path).resolve()))
    print('LOAD_OK', path)
EOF
