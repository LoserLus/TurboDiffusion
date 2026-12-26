#!/bin/bash
# Inside the target DTK container. No model or device is needed to compile.
set -eu
cd "$(dirname "$0")"
for folder in norm qpack vae; do bash "$folder/build.sh"; done
python3 - <<'PY'
import ctypes
for so,fn in [('norm/rms.so','h3_rms'),('qpack/qpack.so','h3_qpack'),('vae/libresidual.so','h3_vae_add_scaled')]:
    getattr(ctypes.CDLL('./'+so),fn)
print("Loaded 3 HIP libraries")
PY
