#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for cmd in ffmpeg ffprobe torchrun python; do command -v "$cmd"; done
(cd turbodiffusion/h3/request && sha256sum -c -) < docker/bw1000/pv.sha256
python - <<'PY'
from ctypes import CDLL
from pathlib import Path
import torch
import yaml
from turbodiffusion.h3.request import run_sp8

cfg = yaml.safe_load(Path('configs/bw1000/full_stack.yaml').read_text())
for section in ('text_encoder', 'dit', 'vae', 'sample'):
    for key, value in cfg[section].items():
        if (key.endswith('_path') or key == 'image') and not Path(value).exists():
            raise SystemExit(f'Missing {section}.{key}: {value}')
if not torch.version.hip or torch.cuda.device_count() != 8:
    raise SystemExit('SP8 requires exactly eight visible HIP devices')
for device in range(8):
    arch = torch.cuda.get_device_properties(device).gcnArchName
    if arch.split(':')[0] != 'gfx936':
        raise SystemExit(f'Unexpected device {device}: {arch}')
print(f'torch={torch.__version__} HIP={torch.version.hip} devices=8 arch={arch}')
libs = {
    'request': [*run_sp8.LIB.values(), 'libtail52.so'],
    'sparse': ['libbw_sparse_hip.so', 'libbw_sparse_int.so', 'libbw_sparse_int_fp16.so',
               'libbw_sparse_int_fp16_tail52.so', 'libint8_pv.so'],
    'port_bw1000': ['gemm.so', 'silu.so', 'tune/grid.so', 'silu_tune/swiglu.so',
                    'bias_tune/vae_bias.so', 'overlap/quant/inputs.so', 'extra/norm/rms.so',
                    'extra/vae/libresidual.so', 'extra/qpack/qpack.so', 'extra/hot/gate/gate.so',
                    'extra/dense/fa2805/h3_dense2805.so'],
}
for folder, names in libs.items():
    for name in names:
        CDLL(str((Path('turbodiffusion/h3') / folder / name).resolve()))
if run_sp8.dtk_native.enabled():
    _, so = run_sp8.dtk_native.load()
    print(f'DTK native Top-K: {so}')
print('BW1000 SP8 preflight OK')
PY
