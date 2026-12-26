"""Low-level calls for a worker that owns its own attention and RPC stacks.

Compile extra/build.sh in the target environment first. All operators are
inference only. Enter the correct HIP device and stream on the calling thread.
"""
from pathlib import Path
import json
import torch
from .norm.op import call as _norm
from .qpack.adapter import apply as _pack
from .vae.hip_residual import _hip
from .vae.residual import _eligible
_plans=json.loads((Path(__file__).parent/'qpack/plan.json').read_text())

def check_device(x):
    if not x.is_cuda or x.device.index!=torch.cuda.current_device():
        raise ValueError("The current HIP device must own the input")
    if torch.is_grad_enabled():
        raise ValueError("Use torch.inference_mode() or torch.no_grad()")

def rms_adaln_int8(x, gamma, scale_table, shift_table, row_indices, eps, align=1):
    """Return [ceil(M/align)*align,5376] S8 and [ceil(M/align)*align,1] F32.
    Before dispatch validate the index table is in [0,len(scale_table)).
    Caller slices padded rows from the downstream GEMM result.
    """
    check_device(x)
    return _norm(x,gamma,scale_table,shift_table,row_indices,eps,align=align,algo=0,ver=1)

def pack_qkv(attn, q, k, v, cos, sin):
    """Return an SP8 peer-major uint8 packet, including scale bytes."""
    check_device(q)
    ver=_plans.get(str(q.shape[0]))
    if ver not in (77,78,80):
        raise ValueError('Shape/plan not in the verified dispatch table')
    return _pack(attn,q,k,v,cos,sin,ver)

def vae_add_scaled(x, update, scale):
    """Return BF16 x + BF16(update * scale) on one or two decoder tiles."""
    check_device(x)
    if not _eligible(x,update,scale) or (x.data_ptr()|update.data_ptr()|scale.data_ptr())&15:
        return x + update*scale
    return _hip(x,update,scale,3)
