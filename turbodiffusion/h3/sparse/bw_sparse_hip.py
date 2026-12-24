"""Launch the BW1000 BF16 HIP sparse forward on PyTorch's active stream."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch


class _Shape(ctypes.Structure):
    _fields_ = [(key, ctypes.c_int) for key in (
        "length", "heads", "q_rows", "slots", "q_stride", "q_head",
        "k_stride", "k_head", "v_stride", "v_head",
    )]


@lru_cache(maxsize=1)
def _library_path():
    configured = os.environ.get("BW_SPARSE_HIP_SO")
    if configured:
        return configured
    candidates = (
        Path(__file__).with_name("libbw_sparse_hip.so"),
        Path(__file__).resolve().parents[3] / "build" / "native" / "libbw_sparse_hip.so",
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


@lru_cache(maxsize=1)
def _entry_point():
    lib_path = _library_path()
    launch = ctypes.CDLL(lib_path).bw_sparse_hip_forward
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.POINTER(_Shape), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def forward(q, k, v, offsets, counts, *, config=7):
    """Apply packed 128×64 offsets using the standalone .cu kernel.

    Inputs are single-image BF16 NHD with aligned, contiguous head features.
    Offsets and counts are int32 tensors from the shared Top-k selector.
    """
    if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("BW1000 sparse HIP expects equal [1, N, H, 128] tensors")
    if q.shape[-1] != 128 or any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise ValueError("BW1000 sparse HIP expects BF16 head dimension 128")
    if offsets.ndim != 4 or counts.ndim != 3 or offsets.shape[:3] != counts.shape:
        raise ValueError("offsets/counts shape mismatch")
    launch = _entry_point()
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    shape = _Shape(q.shape[1], q.shape[2], *offsets.shape[-2:],
                   q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2))
    stream = torch.cuda.current_stream(q.device).cuda_stream
    if config in (6, 7):
        padded = (q.shape[1] + 63) // 64 * 64
        scratch = torch.empty((q.shape[2], padded, q.shape[3]), dtype=q.dtype, device=q.device)
    else:
        scratch = None
    status = launch(*(t.data_ptr() for t in (q, k, v, offsets, counts, result)),
                    ctypes.byref(shape), stream, config, 0 if scratch is None else scratch.data_ptr())
    if status:
        raise RuntimeError(f"BW1000 sparse HIP kernel launch failed with status {status}")
    return result
