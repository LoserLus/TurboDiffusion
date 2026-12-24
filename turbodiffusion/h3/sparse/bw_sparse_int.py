"""Packed INT4/INT8 QK followed by BF16 PV on the current BW1000 HIP stream."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch

from .bw_sparse_hip import _Shape


def _default_library(name):
    local = Path(__file__).with_name(name)
    built = Path(__file__).resolve().parents[3] / "build" / "native" / name
    return next((path for path in (local, built) if path.exists()), local)


@lru_cache(maxsize=1)
def _entry_point():
    default = _default_library("libbw_sparse_int.so")
    lib = ctypes.CDLL(os.environ.get("BW_SPARSE_INT_SO", str(default)))
    launch = lib.bw_sparse_int_forward
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.POINTER(_Shape), ctypes.c_void_p,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 6
    launch.restype = ctypes.c_int
    return launch


@lru_cache(maxsize=2)
def _stationary_entry_point(path):
    lib = ctypes.CDLL(path)
    launch = lib.bw_sparse_int_stationary
    launch.argtypes = [ctypes.c_void_p] * 8 + [
        ctypes.POINTER(_Shape), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    launch.restype = ctypes.c_int
    return launch


def forward_stationary(q, k, v, prepared, repair, *, caption=False, path=None):
    """Run the guarded fixed-shift experiment on output of prepare_guarded_stationary."""
    default = _default_library("libbw_sparse_int.so")
    launch = _stationary_entry_point(path or os.environ.get("BW_SPARSE_INT_SO", str(default)))
    (offsets, counts), qk, packed_v = prepared
    _, length, heads, _ = q.shape
    shape = _Shape(length, heads, *offsets.shape[-2:], q.stride(1), q.stride(2),
                   k.stride(1), k.stride(2), v.stride(1), v.stride(2))
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    status = launch(*(x.data_ptr() for x in (*qk, packed_v, offsets, counts, result)),
                    ctypes.byref(shape), torch.cuda.current_stream(q.device).cuda_stream,
                    int(caption), repair.data_ptr())
    if status:
        raise RuntimeError(f"BW1000 guarded stationary attention launch failed with HIP status {status}")
    return result


@lru_cache(maxsize=2)
def _fp16_stationary_entry_points(path, block_screen):
    lib = ctypes.CDLL(path)
    fast = lib.bw_sparse_int_adaptive_fp16_block_screen_fast if block_screen else lib.bw_sparse_int_adaptive_fp16_fast
    fallback = lib.bw_sparse_int_adaptive_fp16_repair
    for launch in (fast, fallback):
        launch.argtypes = [ctypes.c_void_p] * 8 + [
            ctypes.POINTER(_Shape), ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        launch.restype = ctypes.c_int
    return fast, fallback


def forward_stationary_fp16(q, k, v, prepared, repair, *, caption=False, path=None, block_screen=False):
    """Run adaptive-shift FP16 PV, then repack BF16 V for heads that need online fallback.

    When ``BW_SPARSE_INT_TAIL52_SO`` is configured, the reference-specialized
    library is selected automatically for sequence lengths ending in 52.
    ``path`` remains an explicit override for resident experiments.
    """
    from .bw_sparse_attn import stationary_repair_values

    default = _default_library("libbw_sparse_int_fp16.so")
    (offsets, counts), qk, packed_v = prepared
    _, length, heads, _ = q.shape
    if path is None and length % 64 == 52:
        path = os.environ.get("BW_SPARSE_INT_TAIL52_SO")
    fast, fallback = _fp16_stationary_entry_points(path or str(default), block_screen)
    shape = _Shape(length, heads, *offsets.shape[-2:], q.stride(1), q.stride(2),
                   k.stride(1), k.stride(2), v.stride(1), v.stride(2))
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    qk_pointers = tuple(x.data_ptr() for x in qk)
    output_pointers = (offsets.data_ptr(), counts.data_ptr(), result.data_ptr())
    suffix = (ctypes.byref(shape), torch.cuda.current_stream(q.device).cuda_stream, int(caption), repair.data_ptr())
    status = fast(*qk_pointers, packed_v.data_ptr(), *output_pointers, *suffix)
    if status:
        raise RuntimeError(f"BW1000 guarded FP16 PV launch failed with HIP status {status}")
    retained_v = stationary_repair_values(v, repair)
    status = fallback(*qk_pointers, retained_v.data_ptr(), *output_pointers, *suffix)
    if status:
        raise RuntimeError(f"BW1000 guarded FP16 PV repair failed with HIP status {status}")
    return result


def _buffers(q, bits):
    _, length, heads, width = q.shape
    qk = [torch.empty((heads, length, width * bits // 8), dtype=torch.uint8, device=q.device)
          for _ in range(2)]
    scales = [torch.empty((heads, length, 1 if bits == 8 else 2), dtype=torch.float32, device=q.device)
              for _ in range(2)]
    return (*qk, *scales)


def prepare_qk(q, k, *, bits):
    """Expose the actual quantized Q/K bytes and scales for numerical verification."""
    default = _default_library("libbw_sparse_int.so")
    prepare = ctypes.CDLL(os.environ.get("BW_SPARSE_INT_SO", str(default))).bw_sparse_int_prepare_qk
    prepare.argtypes = [ctypes.c_void_p] * 2 + [ctypes.POINTER(_Shape), ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4
    prepare.restype = ctypes.c_int
    _, length, heads, _ = q.shape
    shape = _Shape(length, heads, 0, 0, q.stride(1), q.stride(2), k.stride(1), k.stride(2), 0, 0)
    buffers = _buffers(q, bits)
    status = prepare(q.data_ptr(), k.data_ptr(), ctypes.byref(shape),
                     torch.cuda.current_stream(q.device).cuda_stream, bits, *(t.data_ptr() for t in buffers))
    if status:
        raise RuntimeError(f"BW1000 INT{bits} QK preparation failed with HIP status {status}")
    return buffers


def forward(q, k, v, offsets, counts, *, bits=8, integer_pv=False, prepared_qk=None, prepared_v=None,
            single_scale=False, prioritize_long_rows=False, key_swizzled=False, block_key_scale=False):
    """Apply the same 128×64 mask as the BF16 sparse backend to BF16 NHD input."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[0] != 1 or q.shape[-1] != 128:
        raise ValueError("integer sparse attention expects equal [1, N, H, 128] Q/K/V")
    if any(t.dtype != torch.bfloat16 or t.device != q.device or t.stride(-1) != 1
           or t.stride(1) % 8 or t.stride(2) % 8 or t.data_ptr() % 16 for t in (q, k, v)):
        raise ValueError("Q/K/V must be BF16, on the same device, with 16-byte-aligned rows and heads")
    _, length, heads, width = q.shape
    if single_scale and (bits != 4 or integer_pv or prepared_qk is None or prepared_v is None):
        raise ValueError("single_scale requires prepared INT4 QK and BF16 V")
    if prioritize_long_rows and not (single_scale or block_key_scale and length % 64 == 32):
        raise ValueError("prioritize_long_rows expects single-scale INT4 or a 32-token INT8 tail")
    if key_swizzled and (bits != 8 or integer_pv or length % 64 or prepared_qk is None or prepared_v is None):
        raise ValueError("key_swizzled expects prepared INT8 QK with full KV blocks and BF16 V")
    if block_key_scale and (bits != 8 or integer_pv or key_swizzled or prepared_qk is None or prepared_v is None):
        raise ValueError("block_key_scale expects padded INT8 K with block scales and packed BF16 V")
    nrows = (length + 127) // 128
    if offsets.ndim != 4 or offsets.shape[:3] != (1, heads, nrows) or counts.shape != offsets.shape[:3]:
        raise ValueError("the 128×64 sparse plan does not match the Q/K/V shape")
    if any(t.dtype != torch.int32 or t.device != q.device or not t.is_contiguous() for t in (offsets, counts)):
        raise ValueError("packed offsets and counts must be contiguous int32 on the Q/K/V device")
    q_buffer, k_buffer, q_scales, k_scales = _buffers(q, bits) if prepared_qk is None else prepared_qk
    if single_scale and any(s.shape != (heads, length, 1) or s.dtype != torch.float32
                            or s.device != q.device or not s.is_contiguous() for s in (q_scales, k_scales)):
        raise ValueError("single_scale requires one contiguous FP32 scale per token and head")
    n_kv = (length + 63) // 64 * 64
    if block_key_scale:
        layouts = ((q_buffer, (heads, length, width), torch.uint8),
                   (k_buffer, (heads, n_kv, width), torch.uint8),
                   (q_scales, (heads, length, 1), torch.float32),
                   (k_scales, (heads, n_kv // 64, 1), torch.float32))
        if any(t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous()
               or t.data_ptr() % 16 for t, shape, dtype in layouts):
            raise ValueError("invalid prepared Q/K buffers for block_key_scale")
    if prepared_v is None:
        v_packed = torch.empty((heads, n_kv, width), dtype=torch.uint8 if integer_pv else q.dtype, device=q.device)
    else:
        if integer_pv or prepared_qk is None:
            raise ValueError("prepared_v requires prepared_qk and BF16 PV")
        if (prepared_v.shape != (heads, n_kv, width) or prepared_v.dtype != v.dtype
                or prepared_v.device != v.device or not prepared_v.is_contiguous() or prepared_v.data_ptr() % 16):
            raise ValueError("prepared_v must match the contiguous BF16 PV layout")
        v_packed = prepared_v
    v_scales = torch.empty((heads, n_kv // 32, width), dtype=torch.float32, device=q.device) if integer_pv else None
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    shape = _Shape(length, heads, nrows, offsets.shape[-1], q.stride(1), q.stride(2),
                   k.stride(1), k.stride(2), v.stride(1), v.stride(2))
    prepared = (int(prepared_qk is not None) | (int(prepared_v is not None) << 1) | (int(single_scale) << 2)
                | (int(prioritize_long_rows) << 3) | (int(key_swizzled) << 4) | (int(block_key_scale) << 5))
    status = _entry_point()(*(t.data_ptr() for t in (q, k, v, offsets, counts, result)),
                            ctypes.byref(shape), torch.cuda.current_stream(q.device).cuda_stream,
                            bits, int(integer_pv), prepared,
                            *(t.data_ptr() for t in (q_buffer, k_buffer, q_scales, k_scales, v_packed)),
                            0 if v_scales is None else v_scales.data_ptr())
    if status:
        raise RuntimeError(f"BW1000 INT{bits} sparse attention launch failed with HIP status {status}")
    return result
