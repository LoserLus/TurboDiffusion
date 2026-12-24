"""Use the Ming HIP INT8/FP16 kernel with the caller's explicit 128×64 mask."""
import math

import torch
import triton
import triton.language as tl

from .bw_sparse_attn import _prepare_q_kv
from .bw_sparse_int import forward_stationary_fp16


@triton.jit
def _plan(Mask, BadV, Offsets, Counts, Repair,
          NQ: tl.constexpr, NK: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    mask = tl.load(Mask + row * NK + col, col < NK, other=0) != 0
    keep = mask.to(tl.int32)
    position = tl.cumsum(keep)
    tl.store(Offsets + row * NK + position - 1, col * 64, mask)
    tl.store(Counts + row, tl.sum(keep))
    bad = tl.load(BadV + (row // NQ) * NK + col, mask, other=0)
    tl.store(Repair + row, tl.max(bad))


def supports(q, k, v, scale):
    return (torch.version.hip is not None and q.is_cuda and
            q.dtype == k.dtype == v.dtype == torch.bfloat16 and
            q.shape == k.shape == v.shape and q.shape[0] == 1 and q.shape[-1] == 128 and
            q.stride(-1) == k.stride(-1) == v.stride(-1) == 1 and
            (scale is None or math.isclose(scale, 128 ** -0.5)) and
            torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx936"))


def prepare(q, k, v, mask):
    """Accept the H3 HND layout and return the existing HIP NHD kernel operands."""
    _, heads, length, dim = q.shape
    nq, nk = triton.cdiv(length, 128), triton.cdiv(length, 64)
    if mask.shape != (1, heads, nq, nk) or mask.device != q.device:
        raise ValueError("The H3 mask must be on the Q/K/V device and use 128×64 tiles")
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    q_code = torch.empty((heads, length, dim), dtype=torch.uint8, device=q.device)
    k_code = torch.empty((heads, nk * 64, dim), dtype=torch.uint8, device=q.device)
    q_scale = torch.empty((heads, length), dtype=torch.float32, device=q.device)
    k_scale = torch.empty((heads, nk), dtype=torch.float32, device=q.device)
    packed_v = torch.empty((heads, nk * 64, dim), dtype=torch.float16, device=q.device)
    bad_v = torch.empty((heads, nk), dtype=torch.int32, device=q.device)
    _prepare_q_kv[(heads, nq + nk)](
        q, k, v, None, None, None, None, q_code, k_code, q_scale, k_scale, packed_v,
        length, heads, nq, nk, q.stride(1), q.stride(2), k.stride(1), k.stride(2),
        v.stride(1), v.stride(2), 8, 1, True, 1.0, True, True, True,
        BadV=bad_v, num_warps=4,
    )
    offsets = torch.empty(mask.shape, dtype=torch.int32, device=q.device)
    counts = torch.empty(mask.shape[:-1], dtype=torch.int32, device=q.device)
    repair = torch.empty_like(counts)
    _plan[(counts.numel(),)](
        mask.contiguous(), bad_v, offsets, counts, repair, nq, nk,
        triton.next_power_of_2(nk), num_warps=4,
    )
    packed = (offsets, counts), (q_code, k_code, q_scale, k_scale), packed_v
    return (q, k, v), packed, repair


@torch.compiler.disable
def forward(q, k, v, mask, *, audit=None):
    inputs, packed, repair = prepare(q, k, v, mask)
    output = forward_stationary_fp16(*inputs, packed, repair)
    if audit is not None:
        audit(packed[0], repair)
    return output.transpose(1, 2)
