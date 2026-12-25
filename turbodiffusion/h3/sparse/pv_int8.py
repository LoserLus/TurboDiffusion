"""Optional block-scaled INT8 PV for TurboH3's existing sparse plan."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from turbodiffusion.h3.sparse.bw_sparse_attn import _prepare_q_kv, stationary_repair_values
from turbodiffusion.h3.sparse.bw_sparse_hip import _Shape
from turbodiffusion.h3.sparse.bw_sparse_int import _fp16_stationary_entry_points
from turbodiffusion.h3.sparse.explicit import _plan


@triton.jit
def _pack_values(
    V, Packed, Scales, Bad, length: tl.constexpr, blocks: tl.constexpr,
    stride_token: tl.constexpr, stride_head: tl.constexpr, GlobalMax=None, Paired: tl.constexpr = False,
):
    head, block = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 128)
    tokens = block * 64 + rows
    values = tl.load(
        V + head * stride_head + tokens[:, None] * stride_token + cols[None, :],
        tokens[:, None] < length, other=0,
    )
    bad = (values.to(tl.uint16, bitcast=True) & 0x7FFF) > 0x4700
    tile = head * blocks + block
    tl.store(Bad + tile, tl.max(tl.max(bad.to(tl.int32), 1), 0))
    fp32 = tl.where(bad, 0, values.to(tl.float32))
    if GlobalMax is None:
        maximum = tl.max(tl.abs(fp32), axis=0)
        inverse = 127.0 / tl.where(maximum > 0, maximum, 1.0)
    else:
        maximum = tl.load(GlobalMax + head * 128 + cols)
        inverse = 127.0 / tl.maximum(maximum, 2.0 ** -112)
    normalized = tl.maximum(-127.0, tl.minimum(127.0, fp32 * inverse[None, :]))
    # Nearest-even conversion for the bounded FP32 values, using the
    # mantissa low byte as the signed INT8 representation.
    codes = tl.inline_asm_elementwise(
        "v_add_f32 $0, 0x4b400000, $1", constraints="=v,v", args=[normalized],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    if Paired:
        mmac = tl.permute(tl.reshape(codes, (2, 8, 4, 128)), (2, 3, 0, 1))
    else:
        mmac = tl.permute(tl.reshape(codes, (2, 8, 4, 128)), (0, 2, 3, 1))
    tl.store(Packed + (tile * 64 + rows[:, None]) * 128 + cols[None, :],
             tl.reshape(mmac, (64, 128)).to(tl.uint8))
    if GlobalMax is None:
        tl.store(Scales + tile * 128 + cols, maximum * (1.0 / 127.0))


def pack_values(v):
    _, length, heads, width = v.shape
    blocks = triton.cdiv(length, 64)
    values = torch.empty((heads, blocks * 64, width), device=v.device, dtype=torch.uint8)
    scales = torch.empty((heads, blocks, width), device=v.device, dtype=torch.float32)
    bad = torch.empty((heads, blocks), device=v.device, dtype=torch.int32)
    _pack_values[(heads, blocks)](v, values, scales, bad, length, blocks, *v.stride()[1:3], num_warps=8)
    return values, scales, bad


@triton.jit
def _channel_max_partials(
    V, Partials, length: tl.constexpr, tiles: tl.constexpr,
    stride_token: tl.constexpr, stride_head: tl.constexpr,
    row_tile: tl.constexpr, col_tile: tl.constexpr,
):
    head, tile, col_block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = tile * row_tile + tl.arange(0, row_tile)
    cols = col_block * col_tile + tl.arange(0, col_tile)
    values = tl.load(
        V + head * stride_head + rows[:, None] * stride_token + cols[None, :],
        rows[:, None] < length, other=0,
    )
    safe = (values.to(tl.uint16, bitcast=True) & 0x7FFF) <= 0x4700
    maximum = tl.max(tl.where(safe, tl.abs(values.to(tl.float32)), 0), 0)
    tl.store(Partials + (head * tiles + tile) * 128 + cols, maximum)


@triton.jit
def _channel_max_reduce(Partials, Maximum, Scales, tiles: tl.constexpr, tile_cap: tl.constexpr):
    head, column_tile = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, tile_cap)
    cols = column_tile * 8 + tl.arange(0, 8)
    partial = tl.load(
        Partials + (head * tiles + rows[:, None]) * 128 + cols[None, :],
        rows[:, None] < tiles, other=0,
    )
    maximum = tl.max(partial, 0)
    tl.store(Maximum + head * 128 + cols, maximum)
    tl.store(Scales + head * 128 + cols, maximum * (1.0 / 127.0))


def pack_values_shared(v, *, paired=False):
    """Pack V with one shared per-channel scale, matching t6w800's ABI."""
    _, length, heads, width = v.shape
    blocks = triton.cdiv(length, 64)
    row_tile, col_tile = 256, 32
    tiles = triton.cdiv(length, row_tile)
    partial = torch.empty((heads, tiles, width), device=v.device, dtype=torch.float32)
    maximum = torch.empty((heads, width), device=v.device, dtype=torch.float32)
    scales = torch.empty_like(maximum)
    codes = torch.empty((heads, blocks * 64, width), device=v.device, dtype=torch.uint8)
    bad = torch.empty((heads, blocks), device=v.device, dtype=torch.int32)
    _channel_max_partials[(heads, tiles, width // col_tile)](
        v, partial, length, tiles, *v.stride()[1:3], row_tile, col_tile, num_warps=8,
    )
    _channel_max_reduce[(heads, width // 8)](
        partial, maximum, scales, tiles, triton.next_power_of_2(tiles), num_warps=4,
    )
    _pack_values[(heads, blocks)](
        v, codes, None, bad, length, blocks, *v.stride()[1:3], maximum, paired, num_warps=8,
    )
    return codes, scales, bad

def prepare_int8(q, k, v, mask, *, value_packer=None):
    """Prepare the H3 Q/K layout and the selected INT8 V layout."""
    _, heads, length, dim = q.shape
    if value_packer is None:
        value_packer = pack_values_shared
    nq, nk = triton.cdiv(length, 128), triton.cdiv(length, 64)
    if mask.shape != (1, heads, nq, nk) or mask.device != q.device:
        raise ValueError("The H3 mask must share the Q/K/V device and use 128×64 tiles")
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    q_code = torch.empty((heads, length, dim), dtype=torch.uint8, device=q.device)
    k_code = torch.empty((heads, nk * 64, dim), dtype=torch.uint8, device=q.device)
    q_scale = torch.empty((heads, length), dtype=torch.float32, device=q.device)
    k_scale = torch.empty((heads, nk), dtype=torch.float32, device=q.device)
    _prepare_q_kv[(heads, nq + nk)](
        q, k, v, None, None, None, None, q_code, k_code, q_scale, k_scale, None,
        length, heads, nq, nk, q.stride(1), q.stride(2), k.stride(1), k.stride(2),
        v.stride(1), v.stride(2), 8, 1, True, 1.0, False, True, True, num_warps=4,
    )
    packed_v, v_scales, bad_v = value_packer(v)
    offsets = torch.empty(mask.shape, dtype=torch.int32, device=q.device)
    counts = torch.empty(mask.shape[:-1], dtype=torch.int32, device=q.device)
    repair = torch.empty_like(counts)
    _plan[(counts.numel(),)](
        mask.contiguous(), bad_v, offsets, counts, repair, nq, nk,
        triton.next_power_of_2(nk), num_warps=4,
    )
    return (q, k, v), ((offsets, counts), (q_code, k_code, q_scale, k_scale), (packed_v, v_scales)), repair


@lru_cache(maxsize=4)
def _entry_point(library=None):
    local = Path(__file__).with_name("libint8_pv.so")
    built = Path(__file__).resolve().parents[3] / "build" / "native" / "libint8_pv.so"
    default = next((path for path in (local, built) if path.exists()), local)
    lib = ctypes.CDLL(library or os.environ.get("H3_INT8_PV_SO", str(default)))
    launch = lib.bw_sparse_int_block_int8_pv
    launch.argtypes = [ctypes.c_void_p] * 9 + [
        ctypes.POINTER(_Shape), ctypes.c_void_p, ctypes.c_void_p,
    ]
    launch.restype = ctypes.c_int
    return launch


def launch_int8(q, k, v, packed, repair, result, *, library=None):
    (offsets, counts), qk, (codes, v_scales) = packed
    _, length, heads, _ = q.shape
    shape = _Shape(length, heads, *offsets.shape[-2:], q.stride(1), q.stride(2),
                   k.stride(1), k.stride(2), v.stride(1), v.stride(2))
    pointers = tuple(x.data_ptr() for x in (*qk, codes, v_scales, offsets, counts, result))
    stream = torch.cuda.current_stream(q.device).cuda_stream
    launch = _entry_point(library) if library is not None else _entry_point()
    error = launch(*pointers, ctypes.byref(shape), stream, repair.data_ptr())
    if error:
        raise RuntimeError(f"BW1000 INT8 PV launch failed with HIP status {error}")
    return shape, stream



def _default_repair_library():
    configured = os.environ.get("RESIDENT_SPARSE_SO")
    if configured:
        return configured
    local = Path(__file__).with_name("libbw_sparse_int_fp16.so")
    built = Path(__file__).resolve().parents[3] / "build" / "native" / "libbw_sparse_int_fp16.so"
    return str(next((path for path in (local, built) if path.exists()), local))


def supports(q, k, v, scale):
    return (torch.version.hip is not None and q.is_cuda and
            q.dtype == k.dtype == v.dtype == torch.bfloat16 and
            q.shape == k.shape == v.shape and q.shape[0] == 1 and q.shape[-1] == 128 and
            q.stride(-1) == k.stride(-1) == v.stride(-1) == 1 and
            (scale is None or abs(float(scale) - 128 ** -0.5) < 1e-5) and
            torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx936"))


def prepare_paired(q, k, v, mask):
    """Prepare the value permutation expected by the t6w800 INT8 PV kernel."""
    return prepare_int8(
        q, k, v, mask,
        value_packer=lambda values: pack_values_shared(values, paired=True),
    )


def forward_to_nhd(q, k, v, mask, *, library=None, repair_library=None):
    """Run INT8 PV on HND inputs and return the contiguous NHD kernel output."""
    if not supports(q, k, v, 128 ** -0.5):
        raise ValueError("BW1000 INT8 PV expects gfx936 BF16 [1,H,N,128] tensors")
    inputs, packed, repair = prepare_paired(q, k, v, mask)
    return run_int8(*inputs, packed, repair, library=library,
                    repair_library=repair_library or _default_repair_library())


def forward(q, k, v, mask, *, library=None, repair_library=None):
    if not supports(q, k, v, 128 ** -0.5):
        raise ValueError("BW1000 INT8 PV expects gfx936 BF16 [1,H,N,128] tensors")
    inputs, packed, repair = prepare_paired(q, k, v, mask)
    output = run_int8(*inputs, packed, repair, library=library,
                      repair_library=repair_library or _default_repair_library())
    return output.transpose(1, 2).contiguous()

def run_int8(q, k, v, prepared, repair, *, library=None, repair_library=None):
    (offsets, counts), qk, v_bits = prepared
    if isinstance(v_bits, torch.Tensor):
        codes, scales, _ = pack_values(v)
        prepared = (offsets, counts), qk, (codes, scales)
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    shape, stream = launch_int8(q, k, v, prepared, repair, output, library=library)
    retained_v = stationary_repair_values(v, repair)
    _, fallback = _fp16_stationary_entry_points(repair_library or _default_repair_library(), False)
    ptrs = tuple(x.data_ptr() for x in (*qk, retained_v, offsets, counts, output))
    error = fallback(*ptrs, ctypes.byref(shape), stream, 0, repair.data_ptr())
    if error:
        raise RuntimeError(f"BW1000 INT8 PV repair failed with HIP status {error}")
    return output
