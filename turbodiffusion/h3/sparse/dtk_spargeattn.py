"""BW1000 gfx936 SpargeAttn backend with the caller's explicit 128x64 block mask.

Uses the DTK ``spas_sage_attn._qattn`` extension from the sibling
``spargeattn`` checkout (INT8 Q/K, BF16 V) and reuses H3's own pooled top-k
plus prefix/suffix sink mask so the sparse selection policy is unchanged.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_tile_kernel(
    X, Out, Scale, Center, L,
    D: tl.constexpr, BLOCK: tl.constexpr, HAS_CENTER: tl.constexpr,
):
    pid = tl.program_id(0)
    nb = tl.cdiv(L, BLOCK)
    bh = pid // nb
    block = pid % nb
    row0 = block * BLOCK
    rows = tl.arange(0, 16)
    cols = tl.arange(0, D)
    center = tl.load(Center + bh * D + cols).to(tl.float32) if HAS_CENTER else 0.0
    peak = 0.0
    for offset in tl.static_range(0, BLOCK, 16):
        r = row0 + offset + rows
        values = tl.load(
            X + bh * L * D + r[:, None] * D + cols[None, :],
            mask=r[:, None] < L, other=0.0,
        ).to(tl.float32)
        if HAS_CENTER:
            values = values - center[None, :]
        peak = tl.maximum(peak, tl.max(tl.max(tl.abs(values), axis=1), axis=0))
    scale = peak * (1.0 / 127.0) + 1e-7
    tl.store(Scale + pid, scale)
    inverse = 1.0 / scale
    for offset in tl.static_range(0, BLOCK, 16):
        r = row0 + offset + rows
        mask = r[:, None] < L
        values = tl.load(
            X + bh * L * D + r[:, None] * D + cols[None, :],
            mask=mask, other=0.0,
        ).to(tl.float32)
        if HAS_CENTER:
            values = values - center[None, :]
        scaled = values * inverse
        quantized = tl.where(
            scaled >= 0, tl.floor(scaled + 0.5), -tl.floor(-scaled + 0.5),
        )
        quantized = tl.maximum(-127.0, tl.minimum(127.0, quantized)).to(tl.int8)
        tl.store(Out + bh * L * D + r[:, None] * D + cols[None, :], quantized, mask=mask)


def _quantize_qk_triton(x: torch.Tensor, block: int, center: torch.Tensor | None = None):
    batch, heads, length, dim = x.shape
    blocks = (length + block - 1) // block
    x = x.contiguous()
    out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scale = torch.empty((batch, heads, blocks), dtype=torch.float32, device=x.device)
    center_arg = center.contiguous() if center is not None else scale
    _quantize_tile_kernel[(batch * heads * blocks,)](
        x, out, scale, center_arg, length,
        D=dim, BLOCK=block, HAS_CENTER=center is not None,
        num_warps=4,
    )
    return out, scale


@triton.jit
def _pack_v_int8_kernel(V, Out, Scale, L, D: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nb = tl.cdiv(L, BLOCK)
    bh = pid // nb
    block = pid % nb
    tokens = block * BLOCK + tl.arange(0, BLOCK)
    valid = tokens < L
    for channel0 in tl.static_range(0, D, 16):
        channels = channel0 + tl.arange(0, 16)
        values = tl.load(
            V + (bh * L + tokens[None, :]) * D + channels[:, None],
            mask=valid[None, :], other=0.0,
        ).to(tl.float32)
        peak = tl.max(tl.abs(values), axis=1)
        scale = peak * (1.0 / 127.0) + 1e-7
        scaled = values / scale[:, None]
        quantized = tl.where(
            scaled >= 0, tl.floor(scaled + 0.5), -tl.floor(-scaled + 0.5),
        )
        quantized = tl.maximum(-127.0, tl.minimum(127.0, quantized)).to(tl.int8)
        offsets = bh * nb * D * BLOCK + block * D * BLOCK + channels[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        tl.store(Out + offsets, quantized)
        tl.store(Scale + bh * nb * D + block * D + channels, scale)


def _quantize_v_triton(v: torch.Tensor, block: int = 64):
    batch, heads, length, dim = v.shape
    blocks = (length + block - 1) // block
    v = v.contiguous()
    packed = torch.empty((batch, heads, blocks, dim, block), dtype=torch.int8, device=v.device)
    scale = torch.empty((batch, heads, blocks, dim), dtype=torch.float32, device=v.device)
    _pack_v_int8_kernel[(batch * heads * blocks,)](
        v, packed, scale, length, D=dim, BLOCK=block, num_warps=4,
    )
    return packed, scale


def _quantize_v(v: torch.Tensor, block: int = 64):
    batch, heads, length, dim = v.shape
    blocks = (length + block - 1) // block
    padded = blocks * block
    values = v.float()
    if padded != length:
        values = torch.nn.functional.pad(values, (0, 0, 0, padded - length))
    tiles = values.view(batch, heads, blocks, block, dim).transpose(-1, -2)
    scale = tiles.abs().amax(dim=-1) * (1.0 / 127.0) + 1e-7
    quantized = torch.round(tiles / scale[..., None]).clamp_(-127, 127).to(torch.int8)
    return quantized.contiguous(), scale.contiguous()


_THRESHOLDS: dict[tuple, torch.Tensor] = {}


def _threshold(device, value: float, heads: int) -> torch.Tensor:
    key = (device, value, heads)
    cached = _THRESHOLDS.get(key)
    if cached is None:
        cached = torch.full((heads,), value, dtype=torch.float32, device=device)
        _THRESHOLDS[key] = cached
    return cached


def _qattn_candidates() -> list[Path]:
    candidates = []
    override = os.environ.get("SPARGEATTN_QATTN_SO")
    if override:
        candidates.append(Path(override))
    roots = [Path("/workspace/spargeattn"), Path(__file__).resolve().parents[4] / "spargeattn"]
    for root in roots:
        package = root / "spas_sage_attn"
        candidates.extend(sorted(package.glob("_qattn*.so")))
    return candidates


@lru_cache(maxsize=1)
def _qattn():
    for path in _qattn_candidates():
        if path.is_file():
            import importlib.util

            spec = importlib.util.spec_from_file_location("_qattn", path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    searched = ", ".join(str(p) for p in _qattn_candidates()) or "(none)"
    raise ImportError(
        "Build the DTK spargeattn extension first (SPARGE_GFX_ARCHS=gfx936 "
        "python setup.py build_ext --inplace) or set SPARGEATTN_QATTN_SO; "
        f"searched: {searched}"
    )


def supports(q, k, v, scale):
    return (
        torch.version.hip is not None
        and q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[-1] == 128
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and (scale is None or math.isfinite(float(scale)))
        and torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx936")
    )


def _quantize_qk(x: torch.Tensor, block: int, center: torch.Tensor | None = None):
    """Symmetric per-block INT8 quantization matching the DTK kernel scale layout."""
    batch, heads, length, dim = x.shape
    blocks = (length + block - 1) // block
    padded = blocks * block
    values = x.float()
    if center is not None:
        values = values - center
    if padded != length:
        values = torch.nn.functional.pad(values, (0, 0, 0, padded - length))
    tiles = values.view(batch, heads, blocks, block, dim)
    scale = tiles.abs().amax(dim=(3, 4)) * (1.0 / 127.0) + 1e-7
    quantized = torch.round(tiles / scale[..., None, None]).clamp_(-127, 127).to(torch.int8)
    quantized = quantized.view(batch, heads, padded, dim)[:, :, :length].contiguous()
    return quantized, scale.contiguous()


@triton.jit
def _scatter_selected(Mask, Out, Counts, NK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    rank = 0
    for start in tl.static_range(0, NK, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        sel = tl.load(Mask + row * NK + cols, cols < NK, other=0) != 0
        pos = tl.cumsum(sel.to(tl.int32), 0)
        slot = rank + tl.maximum(pos - 1, 0)
        tl.store(Out + row * NK + slot, cols, sel & (cols < NK))
        rank += tl.sum(sel.to(tl.int32), 0)
    tl.store(Counts + row, rank)


@triton.jit
def _delta_lut(Cols, Lut, Counts, NK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(Counts + row)
    for start in tl.static_range(0, NK, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        cur = tl.load(Cols + row * NK + cols, cols < NK, other=0)
        prev = tl.load(Cols + row * NK + cols - 1, (cols > 0) & (cols < count), other=0)
        delta = tl.where(cols < count, cur - prev, 0).to(tl.int32)
        tl.store(Lut + row * NK + cols, delta, cols < NK)


def _mask_to_lut_fast(mask: torch.Tensor):
    if mask.ndim != 4 or not mask.is_cuda:
        return _mask_to_lut(mask)
    selected = mask.contiguous()
    batch, heads, query_blocks, kv_blocks = selected.shape
    rows = batch * heads * query_blocks
    cols_buf = torch.empty(selected.shape, dtype=torch.int32, device=selected.device)
    lut = torch.empty(selected.shape, dtype=torch.int32, device=selected.device)
    counts = torch.empty(selected.shape[:-1], dtype=torch.int32, device=selected.device)
    block = min(triton.next_power_of_2(kv_blocks), 2048)
    _scatter_selected[(rows,)](selected, cols_buf, counts, kv_blocks, block, num_warps=4)
    _delta_lut[(rows,)](cols_buf, lut, counts, kv_blocks, block, num_warps=4)
    return lut, counts


def _mask_to_lut(mask: torch.Tensor):
    """Pack an explicit block mask into the DTK delta-encoded LUT and counts."""
    if mask.ndim != 4:
        raise ValueError("mask must have shape [B,H,ceil(Nq/128),ceil(Nk/64)]")
    selected = mask.to(torch.bool).contiguous()
    batch, heads, query_blocks, kv_blocks = selected.shape
    block_ids = torch.arange(kv_blocks, device=mask.device, dtype=torch.int32)
    sentinel = torch.full((1, 1, 1, kv_blocks), kv_blocks, device=mask.device, dtype=torch.int32)
    packed = torch.where(selected, block_ids.view(1, 1, 1, kv_blocks), sentinel)
    ordered = packed.sort(dim=-1).values
    previous = torch.cat([torch.zeros_like(ordered[..., :1]), ordered[..., :-1]], dim=-1)
    deltas = (ordered - previous).to(torch.int32)
    counts = selected.sum(dim=-1, dtype=torch.int32)
    positions = torch.arange(kv_blocks, device=mask.device, dtype=torch.int32).view(1, 1, 1, kv_blocks)
    deltas = torch.where(positions < counts.unsqueeze(-1), deltas, torch.zeros_like(deltas))
    return deltas.contiguous(), counts.contiguous()


@torch.compiler.disable
def forward(q, k, v, mask, *, scale=None, pvthreshd=50.0, smooth_k=True, precision=None):
    """Apply the explicit H3 block mask on HND BF16 tensors; return HND output."""
    if not supports(q, k, v, scale):
        raise ValueError("spargeattn_gfx936 requires gfx936 BF16 HND tensors with head_dim 128")
    if precision is None:
        precision = os.environ.get("H3_SPARGEATTN_PRECISION", "int8_bf16")
    if precision not in ("int8_bf16", "int8"):
        raise ValueError(f"unsupported spargeattn precision: {precision!r}")
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    key_length = k.shape[-2]
    query_blocks = (length + 127) // 128
    kv_blocks = (key_length + 63) // 64
    if mask.shape != (batch, heads, query_blocks, kv_blocks) or mask.device != q.device:
        raise ValueError(
            f"mask must be on {q.device} with shape {(batch, heads, query_blocks, kv_blocks)}"
        )
    scale = float(dim ** -0.5 if scale is None else scale)
    lut, counts = _mask_to_lut_fast(mask)
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    threshold = _threshold(q.device, float(pvthreshd), heads)
    qattn = _qattn()
    fast_name = ("spas_sage2_int8_block_sparse_gfx936" if precision == "int8"
                 else "spas_sage2_int8_bf16_block_sparse_gfx936")
    if hasattr(qattn, fast_name):
        getattr(qattn, fast_name)(q, k, v.contiguous(), output, lut, counts, threshold, scale)
        return output

    center = k.float().mean(dim=-2, keepdim=True) if smooth_k else None
    if q.is_cuda:
        q_int8, q_scale = _quantize_qk_triton(q, 128)
        k_int8, k_scale = _quantize_qk_triton(k, 64, center)
    else:
        q_int8, q_scale = _quantize_qk(q, 128)
        k_int8, k_scale = _quantize_qk(k, 64, center)
    if precision == "int8":
        if v.is_cuda:
            v_int8, v_scale = _quantize_v_triton(v)
        else:
            v_int8, v_scale = _quantize_v(v)
        _qattn().qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            q_int8, k_int8, v_int8, output, lut, counts, threshold,
            q_scale, k_scale, v_scale, False, scale,
        )
    else:
        _qattn().qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            q_int8, k_int8, v.contiguous(), output, lut, counts, threshold,
            q_scale, k_scale, False, scale,
        )
    return output
