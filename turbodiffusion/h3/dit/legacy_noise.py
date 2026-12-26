"""Torch 2.11-compatible CPU bfloat16 normal draws for H3 packed noise.

``torch.randn(..., dtype=torch.bfloat16)`` on CPU changed between torch 2.11
(the delivery baseline for this repository) and torch 2.13 (the current base
image).  In 2.11 ``normal_fill<BFloat16>`` fills a bf16 buffer with bf16
uniforms (``uniform_real_distribution<BFloat16>``) and then applies Box-Muller
with ``scalar_t`` (bf16) arithmetic.  2.13 instead computes Box-Muller in
float32 and casts at the end.  That changes both the seed-0 draw and the
distribution (old: std ~0.9923, |z| <= 3.328; new: std ~1.0, |z| up to ~5).

The delivery image was validated with the 2.11 distribution; its seed-0 noise
gives clean 10s videos while the 2.13 seed-0 draw triggers ghosting.  Reproduce
the 2.11 algorithm here so "same seed" keeps giving the same initial noise as
the reference package.

Old bf16 uniform derivation (from the float32 uniform consumption):
    val = round(f32_uniform * 2**24)     # low 24 bits of generator->random()
    u_bf16 = ((val & 0xFF) / 256).to(bf16)
For ``numel < 16`` both torch versions take the same float path, so the caller
keeps ``torch.randn`` there.
"""
from __future__ import annotations

import math

import torch

_UNIFORM_SCALE = float(1 << 24)
_MIN_LEGACY_ELEMENTS = 16


def _bf16_uniform(count: int, generator: torch.Generator) -> torch.Tensor:
    raw = torch.rand(count, generator=generator, dtype=torch.float32)
    val = (raw * _UNIFORM_SCALE).round().to(torch.int64)
    return ((val & 0xFF).to(torch.float32) / 256.0).to(torch.bfloat16)


def _box_muller_bf16(blocks: torch.Tensor) -> torch.Tensor:
    """Apply the torch 2.11 bf16 Box-Muller step to a (n, 16) uniform block."""
    first = blocks[:, :8].float()
    second = blocks[:, 8:].float()
    u1 = (1.0 - first).to(torch.bfloat16).float()
    radius = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi * second).to(torch.bfloat16).float()
    out = torch.empty_like(blocks)
    out[:, :8] = (radius * torch.cos(theta)).to(torch.bfloat16)
    out[:, 8:] = (radius * torch.sin(theta)).to(torch.bfloat16)
    return out


def legacy_bf16_normal(shape, generator: torch.Generator) -> torch.Tensor:
    """Draw bf16 N(0, 1) exactly like torch 2.11's CPU normal_fill did."""
    shape = tuple(int(v) for v in shape)
    count = math.prod(shape)
    if count < _MIN_LEGACY_ELEMENTS:
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)
    uniforms = _bf16_uniform(count, generator)
    out = torch.empty_like(uniforms)
    full_blocks = count // 16
    if full_blocks:
        head = uniforms[: full_blocks * 16].view(full_blocks, 16)
        out[: full_blocks * 16] = _box_muller_bf16(head).reshape(-1)
    if count % 16:
        # 2.11 refills the last 16 slots with fresh uniforms and recomputes them.
        tail = _bf16_uniform(16, generator)
        out[count - 16:] = _box_muller_bf16(tail.view(1, 16)).reshape(-1)
    return out.view(shape).contiguous()
