"""Direct BF16 partial RoPE for the MiniMax H3 video VAE."""

from functools import wraps
import sys
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_rope(
    X, COS, SIN, OUT, COUNT,
    H: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
    XB: tl.constexpr, XN: tl.constexpr, XH: tl.constexpr,
    CB: tl.constexpr, CN: tl.constexpr, CD: tl.constexpr,
    SB: tl.constexpr, SN: tl.constexpr, SD: tl.constexpr,
    ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    batch = tl.program_id(1)
    token, head = row // H, row % H
    lane = tl.arange(0, BLOCK_D)
    base = (batch * XB + token * XN + head * XH)[:, None]
    valid = (row[:, None] < COUNT) & (lane[None, :] < D)
    rotate = valid & (lane[None, :] < ROT)
    partner = tl.where(lane < ROT // 2, lane + ROT // 2, lane - ROT // 2)

    original = tl.load(X + base + lane[None, :], valid, 0)
    value = original.to(tl.float32)
    other = tl.load(X + base + partner[None, :], rotate, 0)
    # Flip the BF16 sign bit so that rotating +0 gives the eager path's -0.
    flip = tl.where(lane[None, :] < ROT // 2, 0x8000, 0).to(tl.uint16)
    other = (other.to(tl.uint16, bitcast=True) ^ flip).to(tl.bfloat16, bitcast=True).to(tl.float32)
    cos = tl.load(COS + (batch * CB + token * CN)[:, None] + lane[None, :] * CD, rotate, 0)
    sin = tl.load(SIN + (batch * SB + token * SN)[:, None] + lane[None, :] * SD, rotate, 0)

    # The eager path casts trig to BF16, rounds both products to BF16, and
    # then performs the add. Materialize those round points in registers.
    cos_bf16 = cos.to(tl.bfloat16).to(tl.float32)
    sin_bf16 = sin.to(tl.bfloat16).to(tl.float32)
    left = (value * cos_bf16).to(tl.bfloat16).to(tl.float32)
    right = (other * sin_bf16).to(tl.bfloat16).to(tl.float32)
    output = tl.where(rotate, (left + right).to(tl.bfloat16), original)
    tl.store(OUT + (batch * COUNT + row[:, None]) * D + lane[None, :], output, valid)


def _supports(x, rotary):
    cos, sin = rotary
    if (x.ndim != 4 or x.dtype != torch.bfloat16 or not x.is_cuda or
            x.requires_grad or x.stride(-1) != 1 or not x.numel() or cos.ndim != 4):
        return False
    batch, tokens, _, head_dim = x.shape
    rotation = cos.shape[-1]
    return (
        0 < rotation <= head_dim <= 256 and rotation % 2 == 0 and
        sin.shape == cos.shape and cos.shape[0] in (1, batch) and
        cos.shape[1] in (1, tokens) and cos.shape[2] == 1 and
        cos.device == sin.device == x.device and
        cos.dtype in (torch.bfloat16, torch.float16, torch.float32) and
        sin.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def direct_vae_rope(x, rotary):
    """Compute a supported RoPE call and write its final contiguous output."""
    cos, sin = rotary
    batch, tokens, heads, head_dim = x.shape
    count = tokens * heads
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows = 16
    _direct_rope[(triton.cdiv(count, rows), batch)](
        x, cos, sin, output, count, heads, head_dim, cos.shape[-1],
        *x.stride()[:3],
        cos.stride(0) if cos.shape[0] > 1 else 0,
        cos.stride(1) if cos.shape[1] > 1 else 0,
        cos.stride(-1),
        sin.stride(0) if sin.shape[0] > 1 else 0,
        sin.stride(1) if sin.shape[1] > 1 else 0,
        sin.stride(-1),
        rows, triton.next_power_of_2(head_dim), num_warps=4, enable_fp_fusion=False,
    )
    return output


def install_vae_rope(video_model, stack, dispatch):
    """Route the resident video decoder's RoPE calls through a mode switch."""
    model = getattr(video_model, "model", video_model)
    modules = {
        sys.modules[type(block.attn).__module__]
        for block in model.decoder.transformer_blocks
    }
    if not modules:
        raise ValueError("No video VAE attention blocks found")

    def wrap(original):
        @wraps(original)
        def apply(x, rotary_pos_emb):
            if not _supports(x, rotary_pos_emb):
                return original(x, rotary_pos_emb)
            return dispatch(
                "vae_rope", lambda: original(x, rotary_pos_emb), lambda: direct_vae_rope(x, rotary_pos_emb),
            )
        return apply

    for module in modules:
        stack.enter_context(patch.object(module, "apply_rotary_pos_emb", wrap(module.apply_rotary_pos_emb)))
