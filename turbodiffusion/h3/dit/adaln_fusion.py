"""Single-write BF16 AdaLN modulation and residual gating for the H3 DiT."""

from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_or_gate(
    X, A, B, IDX, OUT, rows,
    WIDTH: tl.constexpr, TABLE_ROWS: tl.constexpr,
    STRIDE_X: tl.constexpr, STRIDE_A: tl.constexpr, STRIDE_B: tl.constexpr,
    STRIDE_IDX: tl.constexpr, GATE: tl.constexpr,
    ROW_TILE: tl.constexpr, COL_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.program_id(1) * COL_TILE + tl.arange(0, COL_TILE)
    row_valid = row < rows
    valid = row_valid[:, None] & (col[None, :] < WIDTH)
    indices = tl.load(IDX + row * STRIDE_IDX, row_valid, 0)
    parameter_valid = row_valid & (indices >= 0) & (indices < TABLE_ROWS)
    tl.device_assert(~row_valid | parameter_valid, "Invalid H3 AdaLN index")
    parameter_mask = parameter_valid[:, None] & (col[None, :] < WIDTH)
    idx = indices.to(tl.int32)
    x = tl.load(X + row[:, None] * STRIDE_X + col[None, :], valid, 0).to(tl.float32)
    a = tl.load(A + idx[:, None] * STRIDE_A + col[None, :], parameter_mask, 0).to(tl.float32)

    if GATE:
        update = tl.load(B + row[:, None] * STRIDE_B + col[None, :], valid, 0).to(tl.float32)
        gated = (a * update).to(tl.bfloat16).to(tl.float32)
        output = x + gated
    else:
        shift = tl.load(B + idx[:, None] * STRIDE_B + col[None, :], parameter_mask, 0).to(tl.float32)
        # Each original torch operation writes BF16, including 1 + scale.
        scaled = (1.0 + a).to(tl.bfloat16).to(tl.float32)
        modulated = (x * scaled).to(tl.bfloat16).to(tl.float32)
        output = modulated + shift
    tl.store(OUT + row[:, None] * WIDTH + col[None, :], output, valid)


def _supported(x, a, b, idx, *, gate):
    return (
        x.is_cuda
        and all(t.device == x.device and t.dtype == torch.bfloat16 and t.ndim == 2
                and t.stride(1) == 1 for t in (x, a, b))
        and x.numel() > 0
        and a.shape[0] > 0
        and a.shape[1] == x.shape[1]
        and b.shape == (x.shape if gate else a.shape)
        and idx.device == x.device
        and idx.dtype in (torch.int32, torch.int64)
        and idx.shape == (x.shape[0],)
        and (not torch.is_grad_enabled() or not any(t.requires_grad for t in (x, a, b)))
    )


def _launch(x, a, b, idx, *, gate):
    rows, width = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    row_tile, col_tile = 8, 512
    grid = (triton.cdiv(rows, row_tile), triton.cdiv(width, col_tile))
    _adaln_or_gate[grid](
        x, a, b, idx, out, rows, width, a.shape[0], x.stride(0), a.stride(0),
        b.stride(0), idx.stride(0), gate, row_tile, col_tile,
        num_warps=4, enable_fp_fusion=False,
    )
    return out


def install_adaln(stack, dispatch):
    """Patch the two main-block helpers within this resident model's lifetime."""
    from turbodiffusion.h3.dit import model

    original_modulate = model._modulate
    original_gate = model._gate

    def modulate(hidden, shift, scale, idx):
        def original():
            return original_modulate(hidden, shift, scale, idx)

        if not _supported(hidden, scale, shift, idx, gate=False):
            return original()
        return dispatch(
            "adaln_modulate", original,
            lambda: _launch(hidden, scale, shift, idx, gate=False),
        )

    def gate(residual, gates, update, idx):
        def original():
            return original_gate(residual, gates, update, idx)

        if not _supported(residual, gates, update, idx, gate=True):
            return original()
        return dispatch(
            "residual_gate", original,
            lambda: _launch(residual, gates, update, idx, gate=True),
        )

    stack.enter_context(patch.object(model, "_modulate", modulate))
    stack.enter_context(patch.object(model, "_gate", gate))
