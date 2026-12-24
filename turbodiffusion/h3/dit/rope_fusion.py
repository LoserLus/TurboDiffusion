"""Direct BF16 partial RoPE and fused Q/K RMSNorm for the H3 attention layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_rope(
    Q, K, C, S, WQ, WK, OQ, OK, T,
    H: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
    QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    CT: tl.constexpr, ST: tl.constexpr, EPSQ: tl.constexpr, EPSK: tl.constexpr,
    NORMALIZE: tl.constexpr, ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token, head = rows // H, rows % H
    lanes = tl.arange(0, D)
    partner = tl.where(lanes < ROT // 2, lanes + ROT // 2, lanes - ROT // 2)
    if tl.program_id(1) == 0:
        inp, out, weight = Q, OQ, WQ
        stride_t, stride_h, eps = QT, QH, EPSQ
    else:
        inp, out, weight = K, OK, WK
        stride_t, stride_h, eps = KT, KH, EPSK
    base = token[:, None] * stride_t + head[:, None] * stride_h
    real = token[:, None] < T
    values = tl.load(inp + base + lanes[None, :], real, 0).to(tl.float32)
    rotated = tl.load(inp + base + partner[None, :], real, 0).to(tl.float32)
    if NORMALIZE:
        # Match ATen's vectorized RMS reducer, which sums each consecutive
        # four channels within a lane before the descending warp reduction.
        pairs = tl.reshape(values, (ROWS, D // 4, 2, 2))
        x02, x13 = tl.split(pairs)
        x0, x2 = tl.split(x02)
        x1, x3 = tl.split(x13)
        lane_sum = ((x0 * x0 + x1 * x1) + x2 * x2) + x3 * x3
        grouped_lanes = tl.broadcast_to(tl.arange(0, D // 4)[None, :], (ROWS, D // 4))
        for stage in tl.static_range(0, 5):
            lane_sum += tl.gather(lane_sum, grouped_lanes ^ (16 >> stage), axis=1)
        total = tl.gather(lane_sum, tl.full((ROWS, 1), 0, tl.int32), axis=1)
        mean = tl.sum(total, 1) * (1.0 / D)
        scale = tl.rsqrt(mean + eps)[:, None]
        w = tl.load(weight + lanes).to(tl.float32)
        wr = tl.load(weight + partner).to(tl.float32)
        values = ((values * scale) * w[None, :]).to(tl.bfloat16).to(tl.float32)
        rotated = ((rotated * scale) * wr[None, :]).to(tl.bfloat16).to(tl.float32)
    rot_mask = real & (lanes[None, :] < ROT)
    cos = tl.load(C + token[:, None] * CT + lanes[None, :], rot_mask, 0).to(tl.float32)
    sin = tl.load(S + token[:, None] * ST + lanes[None, :], rot_mask, 0).to(tl.float32)
    rotated = tl.where(lanes[None, :] < ROT // 2, -rotated, rotated)
    # H3 eagerly writes both products in BF16, then adds with BF16 output.
    prod_l = (values * cos).to(tl.bfloat16).to(tl.float32)
    prod_r = (rotated * sin).to(tl.bfloat16).to(tl.float32)
    result = tl.where(lanes[None, :] < ROT, prod_l + prod_r, values)
    tl.store(out + rows[:, None] * D + lanes[None, :], result, real)


def _launch(q, k, cos, sin, q_weight=None, k_weight=None, eps_q=0.0, eps_k=0.0):
    t, h, d = q.shape
    rot = cos.shape[-1]
    if (q.shape != k.shape or d != 128 or rot != 96 or
            cos.shape != sin.shape or cos.shape != (t, rot) or
            any(x.dtype != torch.bfloat16 or x.stride(-1) != 1 for x in (q, k, cos, sin))):
        raise ValueError("Unsupported H3 BF16 Q/K or partial RoPE layout")
    normalize = q_weight is not None
    if normalize and any(w.shape != (d,) or w.dtype != torch.bfloat16 or not w.is_contiguous()
                         for w in (q_weight, k_weight)):
        raise ValueError("Unsupported H3 RMSNorm weights")
    out_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    out_k = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    rows = 16
    _qk_rope[(triton.cdiv(t * h, rows), 2)](
        q, k, cos, sin, q_weight if normalize else q, k_weight if normalize else k,
        out_q, out_k, t, h, d, rot, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        cos.stride(0), sin.stride(0), eps_q, eps_k, normalize, rows,
        num_warps=4, enable_fp_fusion=False,
    )
    return out_q, out_k


def direct_rope(q, k, cos, sin):
    """Write RoPE directly to the consumer layout, with the existing BF16 arithmetic."""
    return _launch(q, k, cos, sin)


def fused_qk(attn, q, k, cos, sin):
    """Read strided Q/K from the projection and write normalized, rotated Q/K."""
    return _launch(q, k, cos, sin, attn.q_norm.weight, attn.k_norm.weight,
                   attn.q_norm.eps, attn.k_norm.eps)


def qk_with_rope(attn, original, q, k, cos, sin, use_rope):
    if use_rope and cos is not None and sin is not None:
        return fused_qk(attn, q, k, cos, sin)
    return original(q, k, cos, sin, use_rope)
