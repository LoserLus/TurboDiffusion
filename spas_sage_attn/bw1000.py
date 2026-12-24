"""Sparse SageAttention-compatible forward interfaces on BW1000."""

from dataclasses import dataclass
import math

import torch
import triton

from .cdf import pack_cdf
from .kernels import pack_mask, pooled_cosine, pooled_scores, select_topk, sparse_forward


@dataclass(frozen=True)
class _BlockPlan:
    shape: tuple[int, int, int, int]
    indices: torch.Tensor
    counts: torch.Tensor


def prepare_block_mask(mask_id):
    """Pack a fixed [B,H,ceil(Nq/128),ceil(Nk/64)] mask once for repeated use.

    Mask entries are kept exactly when nonzero. Rebuild the plan if the mask changes.
    """
    if mask_id.ndim != 4 or any(n == 0 for n in mask_id.shape):
        raise ValueError("mask_id must have nonempty shape [B,H,ceil(Nq/128),ceil(Nk/64)]")
    if not mask_id.is_cuda or not torch.version.hip:
        raise ValueError("mask_id must be on a HIP device")
    if mask_id.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("mask_id must be bool or integer")
    mask_id = mask_id.contiguous()
    indices = torch.empty(mask_id.shape, dtype=torch.int32, device=mask_id.device)
    counts = torch.empty(mask_id.shape[:-1], dtype=torch.int32, device=mask_id.device)
    nk = mask_id.shape[-1]
    with torch.cuda.device(mask_id.device):
        pack_mask[(counts.numel(),)](mask_id, indices, counts, nk, triton.next_power_of_2(nk),
                                    num_warps=1 if nk <= 256 else 4)
    return _BlockPlan(tuple(mask_id.shape), indices, counts)


def _inputs(q, k, v, tensor_layout, dropout_p, pvthreshd, scale, output_dtype, is_causal):
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError("tensor_layout must be HND or NHD")
    if dropout_p != 0:
        raise NotImplementedError("BW1000 attention is inference-only; dropout_p must be 0")
    if any(t.ndim != 4 or t.dtype != q.dtype or t.device != q.device for t in (k, v)) or q.ndim != 4:
        raise ValueError("q/k/v must be rank 4 with the same dtype and device")
    if not q.is_cuda or not torch.version.hip:
        raise ValueError("q/k/v must be on a HIP device")
    if not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx936"):
        raise ValueError("this backend targets gfx936 (BW1000)")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("q/k/v must be all BF16 or all FP16")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise RuntimeError("BW1000 attention is inference-only; use torch.inference_mode()")
    if tensor_layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    b, h, nq, d = q.shape
    kv_heads = k.shape[1]
    if (b == 0 or h == 0 or kv_heads == 0 or min(nq, k.shape[-2]) == 0 or k.shape != v.shape
            or k.shape[0] != b or k.shape[-1] != d):
        raise ValueError("q/k/v must share batch size and head dimension, and K and V must have equal shapes")
    if h % kv_heads:
        raise ValueError("the number of query heads must be a multiple of the number of K/V heads")
    if isinstance(pvthreshd, torch.Tensor):
        if pvthreshd.ndim > 1 or pvthreshd.numel() not in (1, h):
            raise ValueError("pvthreshd must be a number or one value per head")
    elif not isinstance(pvthreshd, (int, float)) or not 0 <= pvthreshd <= 50:
        raise ValueError("pvthreshd must be in [0, 50]")
    if d not in (64, 128):
        raise ValueError("supported head dimensions are 64 and 128")
    if is_causal and nq != k.shape[-2]:
        raise ValueError("causal attention requires equal Q and K/V sequence lengths")
    dtype = q.dtype if output_dtype is None else output_dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("output_dtype must be BF16, FP16, FP32 or None")
    scale = d ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return q, k, v, scale, dtype


def _run(q, k, v, plan, scale, dtype, causal, layout, return_sparsity, pvthreshd):
    b, h, nq, dim = q.shape
    nk = k.shape[-2]
    qblocks, kblocks = triton.cdiv(nq, 128), triton.cdiv(nk, 64)
    if plan is not None and (plan.shape != (b, h, qblocks, kblocks) or plan.indices.device != q.device):
        raise ValueError(f"mask must be on {q.device} and have shape {(b, h, qblocks, kblocks)}")
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    per_head_pv = isinstance(pvthreshd, torch.Tensor)
    use_pv = per_head_pv or pvthreshd != 50
    # Long noncausal D=64 tiles share each K/V load across more query rows.
    # PV skipping is tile-dependent and retains the original query geometry.
    tile = 128 if dim == 128 or (nq >= 1024 and not causal and not use_pv) else 64
    thresholds = (pvthreshd.to(q.device, torch.float32).reshape(-1).expand(h).contiguous()
                  if per_head_pv else q)
    threshold = 50.0 if per_head_pv else float(pvthreshd)
    with torch.cuda.device(q.device):
        sparse_forward[(triton.cdiv(nq, tile), h, b)](
            q, k, v, out, plan.indices if plan else q, plan.counts if plan else q,
            *q.stride(), *k.stride(), *v.stride(), nq, nk, scale * math.log2(math.e),
            thresholds, threshold, h, qblocks, kblocks, dim, tile, causal, plan is None,
            use_pv, per_head_pv, h // k.shape[1],
            num_warps=4, num_stages=1,
        )
    if layout == "NHD":
        out = out.transpose(1, 2)
    if return_sparsity:
        if plan is None:
            return out, 0.0
        if causal:
            valid = _causal_blocks(qblocks, kblocks, q.device)
            order = torch.arange(kblocks, device=q.device)
            counts = (valid.sum(-1)[None, None, :, None] > plan.indices).logical_and(
                order < plan.counts[..., None])
            active = counts.sum().item()
            total = b * h * sum(min(2 * (i + 1), kblocks) for i in range(qblocks))
        else:
            active = plan.counts.sum().item()
            total = b * h * qblocks * kblocks
        return out, 1.0 - active / total
    return out


def _causal_blocks(qblocks, kblocks, device):
    qi = torch.arange(qblocks, device=device)[:, None]
    ki = torch.arange(kblocks, device=device)[None, :]
    return ki < 2 * (qi + 1)


def _per_head(value, heads, device, name):
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or (name != "simthreshd1" and not 0 < value <= 1):
            raise ValueError(f"invalid {name}: {value}")
        return torch.full((heads,), float(value), dtype=torch.float32, device=device)
    if not isinstance(value, torch.Tensor) or value.ndim > 1 or value.numel() not in (1, heads):
        raise ValueError(f"{name} must be a number or a tensor with one value per head")
    return value.to(device=device, dtype=torch.float32).reshape(-1).expand(heads).contiguous()


def _pool(x, threshold, block, *, center=None, return_cosine=False):
    batch, heads, seq, dim = x.shape
    blocks = triton.cdiv(seq, block)
    means = torch.empty((batch, heads, blocks, dim), dtype=x.dtype, device=x.device)
    coherent = torch.empty((batch, heads, blocks), dtype=torch.float32 if return_cosine else torch.bool,
                           device=x.device)
    pooled_cosine[(blocks, heads, batch)](
        x, means, coherent, threshold, x if center is None else center, *x.stride(),
        seq, heads, dim, block, blocks, center is not None, return_cosine, num_warps=4,
    )
    return means, coherent


def _can_fuse_center(k):
    if k.stride(-1) != 1 or k.data_ptr() % 16:
        return False
    if k.is_contiguous() or k.transpose(1, 2).is_contiguous():
        return True
    _, heads, tokens, width = k.shape
    packed_stride = 3 * heads * width
    return k.stride() == (tokens * packed_stride, width, packed_stride, 1)


def _meansim_plan(q, k, causal, smooth_k, simthreshd1, cdfthreshd, topk, attention_sink):
    heads = q.shape[1]
    kv_heads = k.shape[1]
    threshold = _per_head(simthreshd1, heads, q.device, "simthreshd1")
    center = None
    if smooth_k:
        if _can_fuse_center(k):
            center = k.mean(dim=-2, keepdim=True).contiguous()
        else:
            # Materialization restores the original reduction layout for strided keys.
            k = k - k.mean(dim=-2, keepdim=True)
    qm, coherent_q = _pool(q, threshold, 128)
    km, coherent_k = _pool(k, threshold, 64, center=center, return_cosine=(heads != kv_heads))
    if heads != kv_heads:
        # Mean vectors stay per KV head. Thresholds and mask rows are per query head.
        per_group = threshold.view(1, kv_heads, heads // kv_heads, 1)
        coherent_k = (coherent_k.unsqueeze(2) > per_group).flatten(1, 2)
    nq, nk, dim = qm.shape[-2], km.shape[-2], qm.shape[-1]
    scores = torch.empty((*qm.shape[:2], nq, nk), dtype=qm.dtype, device=qm.device)
    pooled_scores[(triton.cdiv(nq, 16), triton.cdiv(nk, 32), q.shape[0] * heads)](
        qm, km, scores, nq, nk, dim, heads, kv_heads, num_warps=4,
    )
    if topk is not None and nk <= 1024:
        use_tensor = isinstance(topk, torch.Tensor)
        if use_tensor:
            ratios = _per_head(topk, heads, q.device, "topk")
            ratio = 0.0
        else:
            if not isinstance(topk, (int, float)) or not 0 < topk <= 1:
                raise ValueError(f"invalid topk: {topk}")
            ratio, ratios = float(topk), scores
        indices = torch.empty(scores.shape, dtype=torch.int32, device=q.device)
        counts = torch.empty(scores.shape[:-1], dtype=torch.int32, device=q.device)
        select_topk[(counts.numel(),)](
            scores, coherent_q, coherent_k, ratios, indices, counts, ratio,
            heads, nq, nk, triton.next_power_of_2(nk), causal, attention_sink, use_tensor,
            num_warps=1 if nk <= 256 else 4,
        )
        return _BlockPlan(tuple(scores.shape), indices, counts)
    eligible = coherent_k[:, :, None, :]
    if causal:
        causal_map = _causal_blocks(scores.shape[-2], scores.shape[-1], q.device)
        eligible = eligible & causal_map
    scores = scores.masked_fill(~eligible, -torch.inf)
    sorted_scores, order = scores.sort(dim=-1, descending=True, stable=True)
    if topk is not None:
        ratio = _per_head(topk, heads, q.device, "topk")
        limits = (ratio * scores.shape[-1]).to(torch.int32).clamp(1, scores.shape[-1])[None, :, None, None]
    else:
        ratio = _per_head(cdfthreshd, heads, q.device, "cdfthreshd")
        probs = (sorted_scores.float() * q.shape[-1] ** -0.5).softmax(-1)
        cumulative = probs.cumsum(-1)
        if nk <= 1024:
            indices, counts = pack_cdf(cumulative, order, coherent_q, coherent_k, ratio, causal, attention_sink)
            return _BlockPlan(tuple(scores.shape), indices, counts)
        # Like upstream searchsorted(right=True), with a minimum of one block.
        limits = (cumulative <= ratio[None, :, None, None]).sum(-1, keepdim=True).clamp_min(1)
    rank = torch.arange(scores.shape[-1], device=q.device)
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected.scatter_(-1, order, (rank < limits).expand_as(order))
    # Incoherent blocks bypass mean-similarity filtering.
    selected = selected | ~coherent_k[:, :, None, :] | ~coherent_q[..., None]
    # CDF=1 keeps every eligible block, even when cumulative rounding exceeds one.
    if topk is None:
        selected = selected | (ratio[None, :, None, None] >= 1.0)
    if attention_sink:
        selected[..., 0] = True
    if causal:
        selected = selected & causal_map
    return prepare_block_mask(selected)


@torch.compiler.disable
def block_sparse_sage2_attn_cuda(q, k, v, mask_id=None, dropout_p=0.0, scale=None, smooth_k=True,
                                 pvthreshd=50, attention_sink=False, tensor_layout="HND",
                                 output_dtype=None, return_sparsity=False, *, is_causal=False):
    """Compute attention with a 128×64 mask or plan whose head axis is the query head axis.

    In grouped-query attention, each consecutive group of query heads uses one K/V head.
    """
    q, k, v, scale, dtype = _inputs(q, k, v, tensor_layout, dropout_p, pvthreshd, scale,
                                  output_dtype, is_causal)
    if isinstance(mask_id, _BlockPlan):
        if attention_sink:
            raise ValueError("enable the sink in the mask before preparing a reusable plan")
        plan = mask_id
    elif mask_id is None:
        plan = None
    else:
        shape = (q.shape[0], q.shape[1], triton.cdiv(q.shape[-2], 128), triton.cdiv(k.shape[-2], 64))
        if mask_id.shape != shape or mask_id.device != q.device:
            raise ValueError(f"mask must be on {q.device} and have shape {shape}")
        if attention_sink:
            mask_id = mask_id.clone()
            mask_id[..., 0] = True
        plan = prepare_block_mask(mask_id)
    # Subtracting a key mean adds the same constant to all eligible logits.
    # The floating-point backend has no quantization scales to smooth.
    return _run(q, k, v, plan, scale, dtype, is_causal, tensor_layout, return_sparsity, pvthreshd)


@torch.compiler.disable
def spas_sage2_attn_meansim_topk_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                      smooth_k=True, simthreshd1=-0.1, cdfthreshd=None, topk=0.5,
                                      pvthreshd=50, attention_sink=False, tensor_layout="HND",
                                      output_dtype=None, return_sparsity=False):
    """Select blocks per query head by the mean-similarity gate and top-k (or CDF)."""
    if attn_mask is not None:
        raise NotImplementedError("use block_sparse_sage2_attn_cuda for a supplied block mask")
    if (cdfthreshd is None) == (topk is None):
        raise ValueError("set exactly one of topk and cdfthreshd")
    q, k, v, scale, dtype = _inputs(q, k, v, tensor_layout, dropout_p, pvthreshd, scale,
                                  output_dtype, is_causal)
    with torch.cuda.device(q.device):
        # A scalar full-retention setting keeps all reachable blocks.
        retention = topk if cdfthreshd is None else cdfthreshd
        if isinstance(retention, (int, float)) and retention == 1:
            _per_head(simthreshd1, q.shape[1], q.device, "simthreshd1")
            plan = None
        else:
            plan = _meansim_plan(q, k, is_causal, smooth_k, simthreshd1, cdfthreshd, topk, attention_sink)
    return _run(q, k, v, plan, scale, dtype, is_causal, tensor_layout, return_sparsity, pvthreshd)
