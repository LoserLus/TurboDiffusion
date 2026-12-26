"""Attention adapters for the H3 token layout."""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F


def _add_sink_blocks(
    mask: torch.Tensor, pre: int, post: int, block_q: int, block_k: int,
    *, query_length: int, key_length: int,
) -> None:
    """Preserve dense prefix/suffix query rows and key columns, rounded to blocks."""
    if pre:
        mask[..., : (pre + block_q - 1) // block_q, :] = 1
        mask[..., : (pre + block_k - 1) // block_k] = 1
    if post:
        # The final block can be partial; start at the first actual suffix token.
        mask[..., max(query_length - post, 0) // block_q :, :] = 1
        mask[..., max(key_length - post, 0) // block_k :] = 1


def _mask_to_offsets(mask: torch.Tensor, block_k: int):
    """Pack a dense block mask into the native BW1000 CSR-like plan."""
    if mask.ndim != 4 or mask.shape[0] != 1:
        raise ValueError("BW1000 sparse attention currently requires batch size 1")
    selected = mask.to(torch.bool)
    slots = selected.shape[-1]
    block_ids = torch.arange(slots, device=mask.device, dtype=torch.int32)
    invalid = torch.full_like(block_ids, slots)
    packed = torch.where(selected, block_ids.view(1, 1, 1, -1), invalid)
    # Stable ordering is unnecessary; the kernel only consumes the first count entries.
    offsets = packed.sort(dim=-1).values.mul(block_k).contiguous()
    counts = selected.sum(dim=-1, dtype=torch.int32).contiguous()
    return offsets, counts


def attention_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    backend: str = "sdpa",
    scale: float | None = None,
    sparge_attn_topk: float = 0.5,
    sparge_attn_pre_sink_length: int = 0,
    sparge_attn_post_sink_length: int = 0,
) -> torch.Tensor:
    """Accept [batch, sequence, heads, dim] and preserve that layout."""
    if q.ndim != 4:
        raise ValueError(f"expected [B,S,H,D], got {tuple(q.shape)}")
    if backend == "sparge_attn":
        try:
            from spas_sage_attn import block_sparse_sage2_attn_cuda  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install public thu-ml/SpargeAttn (spas_sage_attn); see docs/h3_i2va.md"
            ) from exc
    q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    if backend in ("sparge_attn", "sparge_attn_int8_fp16", "sparge_attn_int8_pv", "spargeattn_gfx936", "bw_sparse_hip"):
        topk = float(sparge_attn_topk)
        pre, post = int(sparge_attn_pre_sink_length), int(sparge_attn_post_sink_length)
        if not 0 < topk <= 1:
            raise ValueError("sparge_attn_topk must be in (0, 1]")
        if pre < 0 or post < 0:
            raise ValueError("sparse attention sink lengths must be nonnegative")
        # Both the public and native BW1000 backends use the H3 128x64 plan.
        if q.shape[-2] < 128:
            out = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=False)
        else:
            from turbodiffusion.h3.pooling import get_block_map

            sm90 = not torch.version.hip and torch.cuda.get_device_capability(q.device) == (9, 0)
            block_q, block_k = (64, 128) if sm90 else (128, 64)
            key_blocks = (k.shape[-2] + block_k - 1) // block_k
            min_topk = math.nextafter(1 / key_blocks, 1.0)
            mask, _, _ = get_block_map(
                q, k, max(topk, min_topk), BLKQ=block_q, BLKK=block_k
            )
            _add_sink_blocks(
                mask, pre, post, block_q, block_k,
                query_length=q.shape[-2], key_length=k.shape[-2],
            )
            if backend == "spargeattn_gfx936":
                from turbodiffusion.h3.sparse import dtk_spargeattn
                if not dtk_spargeattn.supports(q, k, v, scale):
                    raise ValueError("spargeattn_gfx936 requires gfx936 BF16 HND tensors with head_dim 128")
                out = dtk_spargeattn.forward(q, k, v, mask, scale=scale)
            elif backend == "bw_sparse_hip":
                if sm90 or q.shape[-1] != 128 or q.shape[0] != 1:
                    raise ValueError("bw_sparse_hip requires gfx936-style [1,H,N,128] input")
                expected_scale = 1.0 / math.sqrt(128.0)
                if scale is not None and abs(float(scale) - expected_scale) > 1e-5:
                    raise ValueError("bw_sparse_hip has a fixed 1/sqrt(128) scale")
                from turbodiffusion.h3.sparse.bw_sparse_hip import forward

                offsets, counts = _mask_to_offsets(mask, block_k)
                q_nhd, k_nhd, v_nhd = (x.transpose(1, 2).contiguous() for x in (q, k, v))
                out = forward(
                    q_nhd, k_nhd, v_nhd, offsets, counts,
                    config=int(os.environ.get("BW_SPARSE_HIP_CONFIG", "7")),
                ).transpose(1, 2).contiguous()
            elif backend == "sparge_attn_int8_fp16":
                from turbodiffusion.h3.sparse import explicit
                if not explicit.supports(q, k, v, scale):
                    raise ValueError("sparge_attn_int8_fp16 requires gfx936 BF16 HND tensors")
                # ``explicit.forward`` already returns HND layout.  The common
                # return below converts it back to the caller's [B,S,H,D] layout.
                out = explicit.forward(q, k, v, mask)
            elif backend == "sparge_attn_int8_pv":
                from turbodiffusion.h3.sparse import pv_int8
                if not pv_int8.supports(q, k, v, scale):
                    raise ValueError("sparge_attn_int8_pv requires gfx936 BF16 HND tensors")
                # The INT8 PV kernel writes contiguous NHD directly; skip the
                # two transpose/copy passes the generic return would add.
                return pv_int8.forward_to_nhd(q, k, v, mask)
            else:
                try:
                    from spas_sage_attn import block_sparse_sage2_attn_cuda
                except ImportError as exc:
                    raise ImportError(
                        "Install public thu-ml/SpargeAttn (spas_sage_attn); see docs/h3_i2va.md"
                    ) from exc
                out = block_sparse_sage2_attn_cuda(
                    q, k, v, mask_id=mask, scale=scale, smooth_k=True,
                    pvthreshd=50 if torch.version.hip else 1e6, attention_sink=False,
                    tensor_layout="HND",
                )
    elif backend == "sdpa":
        out = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=False)
    else:
        raise ValueError(f"unsupported H3 attention backend: {backend}")
    return out.transpose(1, 2).contiguous()
