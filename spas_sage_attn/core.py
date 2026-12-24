"""Public entry points corresponding to SpargeAttn's core module."""

from .bw1000 import block_sparse_sage2_attn_cuda, spas_sage2_attn_meansim_topk_cuda


def spas_sage2_attn_meansim_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                                 scale=None, smooth_k=True, simthreshd1=0.6, cdfthreshd=0.98,
                                 pvthreshd=50, attention_sink=False, tensor_layout="HND",
                                 output_dtype=None, return_sparsity=False):
    """Perform mean-similarity selection with a cumulative probability threshold."""
    return spas_sage2_attn_meansim_topk_cuda(
        q, k, v, attn_mask, dropout_p, is_causal, scale, smooth_k, simthreshd1,
        cdfthreshd, None, pvthreshd, attention_sink, tensor_layout, output_dtype, return_sparsity,
    )


def spas_sage_attn_meansim_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                                scale=None, smooth_k=True, simthreshd1=0.6, cdfthreshd=0.98,
                                pvthreshd=50, attention_sink=False, tensor_layout="HND",
                                output_dtype=None, return_sparsity=False):
    """SageAttention v1 CDF entry point using the BW1000 floating-point backend."""
    return spas_sage2_attn_meansim_cuda(
        q, k, v, attn_mask, dropout_p, is_causal, scale, smooth_k, simthreshd1,
        cdfthreshd, pvthreshd, attention_sink, tensor_layout, output_dtype, return_sparsity,
    )


def spas_sage_attn_meansim_topk_cuda(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                                     scale=None, smooth_k=True, simthreshd1=-0.1, cdfthreshd=None,
                                     topk=0.5, pvthreshd=50, attention_sink=False, tensor_layout="HND",
                                     output_dtype=None, return_sparsity=False):
    """SageAttention v1 Top-k entry point using the BW1000 floating-point backend."""
    return spas_sage2_attn_meansim_topk_cuda(
        q, k, v, attn_mask, dropout_p, is_causal, scale, smooth_k, simthreshd1,
        cdfthreshd, topk, pvthreshd, attention_sink, tensor_layout, output_dtype, return_sparsity,
    )
