"""Pack CDF selection from the existing stable sort and FP32 cumulative scores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _select_cdf(Cumulative, Order, GoodQ, GoodK, Ratios, Indices, Counts,
                H: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr, TILE: tl.constexpr,
                CAUSAL: tl.constexpr, SINK: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.arange(0, TILE)
    head_and_batch = row // NQ
    ratio = tl.load(Ratios + head_and_batch % H)
    cumulative = tl.load(Cumulative + row * NK + rank, rank < NK, other=float("inf"))
    limit = tl.maximum(tl.sum(((rank < NK) & (cumulative <= ratio)).to(tl.int32)), 1)
    block = tl.load(Order + row * NK + rank, rank < NK, other=NK).to(tl.int32)
    good_query = tl.load(GoodQ + row)
    good_key = tl.load(GoodK + head_and_batch * NK + block, rank < NK, other=False)
    keep = ((rank < limit) | ~good_query | ~good_key | (ratio >= 1.0)) & (rank < NK)
    if SINK:
        keep = keep | (block == 0)
    if CAUSAL:
        keep = keep & (block < 2 * (row % NQ + 1))
    count = tl.sum(keep.to(tl.int32))
    ordered = tl.sort(tl.where(keep, block, NK), descending=False)
    tl.store(Indices + row * NK + rank, ordered, rank < count)
    tl.store(Counts + row, count)


def pack_cdf(cumulative, order, coherent_q, coherent_k, ratios, causal, attention_sink):
    """Convert stable ranked blocks to the ascending indices used by online softmax."""
    _, heads, nq, nk = order.shape
    indices = torch.empty(order.shape, dtype=torch.int32, device=order.device)
    counts = torch.empty(order.shape[:-1], dtype=torch.int32, device=order.device)
    _select_cdf[(counts.numel(),)](
        cumulative, order, coherent_q, coherent_k, ratios, indices, counts,
        heads, nq, nk, triton.next_power_of_2(nk), causal, attention_sink,
        num_warps=1 if nk <= 256 else 4,
    )
    return indices, counts
