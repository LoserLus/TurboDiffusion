"""HIP Triton kernels for 128×64 logical blocks."""

import triton
import triton.language as tl


@triton.jit
def pack_mask(Mask, Indices, Counts, NK: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    keep = tl.load(Mask + row * NK + col, col < NK, other=0) != 0
    count = keep.to(tl.int32)
    position = tl.cumsum(count)
    tl.store(Indices + row * NK + position - 1, col, mask=keep)
    tl.store(Counts + row, tl.sum(count))


@triton.jit
def pooled_cosine(
    X, Pool, Coherent, Threshold, Center, stride_b, stride_h, stride_t, stride_d,
    seq, H: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr, NB: tl.constexpr,
    CENTER_K: tl.constexpr, RETURN_COSINE: tl.constexpr,
):
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tok = block * BLOCK + tl.arange(0, BLOCK)
    dim = tl.arange(0, DIM)
    ptr = X + batch * stride_b + head * stride_h
    live = tok[:, None] < seq
    values = tl.load(ptr + tok[:, None] * stride_t + dim[None, :] * stride_d, live, other=0)
    x = values.to(tl.float32)
    if CENTER_K:
        center = tl.load(Center + (batch * H + head) * DIM + dim).to(tl.float32)
        # The unfused subtraction stored its result in the original input dtype.
        x = (x - center[None, :]).to(values.dtype).to(tl.float32)
        x = tl.where(live, x, 0.0)
    count = tl.minimum(BLOCK, seq - block * BLOCK)
    mean = tl.sum(x, axis=0) / count
    norm_sq = tl.sum(x * x, axis=1)
    normalized = x * tl.rsqrt(tl.where(norm_sq > 0, norm_sq, 1.0))[:, None]
    # mean(cosine(x_i, x_j)) equals the squared norm of the mean unit vector.
    unit_mean = tl.sum(normalized, axis=0) / count
    coherence = tl.sum(unit_mean * unit_mean, axis=0)
    row = (batch * H + head) * NB + block
    tl.store(Pool + row * DIM + dim, mean)
    if RETURN_COSINE:
        tl.store(Coherent + row, coherence)
    else:
        tl.store(Coherent + row, coherence > tl.load(Threshold + head))


@triton.jit
def sparse_forward(
    Q, K, V, O, Indices, Counts,
    qb, qh, qt, qd, kb, kh, kt, kd, vb, vh, vt, vd,
    n_q, n_k, log2_scale, PV, threshold,
    H: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr, DIM: tl.constexpr,
    TM: tl.constexpr, CAUSAL: tl.constexpr, DENSE: tl.constexpr,
    USE_PV: tl.constexpr, PER_HEAD_PV: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = tile * TM + tl.arange(0, TM)
    cols = tl.arange(0, 64)
    dim = tl.arange(0, DIM)
    q_ptr = Q + batch * qb + head * qh
    kv_head = head // KV_GROUP
    k_ptr = K + batch * kb + kv_head * kh
    v_ptr = V + batch * vb + kv_head * vh
    q = tl.load(q_ptr + rows[:, None] * qt + dim[None, :] * qd,
                rows[:, None] < n_q, other=0)

    mask_row = (batch * H + head) * NQ + tile // (128 // TM)
    if DENSE:
        if CAUSAL:
            blocks = tl.minimum(NK, tl.cdiv((tile + 1) * TM, 64))
        else:
            blocks = NK
    else:
        blocks = tl.load(Counts + mask_row)

    if PER_HEAD_PV:
        threshold = tl.load(PV + head)

    # Guard the softmax update so causal rows with no allowed key return zero.
    maximum = tl.full((TM,), -float("inf"), tl.float32)
    total = tl.zeros((TM,), tl.float32)
    result = tl.zeros((TM, DIM), tl.float32)
    for idx in range(blocks):
        if DENSE:
            selected = idx
        else:
            selected = tl.load(Indices + mask_row * NK + idx)
        tok = selected * 64 + cols
        k = tl.load(k_ptr + dim[:, None] * kd + tok[None, :] * kt,
                    tok[None, :] < n_k, other=0)
        valid = tok[None, :] < n_k
        if CAUSAL:
            valid = valid & (tok[None, :] <= rows[:, None])
        score = tl.where(valid, tl.dot(q, k) * log2_scale, -float("inf"))
        local_max = tl.max(score, 1)
        run_pv = True
        if USE_PV:
            # Omit a block only if every valid query row is below its running
            # maximum by at least the threshold (in base-2 softmax units).
            # The first eligible block for each row always contributes.
            worth = ((local_max > -float("inf")) &
                     ((maximum == -float("inf")) | (local_max > maximum - threshold)))
            run_pv = (threshold >= 50) | (tl.max((worth & (rows < n_q)).to(tl.int32), 0) != 0)
        if run_pv:
            new_max = tl.maximum(maximum, local_max)
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            prob = tl.exp2(score - safe_max[:, None])
            old_weight = tl.exp2(maximum - safe_max)
            total = total * old_weight + tl.sum(prob, 1)
            value = tl.load(v_ptr + tok[:, None] * vt + dim[None, :] * vd,
                            tok[:, None] < n_k, other=0)
            result = tl.dot(prob.to(value.dtype), value, result * old_weight[:, None])
            maximum = new_max

    result = result / tl.where(total > 0, total, 1.0)[:, None]
    out = O + (((batch * H + head) * n_q + rows[:, None]) * DIM + dim[None, :])
    tl.store(out, result, rows[:, None] < n_q)


@triton.jit
def pooled_scores(Q, K, Scores, NQ: tl.constexpr, NK: tl.constexpr, DIM: tl.constexpr,
                  H: tl.constexpr, KV_HEADS: tl.constexpr):
    """Small blocked matmul over pooled features."""
    q_block, k_block, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    q_rows = q_block * 16 + tl.arange(0, 16)
    k_rows = k_block * 32 + tl.arange(0, 32)
    feature = tl.arange(0, DIM)
    q = tl.load(Q + (head * NQ + q_rows[:, None]) * DIM + feature[None, :],
                q_rows[:, None] < NQ, other=0)
    if H == KV_HEADS:
        kv_head = head
    else:
        kv_head = (head // H) * KV_HEADS + (head % H) // (H // KV_HEADS)
    k = tl.load(K + (kv_head * NK + k_rows[None, :]) * DIM + feature[:, None],
                k_rows[None, :] < NK, other=0)
    score = tl.dot(q, k)
    tl.store(Scores + (head * NQ + q_rows[:, None]) * NK + k_rows[None, :], score,
             (q_rows[:, None] < NQ) & (k_rows[None, :] < NK))


@triton.jit
def select_topk(Scores, GoodQ, GoodK, Ratios, Indices, Counts, ratio,
                H: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr, TILE: tl.constexpr,
                CAUSAL: tl.constexpr, SINK: tl.constexpr, PER_HEAD: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, TILE)
    eligible = k < NK
    if CAUSAL:
        eligible = eligible & (k < (row % NQ + 1) * 2)
    good_q = tl.load(GoodQ + row)
    good_k = tl.load(GoodK + (row // NQ) * NK + k, k < NK, other=False)
    logits = tl.load(Scores + row * NK + k, mask=eligible & good_k, other=-float("inf")).to(tl.float32)

    if PER_HEAD:
        ratio = tl.load(Ratios + (row // NQ) % H)
    limit = tl.minimum(tl.maximum((ratio * NK).to(tl.int32), 1), NK)
    sorted_logits = tl.sort(logits, descending=True)
    cutoff = tl.max(tl.where(k == limit - 1, sorted_logits, -float("inf")))
    above = logits > cutoff
    tied = (logits == cutoff).to(tl.int32)
    # Tie break by lower block id, matching stable descending sorting on the reference path.
    selected = above | ((tied != 0) & (tl.cumsum(tied) <= limit - tl.sum(above.to(tl.int32))))
    keep = eligible & (selected | ~good_q | ~good_k)
    if SINK:
        keep = keep | (k == 0)
    count = keep.to(tl.int32)
    position = tl.cumsum(count)
    tl.store(Indices + row * NK + position - 1, k, mask=keep)
    tl.store(Counts + row, tl.sum(count))
