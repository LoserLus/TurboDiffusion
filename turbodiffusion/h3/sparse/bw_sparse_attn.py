"""BW1000 block-sparse BF16 attention for the 1 MP Ming diffusion profile."""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice

_ATEN_MEAN_BUILD = "3cee8bcd92d4dae495e5cc8a3082c0c6c558099b"


@triton.jit
def pooled_scores(Q, K, Scores, NQ: tl.constexpr, NK: tl.constexpr, DIM: tl.constexpr,
                  TQ: tl.constexpr = 16, TK: tl.constexpr = 32):
    """Small blocked matmul over pooled features."""
    q_block, k_block, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    q_rows = q_block * TQ + tl.arange(0, TQ)
    k_rows = k_block * TK + tl.arange(0, TK)
    feature = tl.arange(0, DIM)
    q = tl.load(Q + (head * NQ + q_rows[:, None]) * DIM + feature[None, :],
                q_rows[:, None] < NQ, other=0)
    k = tl.load(K + (head * NK + k_rows[None, :]) * DIM + feature[:, None],
                k_rows[None, :] < NK, other=0)
    score = tl.dot(q, k)
    tl.store(Scores + (head * NQ + q_rows[:, None]) * NK + k_rows[None, :], score,
             (q_rows[:, None] < NQ) & (k_rows[None, :] < NK))


@triton.jit
def _pool_for_topk(X, Center, Pool, B: tl.constexpr,
                   NB: tl.constexpr, LEN: tl.constexpr,
                   STRIDE_T: tl.constexpr, STRIDE_H: tl.constexpr, CENTER: tl.constexpr):
    block, head = tl.program_id(0), tl.program_id(1)
    tok = block * B + tl.arange(0, B)
    dim = tl.arange(0, 128)
    data = tl.load(X + head * STRIDE_H + tok[:, None] * STRIDE_T + dim[None, :],
                   tok[:, None] < LEN, other=0)
    _pool_loaded(data, Center, Pool, tok, dim, block, head, B, NB, LEN, CENTER)


@triton.jit
def _pool_loaded(data, Center, Pool, tok, dim, block, head,
                 B: tl.constexpr, NB: tl.constexpr, LEN: tl.constexpr, CENTER: tl.constexpr):
    if CENTER:
        center = tl.load(Center + head * 128 + dim).to(tl.float32)
        value = (data.to(tl.float32) - center[None, :]).to(data.dtype).to(tl.float32)
        value = tl.where(tok[:, None] < LEN, value, 0.)
    else:
        value = data.to(tl.float32)
    valid = tl.minimum(B, LEN - block * B)
    pooled = tl.sum(value, axis=0) / valid
    tl.store(Pool + (head * NB + block) * 128 + dim, pooled)


@triton.jit
def _round_int8(value, FAST: tl.constexpr):
    if FAST:
        # Round to nearest even with one FP32 add. This path is used by the
        # experiment on normalized finite operands in [-128, 128].
        rounded = tl.inline_asm_elementwise(
            "v_add_f32 $0, 0x4b400000, $1",
            constraints="=v,v", args=[value], dtype=tl.uint32, is_pure=True, pack=1,
        )
        return rounded & 255
    return libdevice.rint(value).to(tl.int32) & 255


@triton.jit
def _pool_quantize(X, Center, Pool, Packed, Scales, B: tl.constexpr, NB: tl.constexpr,
                   LEN: tl.constexpr, STRIDE_T: tl.constexpr, STRIDE_H: tl.constexpr,
                   CENTER: tl.constexpr, BITS: tl.constexpr, HEAD_FIRST: tl.constexpr = False,
                   BLOCK_OFFSET=0, SCALE_GROUPS: tl.constexpr = 2, SWIZZLE_KEY: tl.constexpr = False,
                   CLIP: tl.constexpr = 1.0, BLOCK_KEY_SCALE: tl.constexpr = False,
                   PAD_KEY: tl.constexpr = False, KV_RECORD: tl.constexpr = False,
                   FAST_ROUND: tl.constexpr = False):
    if HEAD_FIRST:
        head, block = tl.program_id(0), tl.program_id(1)
    else:
        block, head = tl.program_id(0), tl.program_id(1)
    block -= BLOCK_OFFSET
    tok = block * B + tl.arange(0, B)
    dim = tl.arange(0, 128)
    data = tl.load(X + head * STRIDE_H + tok[:, None] * STRIDE_T + dim[None, :],
                   tok[:, None] < LEN, other=0)
    if Pool is not None:
        _pool_loaded(data, Center, Pool, tok, dim, block, head, B, NB, LEN, CENTER)
    row = head * LEN + tok
    x = data.to(tl.float32)
    if BITS == 8:
        high = tl.max(tl.abs(x), 1)
        if BLOCK_KEY_SCALE:
            peak = tl.max(high, 0)
            inverse = tl.where(peak > 0, 127.0 / peak, 0.0)
            code = _round_int8(x * inverse, FAST_ROUND)
            tl.store(Scales + head * NB + block, peak * (1.0 / 127.0))
        else:
            scale = high * (1.0 / 127.0)
            inverse = tl.where(high > 0, 127.0 / high, 0.0)
            code = _round_int8(x * inverse[:, None], FAST_ROUND)
            tl.store(Scales + row, scale, tok < LEN)
        columns = dim[None, :]
        if SWIZZLE_KEY:
            columns = columns ^ ((tok[:, None] % 16) * 8)
        if KV_RECORD:
            tile_start = (head * NB + block) * 64 * (128 + 256)
            tl.store(Packed + tile_start + (tok[:, None] % 64) * 128 + columns, code)
        elif PAD_KEY:
            padded_row = head * NB * B + tok
            tl.store(Packed + padded_row[:, None] * 128 + columns, code)
        else:
            tl.store(Packed + row[:, None] * 128 + columns, code, tok[:, None] < LEN)
    else:
        grouped = tl.reshape(x, (B, SCALE_GROUPS, 128 // SCALE_GROUPS))
        high = tl.max(tl.abs(grouped), 2)
        if CLIP < 1.0:
            high = high * CLIP
        scale = high * (1.0 / 7.0)
        inverse = tl.where(high > 0, 7.0 / high, 0.0)
        rounded = libdevice.rint(grouped * inverse[:, :, None])
        if CLIP < 1.0:
            rounded = tl.maximum(-7.0, tl.minimum(7.0, rounded))
        code = rounded.to(tl.int32) & 15
        low, high_nibble = tl.split(tl.reshape(code, (B, 64, 2)))
        tl.store(Scales + row[:, None] * SCALE_GROUPS + tl.arange(0, SCALE_GROUPS)[None, :], scale,
                 tok[:, None] < LEN)
        tl.store(Packed + row[:, None] * 64 + tl.arange(0, 64)[None, :],
                 low | (high_nibble << 4), tok[:, None] < LEN)


@triton.jit
def _pack_v_block(V, Values, block, head, LEN: tl.constexpr, NB: tl.constexpr,
                  VT: tl.constexpr, VH: tl.constexpr, KV_RECORD: tl.constexpr = False,
                  BadV=None):
    row = tl.arange(0, 64)
    col = tl.arange(0, 128)
    token = block * 64 + row
    tile = tl.load(V + head * VH + token[:, None] * VT + col[None, :], token[:, None] < LEN, other=0)
    if BadV is not None:
        # Reject NaN/Inf and keep the FP16 path within the normal finite range.
        limit: tl.constexpr = 0x4700 if Values.dtype.element_ty == tl.float16 else 0x4780
        bad = ((tile.to(tl.uint16, bitcast=True) & 0x7fff) > limit).to(tl.int32)
        tl.store(BadV + head * NB + block, tl.max(tl.max(bad, 1), 0))
    # BF16 PV consumes four tokens from one 16-token fragment in each 64-bit operand.
    grouped = tl.reshape(tile, (4, 4, 4, 128))
    transposed = tl.permute(grouped, (0, 2, 3, 1))
    if KV_RECORD:
        dest = (head * NB + block) * 64 * (64 + 128) + 64 * 64 + row[:, None] * 128 + col[None, :]
    else:
        dest = ((head * NB + block) * 64 + row[:, None]) * 128 + col[None, :]
    tl.store(Values + dest, tl.reshape(transposed, (64, 128)))


@triton.jit
def _pool_quantize_and_pack_v(K, Center, Pool, Packed, Scales, V, Values, LEN: tl.constexpr,
                              NB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
                              VT: tl.constexpr, VH: tl.constexpr, BITS: tl.constexpr,
                              HEAD_FIRST: tl.constexpr = False, BLOCK_OFFSET=0, SCALE_GROUPS: tl.constexpr = 2,
                              SWIZZLE_KEY: tl.constexpr = False, CLIP: tl.constexpr = 1.0,
                              BLOCK_KEY_SCALE: tl.constexpr = False, PAD_KEY: tl.constexpr = False,
                              KV_RECORD: tl.constexpr = False, FAST_ROUND: tl.constexpr = False,
                              BadV=None):
    _pool_quantize(K, Center, Pool, Packed, Scales, 64, NB, LEN, KT, KH, True, BITS, HEAD_FIRST,
                   BLOCK_OFFSET, SCALE_GROUPS, SWIZZLE_KEY, CLIP, BLOCK_KEY_SCALE, PAD_KEY, KV_RECORD, FAST_ROUND)
    if HEAD_FIRST:
        head, block = tl.program_id(0), tl.program_id(1)
    else:
        block, head = tl.program_id(0), tl.program_id(1)
    _pack_v_block(V, Values, block - BLOCK_OFFSET, head, LEN, NB, VT, VH, KV_RECORD, BadV)



@triton.jit
def _sum_key_tile(X, Partial, LENGTH: tl.constexpr, TSTRIDE: tl.constexpr,
                  HSTRIDE: tl.constexpr, TILE: tl.constexpr, TILES: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    rows = tile * TILE + tl.arange(0, TILE)
    cols = tl.arange(0, 128)
    values = tl.load(X + head * HSTRIDE + rows[:, None] * TSTRIDE + cols[None, :],
                     rows[:, None] < LENGTH, other=0)
    total = tl.sum(values.to(tl.float32), 0)
    tl.store(Partial + (head * TILES + tile) * 128 + cols, total)


@triton.jit
def _mean_key(Partial, Mean, LENGTH: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    part = tl.load(Partial + (head * TILES + row[:, None]) * 128 + col[None, :],
                   row[:, None] < TILES, other=0)
    tl.store(Mean + head * 128 + col, tl.sum(part, 0) / LENGTH)


def _split_key_mean(k, tile=128, warps=4):
    _, length, heads, width = k.shape
    tiles = triton.cdiv(length, tile)
    partials = torch.empty((heads, tiles, width), dtype=torch.float32, device=k.device)
    means = torch.empty((1, heads, width), dtype=k.dtype, device=k.device)
    _sum_key_tile[(tiles, heads)](
        k, partials, length, k.stride(1), k.stride(2), tile, tiles, num_warps=warps,
    )
    _mean_key[(heads,)](partials, means, length, tiles, triton.next_power_of_2(tiles), num_warps=4)
    return means


@triton.jit
def _aten_mean_partials(K, Partial, LENGTH: tl.constexpr, HEADS: tl.constexpr,
                        KT: tl.constexpr, KH: tl.constexpr, HEAD_FIRST: tl.constexpr = False,
                        SHARD_OFFSET: tl.constexpr = 0):
    if HEAD_FIRST:
        head, shard = tl.program_id(0), tl.program_id(1)
    else:
        shard, head = tl.program_id(0), tl.program_id(1)
    shard -= SHARD_OFFSET
    cols = tl.arange(0, 128)
    start = shard * 2 + tl.arange(0, 2)
    p0 = tl.full((2, 128), 0, tl.float32)
    p1 = tl.full((2, 128), 0, tl.float32)
    p2 = tl.full((2, 128), 0, tl.float32)
    p3 = tl.full((2, 128), 0, tl.float32)
    # Match the installed ATen mean's 64-way split, two rows per CTA, and
    # four interleaved accumulators. Keep each FP32 addition in its original order.
    for step in range(tl.cdiv(LENGTH, 512)):
        row = start + step * 512
        base = K + head * KH + cols[None, :] + row[:, None] * KT
        p0 += tl.load(base, row[:, None] < LENGTH, other=0).to(tl.float32)
        p1 += tl.load(base + 128 * KT, row[:, None] + 128 < LENGTH, other=0).to(tl.float32)
        p2 += tl.load(base + 256 * KT, row[:, None] + 256 < LENGTH, other=0).to(tl.float32)
        p3 += tl.load(base + 384 * KT, row[:, None] + 384 < LENGTH, other=0).to(tl.float32)
    even, odd = tl.split(tl.trans(((p0 + p1) + p2) + p3))
    tl.store(Partial + (shard * HEADS + head) * 128 + cols, even + odd)


@triton.jit
def _aten_mean_combine(Partial, Mean, LENGTH: tl.constexpr, HEADS: tl.constexpr):
    head = tl.program_id(0)
    cols = tl.arange(0, 128)
    y = tl.arange(0, 2)
    acc = tl.full((2, 128), 0, tl.float32)
    for shard in range(32):
        row = shard * 2 + y
        acc += tl.load(Partial + (row[:, None] * HEADS + head) * 128 + cols[None, :])
    even, odd = tl.split(tl.trans(acc))
    tl.store(Mean + head * 128 + cols, (even + odd) * (1.0 / LENGTH))


def _can_match_aten_mean(k):
    return (torch.version.git_version == _ATEN_MEAN_BUILD and torch.version.hip == "7.2.26365"
            and getattr(torch.version, "__hcu_version__", None) == "2.13.0+das.opt1.dtk2610"
            and k.dtype == torch.bfloat16 and k.ndim == 4 and k.shape[0] == 1
            and 4096 <= k.shape[1] <= 5120 and k.shape[2:] == (30, 128)
            and k.stride(3) == 1 and k.stride(1) > 0 and k.stride(2) > 0
            and k.stride(1) % 4 == 0 and k.stride(2) % 4 == 0 and k.data_ptr() % 8 == 0
            and (k.shape[1] - 1) * k.stride(1) + 29 * k.stride(2) + 127 < 1 << 30
            and k.is_cuda and torch.cuda.get_device_properties(k.device).gcnArchName.startswith("gfx936"))


def _matched_key_mean(k):
    if not _can_match_aten_mean(k):
        return k.mean(1).contiguous()
    _, length, heads, width = k.shape
    partials = torch.empty((64, heads, width), dtype=torch.float32, device=k.device)
    mean = torch.empty((1, heads, width), dtype=k.dtype, device=k.device)
    _aten_mean_partials[(heads, 64)](
        k, partials, length, heads, k.stride(1), k.stride(2), True, num_warps=2,
    )
    _aten_mean_combine[(heads,)](partials, mean, length, heads, num_warps=2)
    return mean


@triton.jit
def _pack_offsets(Scores, Offsets, Counts, NQ: tl.constexpr, NK: tl.constexpr,
                    SLOTS: tl.constexpr, WIDTH: tl.constexpr,
                    TOPK: tl.constexpr, CAPTION: tl.constexpr, COMPACT: tl.constexpr = False,
                    BadV=None, Repair=None):
    row = tl.program_id(0)
    idx = tl.arange(0, WIDTH)
    key = idx < NK
    if CAPTION:
        # Image tokens occupy the first 4096 positions (64 KV blocks). Keep all caption
        # blocks, taking them out of the ranking budget. Text queries see all keys.
        key = key & (idx < 64)
        budget = TOPK - (NK - 64)
    else:
        budget = TOPK
    raw = tl.load(Scores + row * NK + idx, mask=key, other=-float("inf"))
    if COMPACT:
        logits = raw.to(tl.float32)
        if tl.sum((key & (logits != logits)).to(tl.int32), 0) == 0:
            bits = raw.to(tl.uint16, bitcast=True).to(tl.int32)
            bits = tl.where((bits & 32767) == 0, 0, bits)
            order = bits ^ tl.where(bits >= 32768, 65535, 32768)
            rank = tl.where(key, order * WIDTH + (WIDTH - 1 - idx), -1)
            sorted_rank = tl.sort(rank, descending=True)
            cutoff = tl.sum(tl.gather(sorted_rank, tl.full((1,), budget - 1, tl.int32), 0))
            pick = key & (rank >= cutoff)
        else:
            pick = _stable_float_selection(logits, key, idx, budget)
    else:
        pick = _stable_float_selection(raw.to(tl.float32), key, idx, budget)
    if CAPTION:
        pick = pick | ((idx < NK) & ((idx >= 64) | ((row % NQ) >= 32)))
    selected = pick.to(tl.int32)
    pos = tl.cumsum(selected)
    tl.store(Offsets + row * SLOTS + pos - 1, idx * 64, pick)
    tl.store(Counts + row, tl.sum(selected))
    if Repair is not None:
        selected_bad = tl.load(BadV + (row // NQ) * NK + idx, mask=pick, other=0)
        tl.store(Repair + row, tl.max(selected_bad, 0))


@triton.jit
def _stable_float_selection(logits, key, idx, budget: tl.constexpr):
    sorted_logits = tl.sort(logits, descending=True)
    cutoff = tl.max(tl.where(idx == budget - 1, sorted_logits, -float("inf")))
    above = logits > cutoff
    tied = (logits == cutoff).to(tl.int32)
    return key & (above | ((tied != 0) & (tl.cumsum(tied) <= budget - tl.sum(above.to(tl.int32)))))


def _pools(q, k, center, *, exact_center=False):
    b, n, h, d = q.shape
    nq, nk = triton.cdiv(n, 128), triton.cdiv(n, 64)
    qmean = torch.empty((b, h, nq, d), dtype=q.dtype, device=q.device)
    kmean = torch.empty((b, h, nk, d), dtype=k.dtype, device=k.device)
    # Precompute only the per-head key mean. Subtract and round per token inside the
    # pooling kernel to match Sparge's smoothed BF16 key used for mask selection.
    c = (_matched_key_mean(k) if exact_center else k.mean(1).contiguous()) if center else k
    for value, pooled, tile, nblocks, subtract in ((q,qmean,128,nq,False),
                                                  (k,kmean,64,nk,center)):
        _pool_for_topk[(nblocks,h)](
            value, c, pooled, tile, nblocks, n, value.stride(1), value.stride(2), subtract, num_warps=4)
    return qmean,kmean


def selection(q, k, topk, *, caption=False, center=True):
    qm, km = _pools(q, k, center)
    return _select_from_pools(qm, km, topk, caption)


def selection_and_quantize(q, k, topk, *, caption=False, bits, fast_center=False):
    """Generate the original block selection and packed QK using one load per input tile."""
    mask, qk, _ = _selection_and_quantize(q, k, None, topk, caption, bits, fast_center)
    return mask, qk


def selection_and_pack_qkv(q, k, v, topk, *, caption=False, bits, fast_center=False, single_scale=False,
                           swizzle_key=False, int4_clip=1.0, block_key_scale=False):
    """Also pack BF16 V for the independent HIP PV kernel in the K preparation dispatch."""
    if (not fast_center and bits in (4, 8) and _can_match_aten_mean(k)
            and q.shape == k.shape == v.shape and q.dtype == k.dtype == v.dtype
            and q.stride(3) == 1 and v.stride(3) == 1):
        if single_scale and bits != 4:
            raise ValueError("single_scale is an INT4 QK option")
        if block_key_scale and (bits != 8 or swizzle_key):
            raise ValueError("block_key_scale uses its own padded and swizzled INT8 K layout")
        if swizzle_key and (bits != 8 or k.shape[1] % 64):
            raise ValueError("swizzle_key expects INT8 QK with full KV blocks")
        if int4_clip != 1.0 and (not single_scale or not 0 < int4_clip <= 1):
            raise ValueError("int4_clip expects single-scale INT4 and a fraction in (0, 1]")
        return _prepare_head_first(q, k, v, topk, caption, bits, int4_groups=1 if single_scale else 2,
                                   swizzle_key=swizzle_key or block_key_scale, int4_clip=int4_clip,
                                   block_key_scale=block_key_scale, pad_key=block_key_scale)
    if single_scale or swizzle_key or int4_clip != 1.0 or block_key_scale:
        raise ValueError("this quantization option requires the optimized BW1000 preparation layout")
    return _selection_and_quantize(q, k, v, topk, caption, bits, fast_center)


@triton.jit
def _prepare_q_kv(Q, K, V, Center, Partial, QPool, KPool, QCode, KCode, QScale, KScale, PackedV,
                  N: tl.constexpr, H: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr,
                  QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
                  VT: tl.constexpr, VH: tl.constexpr, BITS: tl.constexpr, SCALE_GROUPS: tl.constexpr,
                  SWIZZLE_KEY: tl.constexpr, CLIP: tl.constexpr, PACK_VALUE: tl.constexpr,
                  BLOCK_KEY_SCALE: tl.constexpr, PAD_KEY: tl.constexpr, BadV=None):
    block = tl.program_id(1)
    if block < NQ:
        _pool_quantize(Q, Center, QPool, QCode, QScale, 128, NQ, N, QT, QH, False, BITS,
                       True, 0, SCALE_GROUPS, False, CLIP)
    else:
        if BITS == 4:
            _aten_mean_partials(K, Partial, N, H, KT, KH, True, NQ)
        elif PACK_VALUE:
            _pool_quantize_and_pack_v(K, Center, KPool, KCode, KScale, V, PackedV,
                                       N, NK, KT, KH, VT, VH, BITS, True, NQ, SCALE_GROUPS,
                                       SWIZZLE_KEY, CLIP, BLOCK_KEY_SCALE, PAD_KEY, BadV=BadV)
        else:
            _pool_quantize(K, Center, KPool, KCode, KScale, 64, NK, N, KT, KH, True, BITS,
                           True, NQ, SCALE_GROUPS, SWIZZLE_KEY, CLIP, BLOCK_KEY_SCALE, PAD_KEY)


def _prepare_head_first(q, k, v, topk, caption, bits, int4_groups=2, swizzle_key=False, int4_clip=1.0,
                        pack_value=True, block_key_scale=False, pad_key=False, repair=None, half_pv=False):
    _, n, h, width = q.shape
    nq, nk = triton.cdiv(n, 128), triton.cdiv(n, 64)
    center = torch.empty((1, h, width), dtype=q.dtype, device=q.device) if bits == 4 else _matched_key_mean(k)
    partials = torch.empty((64, h, width), dtype=torch.float32, device=q.device) if bits == 4 else None
    q_pool, k_pool = (torch.empty((1, h, blocks, width), dtype=q.dtype, device=q.device) for blocks in (nq, nk))
    q_code = torch.empty((h, n, width * bits // 8), dtype=torch.uint8, device=q.device)
    k_code = torch.empty((h, nk * 64 if pad_key else n, width * bits // 8), dtype=torch.uint8, device=q.device)
    groups = int4_groups if bits == 4 else 1
    q_scale = torch.empty((h, n, groups), dtype=torch.float32, device=q.device)
    k_scale = torch.empty((h, nk if block_key_scale else n, groups), dtype=torch.float32, device=q.device)
    value_dtype = torch.float16 if half_pv else v.dtype
    packed_v = torch.empty((h, nk * 64, width), dtype=value_dtype, device=v.device) if pack_value else v
    bad_v = torch.empty((h, nk), dtype=torch.int32, device=v.device) if repair is not None else None
    _prepare_q_kv[(h, nq + (64 if bits == 4 else nk))](
        q, k, v, center, partials, q_pool, k_pool, q_code, k_code, q_scale, k_scale, packed_v,
        n, h, nq, nk, q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
        bits, int4_groups, swizzle_key, int4_clip, pack_value, block_key_scale, pad_key, BadV=bad_v,
        num_warps=2 if bits == 4 else 4,
    )
    if bits == 4:
        _aten_mean_combine[(h,)](partials, center, n, h, num_warps=2)
        if pack_value:
            _pool_quantize_and_pack_v[(h, nk)](
                k, center, k_pool, k_code, k_scale, v, packed_v, n, nk, k.stride(1), k.stride(2),
                v.stride(1), v.stride(2), bits, True, 0, int4_groups, False, int4_clip, num_warps=4,
            )
        else:
            _pool_quantize[(h, nk)](
                k, center, k_pool, k_code, k_scale, 64, nk, n, k.stride(1), k.stride(2), True,
                bits, True, 0, int4_groups, False, int4_clip, num_warps=4,
            )
    mask = _select_from_pools(q_pool, k_pool, topk, caption, compact=True, bad_v=bad_v, repair=repair)
    return mask, (q_code, k_code, q_scale, k_scale), packed_v


def prepare_guarded_stationary(q, k, v, topk, *, caption=False, repair=None, half_pv=False):
    if (not _can_match_aten_mean(k) or q.shape != k.shape or v.shape != k.shape
            or q.dtype != k.dtype or v.dtype != k.dtype or q.stride(3) != 1 or v.stride(3) != 1):
        raise ValueError("guarded stationary attention expects the BW1000 block-scale INT8 layout")
    shape = (1, q.shape[2], triton.cdiv(q.shape[1], 128))
    if repair is None:
        repair = torch.empty(shape, dtype=torch.int32, device=q.device)
    elif repair.shape != shape or repair.dtype != torch.int32 or repair.device != q.device or not repair.is_contiguous():
        raise ValueError("invalid stationary repair buffer")
    packed = _prepare_head_first(q, k, v, topk, caption, 8, swizzle_key=True,
                                 block_key_scale=True, pad_key=True, repair=repair, half_pv=half_pv)
    return packed, repair


@triton.jit
def _repack_stationary_v(V, Values, Repair, LEN: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr,
                         QTILES: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr, K_PER_CTA: tl.constexpr):
    head, chunk = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, QTILES)
    flags = tl.load(Repair + head * NQ + rows, rows < NQ, other=0)
    if tl.max(flags, 0):
        begin = chunk * K_PER_CTA
        for block in range(begin, tl.minimum(begin + K_PER_CTA, NK)):
            _pack_v_block(V, Values, block, head, LEN, NK, VT, VH)


def stationary_repair_values(v, repair):
    _, length, heads, width = v.shape
    nk = triton.cdiv(length, 64)
    nq = repair.shape[-1]
    value = torch.empty((heads, nk * 64, width), dtype=v.dtype, device=v.device)
    blocks_per_cta = 8
    _repack_stationary_v[(heads, triton.cdiv(nk, blocks_per_cta))](
        v, value, repair, length, nq, nk, triton.next_power_of_2(nq), v.stride(1), v.stride(2), blocks_per_cta,
        num_warps=4,
    )
    return value


def _selection_and_quantize(q, k, v, topk, caption, bits, fast_center):
    _, length, heads, width = q.shape
    # This reduction uses a different FP32 summation order.
    if fast_center:
        center = _split_key_mean(k)
    elif v is not None:
        center = _matched_key_mean(k)
    else:
        center = k.mean(1).contiguous()
    key_warps = 2 if fast_center else 4
    packed_v = None
    if v is not None:
        packed_v = torch.empty((heads, triton.cdiv(length, 64) * 64, width), dtype=v.dtype, device=v.device)
    pools, packed, scales = [], [], []
    for x, tile, smooth in ((q, 128, False), (k, 64, True)):
        blocks = triton.cdiv(length, tile)
        pooled = torch.empty((1, heads, blocks, width), dtype=x.dtype, device=x.device)
        values = torch.empty((heads, length, width * bits // 8), dtype=torch.uint8, device=x.device)
        scale = torch.empty((heads, length, 1 if bits == 8 else 2), dtype=torch.float32, device=x.device)
        if smooth and packed_v is not None:
            _pool_quantize_and_pack_v[(blocks, heads)](
                x, center, pooled, values, scale, v, packed_v, length, blocks,
                x.stride(1), x.stride(2), v.stride(1), v.stride(2), bits, num_warps=key_warps,
            )
        else:
            _pool_quantize[(blocks, heads)](
                x, center, pooled, values, scale, tile, blocks, length, x.stride(1), x.stride(2), smooth, bits,
                num_warps=key_warps if smooth else 4,
            )
        pools.append(pooled)
        packed.append(values)
        scales.append(scale)
    return _select_from_pools(*pools, topk, caption), (*packed, *scales), packed_v


def _select_from_pools(qm, km, topk, caption, *, compact=False, bad_v=None, repair=None):
    q = qm
    b,h,nq,d = qm.shape
    nk = km.shape[-2]
    logits = torch.empty((b,h,nq,nk),dtype=q.dtype,device=q.device)
    tq, tk = (32, 16) if compact else (16, 32)
    pooled_scores[(triton.cdiv(nq,tq),triton.cdiv(nk,tk),h)](
        qm,km,logits,nq,nk,d,tq,tk,num_warps=4)
    n = max(nk - 64 + 1 if caption else 1, int(topk * nk))
    slots = nk if caption else n
    offsets = torch.empty((b,h,nq,slots),dtype=torch.int32,device=q.device)
    counts = torch.empty((b,h,nq),dtype=torch.int32,device=q.device)
    _pack_offsets[(counts.numel(),)](
        logits,offsets,counts,nq,nk,slots,triton.next_power_of_2(nk),n,caption,compact,bad_v,repair,num_warps=1)
    return offsets,counts


@triton.jit
def _attention(
    Q, K, V, Offsets, Counts, Out, Norm,
    LEN: tl.constexpr, HEADS: tl.constexpr, NROWS: tl.constexpr, SLOTS: tl.constexpr,
    QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VT: tl.constexpr, VH: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, PASSES: tl.constexpr, UNIFORM: tl.constexpr,
    HEAD_FIRST: tl.constexpr, SCALE: tl.constexpr,
):
    if HEAD_FIRST:
        head, tile = tl.program_id(0), tl.program_id(1)
    else:
        tile, head = tl.program_id(0), tl.program_id(1)
    part = tl.program_id(2)
    rows = tile * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    dim = tl.arange(0, 128)
    q = tl.load(Q + head * QH + rows[:, None] * QT + dim[None, :], rows[:, None] < LEN, other=0)
    plan_row = head * NROWS + tile // (128 // M)
    offsets = Offsets + plan_row * SLOTS
    if UNIFORM:
        count = SLOTS
    else:
        count = tl.load(Counts + plan_row)
    block_group: tl.constexpr = N // 64
    FULL_KEYS: tl.constexpr = (LEN % 64 == 0) and (N == 64 or (UNIFORM and SLOTS % block_group == 0))
    part_size = tl.cdiv(tl.cdiv(count, block_group), PASSES)
    begin = part * part_size
    end = tl.minimum(begin + part_size, tl.cdiv(count, block_group))

    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.zeros((M,), tl.float32)
    accumulator = tl.zeros((M, 128), tl.float32)
    for group in range(begin, end):
        first = group * block_group
        left = tl.load(offsets + first)
        if N == 64:
            keys = left + cols
            valid = keys < LEN
        else:
            right = tl.load(offsets + first + 1, first + 1 < count, other=LEN)
            keys = tl.where(cols < 64, left, right) + cols % 64
            valid = keys < LEN
        k_ptr = K + head * KH + dim[:, None] + keys[None, :] * KT
        v_ptr = V + head * VH + keys[:, None] * VT + dim[None, :]
        if FULL_KEYS:
            k, v = tl.load(k_ptr), tl.load(v_ptr)
            scores = tl.dot(q, k) * SCALE
        else:
            k, v = tl.load(k_ptr, valid[None, :], other=0), tl.load(v_ptr, valid[:, None], other=0)
            scores = tl.where(valid[None, :], tl.dot(q, k) * SCALE, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        weight = tl.exp2(maximum - next_max)
        p = tl.exp2(scores - next_max[:, None])
        denom = denom * weight + tl.sum(p, axis=1)
        accumulator = tl.dot(p.to(v.dtype), v, accumulator * weight[:, None])
        maximum = next_max

    result = accumulator / tl.where(denom > 0, denom, 1.)[:, None]
    if PASSES == 1:
        dst = (rows[:, None] * HEADS + head) * 128 + dim[None, :]
    else:
        plane = part * HEADS + head
        dst = (plane * LEN + rows[:, None]) * 128 + dim[None, :]
        tl.store(Norm + plane * LEN + rows, maximum + tl.log2(denom), rows < LEN)
    tl.store(Out + dst, result, rows[:, None] < LEN)


@triton.jit
def _merge(Partial, Norm, Out, LEN: tl.constexpr, HEADS: tl.constexpr,
           PASSES: tl.constexpr, M: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    rows = tile * M + tl.arange(0, M)
    dim = tl.arange(0, 128)
    total = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 128), tl.float32)
    high = tl.full((M,), -float("inf"), tl.float32)
    for i in tl.static_range(PASSES):
        lse = tl.load(Norm + (i * HEADS + head) * LEN + rows, rows < LEN, other=-float("inf"))
        high = tl.maximum(high, lse)
    safe_high = tl.where(high == -float("inf"), 0., high)
    for i in tl.static_range(PASSES):
        index = (i * HEADS + head) * LEN + rows
        lse = tl.load(Norm + index, rows < LEN, other=-float("inf"))
        weight = tl.exp2(lse - safe_high)
        p = tl.load(Partial + index[:, None] * 128 + dim[None, :], rows[:, None] < LEN, other=0)
        acc += p * weight[:, None]
        total += weight
    dst = (rows[:, None] * HEADS + head) * 128 + dim[None, :]
    tl.store(Out + dst, acc / tl.where(total > 0, total, 1.)[:, None], rows[:, None] < LEN)


def forward(q, k, v, offsets, counts, *, uniform=True, config=(128, 64, 1, 4, 16, 1, False, 1)):
    """Apply 128×64 absolute block offsets to batch-one BF16 NHD Q/K/V.

    Use the indices produced by selection for the same sequence. Pass
    uniform=False for caption mode, which has different counts per row.
    The default launch geometry was selected on BW1000; config lets the
    microbenchmark compare tile layouts and split counts.
    """
    m, n, passes, warps, matrix, pack, head_first, stages, *occupancy = config
    _, length, heads, width = q.shape
    tiles = triton.cdiv(length, m)
    grid = (heads, tiles, passes) if head_first else (tiles, heads, passes)
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    if passes == 1:
        tmp = norm = output
    else:
        tmp = torch.empty((passes, heads, length, width), device=q.device, dtype=torch.float32)
        norm = torch.empty((passes, heads, length), device=q.device, dtype=torch.float32)
    _attention[grid](
        q, k, v, offsets, counts, tmp, norm,
        length, heads, offsets.shape[-2], offsets.shape[-1],
        q.stride(1), q.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
        m, n, passes, uniform, head_first, (width ** -0.5) * 1.4426950408889634,
        num_warps=warps, num_stages=stages, matrix_instr_nonkdim=matrix, kpack=pack,
        waves_per_eu=occupancy[0] if occupancy else 0,
    )
    if passes > 1:
        _merge[(triton.cdiv(length, 32), heads)](tmp, norm, output, length, heads, passes, 32, num_warps=4)
    return output
