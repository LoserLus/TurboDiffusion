"""RMSNorm and RoPE directly into the TurboH3 SP8 packet.

Single rank checks packet bytes and times normalization plus packing. With
eight ranks, also measure the full overlapped QKV projection and receives.
The patch is scoped to x3_proj_pipe._launch and reads its _project at call time
so x3_shape.install_shapes may be active. No changes to the Ulysses wire ABI.
"""
import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import x3_proj_pipe as pipe
from turbodiffusion.h3.ulysses_comm import _PendingPackedQKV, _typed_views, _exchange_qkv
from turbodiffusion.h3.ulysses_pack import _amax_combine, _ulysses_pack_qkv, pack_qkv


@triton.jit
def _fuse(Q, K, V, C, S, WQ, WK, Codes, Scales,
          T: tl.constexpr, TS: tl.constexpr, CT: tl.constexpr, ST: tl.constexpr,
          EPSQ: tl.constexpr, EPSK: tl.constexpr,
          CS: tl.constexpr, SS: tl.constexpr,
          PEER: tl.constexpr, ALL: tl.constexpr, R: tl.constexpr):
    kind = tl.program_id(2)
    rows = tl.program_id(0) * R + tl.arange(0, R)
    if PEER:
        peer = tl.program_id(1)
        token = rows // 7
        head = peer * 7 + rows % 7
        src_row = token * TS + head * 128
        dst_row = rows
    else:
        token = rows // 56
        head = rows % 56
        src_row = token * TS + head * 128
        peer = head // 7
        dst_row = token * 7 + head % 7
    live = token < T
    lanes = tl.arange(0, 128)
    if kind == 2:
        data = tl.load(V + src_row[:, None] + lanes[None, :], live[:, None], 0).to(tl.float32)
    else:
        if kind == 0:
            inp, weight, eps = Q, WQ, EPSQ
        else:
            inp, weight, eps = K, WK, EPSK
        partner = tl.where(lanes < 48, lanes + 48, lanes - 48)
        base = src_row[:, None]
        values = tl.load(inp + base + lanes[None, :], live[:, None], 0).to(tl.float32)
        rotated = tl.load(inp + base + partner[None, :], live[:, None], 0).to(tl.float32)
        # Same four-element sequential sum and descending XOR tree as rope_fusion.
        pairs = tl.reshape(values, (R, 32, 2, 2))
        x02, x13 = tl.split(pairs)
        x0, x2 = tl.split(x02)
        x1, x3 = tl.split(x13)
        lane_sum = ((x0 * x0 + x1 * x1) + x2 * x2) + x3 * x3
        grouped = tl.broadcast_to(tl.arange(0, 32)[None, :], (R, 32))
        for stage in tl.static_range(0, 5):
            lane_sum += tl.gather(lane_sum, grouped ^ (16 >> stage), axis=1)
        total = tl.gather(lane_sum, tl.full((R, 1), 0, tl.int32), axis=1)
        mean = tl.sum(total, 1) * (1.0 / 128)
        inv_rms = tl.rsqrt(mean + eps)[:, None]
        w = tl.load(weight + lanes).to(tl.float32)
        wr = tl.load(weight + partner).to(tl.float32)
        values = ((values * inv_rms) * w[None, :]).to(tl.bfloat16).to(tl.float32)
        rotated = ((rotated * inv_rms) * wr[None, :]).to(tl.bfloat16).to(tl.float32)
        rot_mask = live[:, None] & (lanes[None, :] < 96)
        cos = tl.load(C + token[:, None] * CT + lanes[None, :], rot_mask, 0).to(tl.float32)
        sin = tl.load(S + token[:, None] * ST + lanes[None, :], rot_mask, 0).to(tl.float32)
        rotated = tl.where(lanes[None, :] < 48, -rotated, rotated)
        left = (values * cos).to(tl.bfloat16).to(tl.float32)
        right = (rotated * sin).to(tl.bfloat16).to(tl.float32)
        # The separate RoPE kernel stores this sum to a BF16 tensor.
        result = tl.where(lanes[None, :] < 96, left + right, values)
        data = result.to(tl.bfloat16).to(tl.float32)
    peak = tl.reduce(tl.abs(data), 1, _amax_combine)
    inv = tl.where(peak > 0.0, (1.0 / peak) * 127.0, 0.0)
    rounded = libdevice.nearbyint(data * inv[:, None])
    code = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    packet_row = kind * (T * 7) + dst_row
    dst = peer * CS + packet_row * 128
    tl.store(Codes + dst[:, None] + lanes[None, :], code, live[:, None])
    tl.store(Scales + peer * SS + packet_row, peak * (1.0 / 127.0), live)


# Layout, attach V in the same launch, rows, waves. Independent V uses the
# original V-only pack operation by offsetting the output to the third region.
MODES = {"token16": (False, False, 16, 4), "peer16": (True, False, 16, 4),
         "all16": (False, True, 16, 4), "all8": (False, True, 8, 4),
         "all32": (False, True, 32, 4), "peerall": (True, True, 16, 4)}


def _new_packet(q):
    return torch.empty((8, q.shape[0] * 7 * 3 * 132), dtype=torch.uint8, device=q.device)


def reference(attn, q, k, v, cos, sin):
    q, k = attn._normalize_qk(q, k, cos, sin, True)
    packet = _new_packet(q)
    codes, scales = _typed_views((packet,), q.shape[0] * 21 * 128)
    pack_qkv(q, k, v, codes, scales, 8)
    return packet


def fused(attn, q, k, v, cos, sin, mode):
    t = q.shape[0]
    wq, wk = attn.q_norm.weight, attn.k_norm.weight
    if (t < 1 or q.shape != (t, 56, 128) or not q.is_cuda
            or any(z.shape != q.shape or z.stride() != q.stride() for z in (k, v))
            or q.stride(1) != 128 or cos.shape != (t, 96) or sin.shape != cos.shape
            or wq.shape != (128,) or wk.shape != (128,)
            or any(z.device != q.device or z.dtype != torch.bfloat16 or z.stride(-1) != 1
                   for z in (q, k, v, cos, sin, wq, wk))):
        raise ValueError("Expected SP8 TurboH3 BF16 QKV views, RMSNorm weights and partial RoPE")
    peer, include_v, rows, waves = MODES[mode]
    packet = _new_packet(q)
    codes, scales = _typed_views((packet,), t * 21 * 128)
    grid = (triton.cdiv(t * (7 if peer else 56), rows), 8 if peer else 1, 3 if include_v else 2)
    _fuse[grid](q, k, v, cos, sin, wq, wk, codes, scales, t, q.stride(0), cos.stride(0),
                sin.stride(0), attn.q_norm.eps, attn.k_norm.eps, codes.stride(0), scales.stride(0),
                peer, include_v, rows, num_warps=waves, enable_fp_fusion=False)
    if not include_v:
        vr = t * 7
        _ulysses_pack_qkv[(triton.cdiv(vr, 32), 8, 1)](
            v, v, v, codes[:, 2 * vr * 128:], scales[:, 2 * vr:], vr, 7, 128,
            *v.stride()[:2], *v.stride()[:2], *v.stride()[:2], codes.stride(0),
            scales.stride(0), 32, 128, num_warps=4, enable_fp_fusion=False)
    return packet


def install_fused_pack(stack, dispatch, mode="token16"):
    """Use with install_hnd_pipe. Disjoint control path keeps its unsplit packet."""
    previous = pipe._launch
    stats = {"calls": 0, "mode": mode}

    def launch(attn, x, cos, sin, group):
        t = x.shape[0]
        # The uncut reference used by Guard in pipe._pre must remain independent.
        if False:
            return previous(attn, x, cos, sin, group)
        qkv = pipe._project(attn.qkv_proj, x)
        q, k, v = (a.view(t, 56, 128) for a in qkv.split(7168, dim=-1))
        args = (attn, q, k, v, cos, sin)
        send = dispatch("fused_pack", lambda: reference(*args), lambda: fused(*args, mode))
        recv = torch.empty_like(send)
        works = _exchange_qkv((send,), (recv,), group)
        stats["calls"] += 1
        return _PendingPackedQKV((send,), _typed_views((recv,), t * 21 * 128), works, (t, 7, 128))

    stack.enter_context(patch.object(pipe, "_launch", launch))
    return stats


def choose(_key, _original, new):
    return new()


def _compare(a, b, group=None):
    bad = torch.stack([(u.view(torch.uint8) != v.view(torch.uint8)).sum() for u, v in zip(a, b)])
    if group is not None:
        dist.all_reduce(bad, group=group)
    return bad.tolist()


@torch.no_grad()
def main(args):
    from x3_shape import CASES, timings, emit, install_shapes
    from rope_fusion import fused_qk
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.manual_seed(100 + rank)
    group = None
    if world == 8:
        from turbodiffusion.h3 import parallel
        parallel.init_parallel(8, use_quant_comm=True, use_async_comm=True)
        group = parallel.get_parallel_state().group
        with torch.device("cuda"):
            linear = pipe.Int8Linear(5376, 21504, bias=False).eval()
        linear.int8_weight.random_(-128, 128)
        linear.scale.uniform_(1e-5, 1e-3)
    elif world != 1:
        raise ValueError("Use 1 or 8 ranks")
    bf = dict(device="cuda", dtype=torch.bfloat16)
    attn = SimpleNamespace(q_norm=SimpleNamespace(weight=torch.randn(128, **bf), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.randn(128, **bf), eps=1e-6))
    attn._normalize_qk = lambda q, k, c, s, _: fused_qk(attn, q, k, c, s)
    for d, t, valid, first, _ in CASES:
        for m in (first, t - first):
            qkv = torch.randn((m, 21504), **bf)
            qkv[0] = 0
            qkv[-1] = torch.arange(21504, device="cuda").remainder(127) / 128
            q, k, v = (a.view(m, 56, 128) for a in qkv.split(7168, -1))
            cos, sin = torch.randn(m, 96, **bf), torch.randn(m, 96, **bf)
            payload = (attn, q, k, v, cos, sin)
            funcs = {"original": partial(reference, *payload)}
            expected = funcs["original"]()
            for mode in args.modes:
                fn = partial(fused, *payload, mode)
                actual = fn()
                bad = _compare(_typed_views((expected,), m*21*128), _typed_views((actual,), m*21*128), group)
                if any(bad):
                    emit(m=m, mode=mode, mismatch_bytes=bad)
                    if group is None:continue
                    raise ValueError(f"Packet code and scale byte differences for {mode}: {bad}")
                funcs[mode] = fn
            if group is None:
                times = timings(funcs, args.repeat)
                for key, rows in times.items():
                    emit(m=m, mode=key, code_scale_mismatches=0, median_ms=median(rows), samples_ms=rows)
            del payload, funcs, expected, actual, fn, qkv, q, k, v
        if group is None:
            continue
        attn.qkv_proj = linear
        x = torch.randn(t, 5376, **bf)
        c, s = torch.randn(t, 96, **bf), torch.randn(t, 96, **bf)
        data = (attn, x, c, s, valid, group)
        ref = pipe.baseline(*data)
        with ExitStack() as outer:
            install_shapes(outer, args.plans)

            def candidate(mode):
                with ExitStack() as stack:
                    counters = install_fused_pack(stack, choose, mode)
                    result = pipe.pipeline(*data, first)
                    if counters["calls"] != 2:
                        raise RuntimeError("Fused packet path was not used on both parts")
                    return result

            funcs = {"unfused": partial(pipe.pipeline, *data, first)}
            funcs.update({mode: partial(candidate, mode) for mode in args.modes})
            for mode, fn in funcs.items():
                got = fn()
                bad = _compare(ref, got, group)
                if any(bad):
                    raise ValueError(f"Received QKV byte differences for {mode}: {bad}")
            del ref, got
            times = timings(funcs, args.repeat, group)
            for key, rows in times.items():
                emit(duration=d, mode=key, first=first, plans=args.plans, qkv_mismatches=0,
                     median_ms=median(rows), saved_200_ms=200*(median(times["unfused"])-median(rows)),
                     samples_ms=rows)
    if group is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", type=int, default=15)
    p.add_argument("--plans", type=json.loads, default={})
    p.add_argument("--modes", nargs="+", choices=tuple(MODES), default=list(MODES))
    a = p.parse_args()
    if a.repeat<1:
        p.error("--repeat must be positive")
    main(a)
