"""Overlap SP8 QKV all-to-all with the second block-aligned projection.

Use torchrun with eight ranks in the same environment as op_sp8. The control
is a single packed transfer and direct HND decode. Test with the original
128x128 W8A8 QKV. The projection, normalization, RoPE and wire arithmetic
are unchanged. Only 128-token aligned boundaries are allowed.
"""
from functools import partial
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from turbodiffusion.h3 import parallel
from turbodiffusion.ops import bw1000 as bw
from turbodiffusion.ops.core import Int8Linear
from turbodiffusion.h3.ulysses_comm import _launch_packed
from .op_hnd import receive
from .x3_proj_post import install_hnd_post


@triton.jit
def _part(C, S, O, T: tl.constexpr, Start: tl.constexpr, Part: tl.constexpr,
          Valid: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr, R: tl.constexpr):
    peer, kind = tl.program_id(1), tl.program_id(2)
    head = tl.program_id(0) % 7
    tok = tl.program_id(0) // 7 * R + tl.arange(0, R)
    global_tok = peer * T + Start + tok
    slot = (kind * Part + tok) * 7 + head
    dest = (kind * 7 + head) * Valid + global_tok
    active = (tok < Part) & (global_tok < Valid)
    col = tl.arange(0, 128)
    code = tl.load(C + peer * CS + slot[:, None] * 128 + col[None, :],
                   active[:, None], 0).to(tl.float32)
    scale = tl.load(S + peer * SS + slot, active, 0.)
    tl.store(O + dest[:, None] * 128 + col[None, :], code * scale[:, None], active[:, None])


def _project(linear, x):
    m, k = x.shape
    if m >= 2048:
        return linear(x)
    # The tail is short. Keep 128^3 and eight waves, matching the full M launch.
    n = linear.int8_weight.shape[0]
    a, sa = bw.quant_cuda(x)
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    bw._block_gemm[(triton.cdiv(m, 128) * (n // 128),)](
        a, sa, linear.int8_weight, linear.scale, y, m, n, k, k // 128,
        128, 128, 128, 8, num_warps=8, num_stages=2, matrix_instr_nonkdim=16, kpack=2)
    return y


def _launch(attn, x, cos, sin, group):
    m = x.shape[0]
    q, k, v = (a.view(m, 56, 128) for a in _project(attn.qkv_proj, x).split(7168, dim=-1))
    q, k = attn._normalize_qk(q, k, cos, sin, True)
    return _launch_packed(q, k, v, group, 8, split=False, audit_pack=None)


def baseline(attn, x, cos, sin, valid, group):
    p = _launch(attn, x, cos, sin, group)
    return receive(p, valid, lambda _name, _ref, fn: fn())


def pipeline(attn, x, cos, sin, valid, group, first):
    t = x.shape[0]
    if not 0 < first < t or first % 128:
        raise ValueError("QKV split must fall between 128-row quantization blocks")
    # No wait on packet A until the B projection and wire launch are enqueued.
    # A's receive can then run while B is queued on the RCCL stream.
    p0 = _launch(attn, x[:first], cos[:first], sin[:first], group)
    p1 = _launch(attn, x[first:], cos[first:], sin[first:], group)
    y = torch.empty((3, 7, valid, 128), device=x.device, dtype=x.dtype)
    for offset, packet in ((0, p0), (first, p1)):
        for work in packet.works:
            work.wait()
        packet.sends = ()
        packet.done = True
        c, s = packet.receives
        m = packet.shape[0]
        _part[(triton.cdiv(m, 16)*7, 8, 3)](
            c, s, y, t, offset, m, valid, c.stride(0), s.stride(0), 16,
            num_warps=4, enable_fp_fusion=False)
    return tuple(a.transpose(0, 1) for a in y.unbind(0))


def _pre(attn, x, cos, sin, use_rope, valid, group, dispatch, *, splits):
    t = x.shape[0]
    if not (isinstance(attn.qkv_proj, Int8Linear) and attn.qkv_proj.bias is None
            and attn.qkv_proj.int8_weight.shape == (21504, 5376)
            and use_rope and cos is not None and sin is not None
            and cos.shape == sin.shape == (t, 96)):
        raise ValueError("Pipelining expects original TurboH3 W8A8 and fused QK RoPE")
    first = splits.get(t, 0)
    ref = lambda: baseline(attn, x, cos, sin, valid, group)
    if not first:
        return ref()
    return dispatch("pipe_qkv", ref, lambda: pipeline(attn, x, cos, sin, valid, group, first))


def install_hnd_pipe(stack, dispatch, *, first5=3840, first15=10880,
                     fuse_post=False, by_head=False, warps=4):
    """Use instead of install_hnd. first5 or first15 zero selects the full-M control."""
    return install_hnd_post(stack, dispatch, by_head=by_head, warps=warps, fuse_post=fuse_post,
                            pre=partial(_pre, splits={4848: first5, 13768: first15}))


@torch.no_grad()
def micro(repeat):
    import json
    from types import SimpleNamespace
    from statistics import median
    from rope_fusion import fused_qk
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(100 + rank)
    parallel.init_parallel(8, use_quant_comm=True, use_async_comm=True)
    group = parallel.get_parallel_state().group
    if dist.get_world_size() != 8:
        raise ValueError("Only SP8 supported")
    bf = dict(device="cuda", dtype=torch.bfloat16)
    with torch.device("cuda"):
        linear = Int8Linear(5376, 21504, bias=False).eval()
    linear.int8_weight.random_(-128, 128)
    linear.scale.uniform_(1e-5, 1e-3)
    attn = SimpleNamespace(qkv_proj=linear, q_norm=SimpleNamespace(weight=torch.randn(128, **bf), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.randn(128, **bf), eps=1e-6))
    attn._normalize_qk = lambda q, k, c, s, _use: fused_qk(attn, q, k, c, s)
    for d, t, valid, splits in [(5, 4848, 38772, [2432, 3072, 3584, 3840]),
                                (15, 13768, 110124, [6912, 9216, 10240, 10880])]:
        x = torch.randn(t, 5376, **bf)
        cos, sin = torch.randn(t, 96, **bf), torch.randn(t, 96, **bf)
        args = (attn, x, cos, sin, valid, group)
        funcs = {"control": partial(baseline, *args)}
        for split in splits:
            funcs[str(split)] = partial(pipeline, *args, split)
        ref = funcs["control"]()
        for label, fn in funcs.items():
            out = fn()
            bad = torch.stack([(a.view(torch.int16) != b.view(torch.int16)).sum()
                               for a, b in zip(ref, out)])
            dist.all_reduce(bad, group=group)
            if int(bad.sum()):
                raise ValueError(f"{d}s {label} QKV differences: {bad.tolist()}")
            fn()
        del ref, out
        dist.barrier(group=group, device_ids=[rank])
        torch.cuda.synchronize()
        events = {name: [] for name in funcs}
        names = list(funcs)
        for i in range(repeat):
            j = i % len(names)
            for name in names[j:] + names[:j]:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                funcs[name]()
                b.record()
                events[name].append((a, b))
        torch.cuda.synchronize()
        times = torch.tensor([[a.elapsed_time(b) for a, b in pairs] for pairs in events.values()],
                             device=x.device)
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
        if rank == 0:
            for label, samples in zip(names, times.tolist()):
                print(json.dumps(dict(duration=d, first=label, qkv_mismatches=0, repeats=repeat,
                                     median_ms=median(samples), samples_ms=samples)), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=21)
    micro(parser.parse_args().repeat)
