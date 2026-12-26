"""SP8 output projection. One INT8/FP32 packet, BF16 rounding kept in registers.

Use install_hnd_post(stack, dispatch) in place of op_hnd.install_hnd for
blockwise DiT arms. Run this module directly in the resident environment to
verify and time the post-attention path with synthetic inputs. One process
measures local packing and unpacking. torchrun --nproc_per_node=8 also checks
the real all-to-all. No attention scores, masks or model weights are changed.
"""
from functools import wraps
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice
from turbodiffusion.h3.ulysses_pack import _amax_combine
from turbodiffusion.h3 import parallel
from turbodiffusion.ops import bw1000 as bw


@triton.jit
def _post_pack(X, C, S, T: tl.constexpr, V: tl.constexpr,
               TS: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
               BY_HEAD: tl.constexpr, R: tl.constexpr):
    peer = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    if BY_HEAD:
        h = row // T
        tok = row % T
    else:
        h = row % 7
        tok = row // 7
    t = peer * T + tok
    col = tl.arange(0, 128)
    active = row < T * 7
    valid = active & (t < V)
    ptr = X + (t * TS + h * HS)[:, None] + col[None, :]
    x = tl.load(ptr, valid[:, None], 0).to(tl.float32)
    # Match resident Inductor quantization, including all-zero padded heads.
    peak = tl.reduce(tl.abs(x), 1, _amax_combine)
    inv = tl.where(peak > 0., (1.0 / peak) * 127.0, 0.)
    q = libdevice.nearbyint(x * inv[:, None])
    q = tl.minimum(tl.maximum(q, -127.), 127.).to(tl.int8)
    tl.store(C + peer * CS + row[:, None] * 128 + col[None, :], q, active[:, None])
    tl.store(S + peer * SS + row, peak * (1.0 / 127.0), active)


@triton.jit
def _post_quant(C, S, Q, A, T: tl.constexpr, CS: tl.constexpr,
                SS: tl.constexpr, BY_HEAD: tl.constexpr):
    # One incoming head maps exactly to a 128-wide projection quantization tile.
    rb, head = tl.program_id(0), tl.program_id(1)
    peer, h = head // 7, head % 7
    col = tl.arange(0, 128)
    tok = rb * 128 + col
    if BY_HEAD:
        row = h * T + tok
    else:
        row = tok * 7 + h
    active = tok < T
    code = tl.load(C + peer * CS + row[:, None] * 128 + col[None, :],
                   active[:, None], 0).to(tl.float32)
    s = tl.load(S + peer * SS + row, active, 0.)
    # Do not cancel this BF16 round-trip. The baseline stores BF16 to HBM.
    x = (code * s[:, None]).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(tl.max(tl.max(tl.abs(x), 1), 0), 1.0e-8)
    q = libdevice.rint(x * tl.div_rn(127.0, peak)).to(tl.int8)
    offsets = (tok * 56 + head)[:, None] * 128 + col[None, :]
    tl.store(Q + offsets, q, active[:, None])
    tl.store(A + rb * 56 + head, peak / 127.0)


def _views(packet, t):
    cut = t * 7 * 128
    return packet[:, :cut].view(torch.int8), packet[:, cut:].view(torch.float32)


def pack(x, t, by_head=False, rows=32):
    if (x.ndim != 3 or x.shape[1:] != (7, 128) or x.dtype != torch.bfloat16
            or not x.is_cuda or x.stride(-1) != 1 or not 0 < x.shape[0] <= t * 8):
        raise ValueError("Expected BF16 SP8 output [valid,7,128]")
    packet = torch.empty((8, t * 7 * 132), dtype=torch.uint8, device=x.device)
    c, s = _views(packet, t)
    _post_pack[(triton.cdiv(t * 7, rows), 8)](
        x, c, s, t, x.shape[0], x.stride(0), x.stride(1), c.stride(0), s.stride(0),
        by_head, rows, num_warps=4, enable_fp_fusion=False)
    return packet


def unpack(packet, t, by_head=False, warps=4):
    if (packet.shape != (8, t * 7 * 132) or packet.dtype != torch.uint8
            or not packet.is_contiguous() or not packet.is_cuda):
        raise ValueError("Expected a peer-major SP8 output packet")
    c, s = _views(packet, t)
    grid = (triton.cdiv(t, 128), 56)
    q = torch.empty((t, 7168), dtype=torch.int8, device=packet.device)
    scale = torch.empty(grid, dtype=torch.float32, device=packet.device)
    _post_quant[grid](c, s, q, scale, t, c.stride(0), s.stride(0), by_head, num_warps=warps)
    return q, scale


def exchange(x, t, group, by_head=False, warps=4):
    send = pack(x, t, by_head)
    if group is None:  # Local-only microbenchmark.
        recv = send
    else:
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group, async_op=True).wait()
    return unpack(recv, t, by_head, warps)


def control(x, t, group):
    out = F.pad(x, (0, 0, 0, 0, 0, t * 8 - x.shape[0]))
    if group is None:
        q, s = parallel._quantize_groups(out.view(8, t, 7, 128))
        y = parallel._dequantize_groups(q, s, dtype=x.dtype)
        out = y.permute(1, 0, 2, 3).contiguous()
    else:
        out = parallel.ulysses_post_attn(out)
    return bw.quant_cuda(out.reshape(t, 7168))


def install_hnd_post(stack, dispatch, *, by_head=False, warps=4, pre=None, fuse_post=True):
    """Same interface as install_hnd. The audit compares GEMM codes and scales.

    All ranks must enable this path together. The audit runs both exchanges,
    so it belongs outside timed requests. The original GEMM itself is reused.
    """
    from unittest.mock import patch
    from turbodiffusion.h3.dit import model as dm
    from turbodiffusion.ops.core import Int8Linear
    from .op_hnd import receive
    from turbodiffusion.h3.ulysses_comm import _PendingPackedQKV
    cls = dm.MiniMaxH3Attention
    previous = cls.forward
    stats = {"calls": 0, "post_calls": 0, "pipe_calls": 0}

    @wraps(previous)
    def forward(self, x, *, cos, sin, use_rope=True, offload_handle=None, sequence_length=None):
        t = x.shape[0]
        state = dm.get_parallel_state()
        linear = self.out_proj
        if not (self.sequence_parallel and self.head_dim == 128 and self.num_heads == 56
                and self.attn_backend in ('sparge_attn_int8_fp16', 'spargeattn_gfx936') and offload_handle is None
                and isinstance(sequence_length, int) and 0 < sequence_length <= 8 * t
                and state.ulysses_degree == 8 and state.group is not None
                and state.use_async_comm and state.use_quant_comm
                and os.environ.get("H3_USE_NCCL_A2A", "1") != "0"
                and x.dtype == torch.bfloat16 and x.is_cuda
                and isinstance(linear, Int8Linear) and linear.bias is None
                and linear.int8_weight.shape == (5376, 7168)):
            return previous(self, x, cos=cos, sin=sin, use_rope=use_rope,
                            offload_handle=offload_handle, sequence_length=sequence_length)
        if pre is not None:
            q, k, v = pre(self, x, cos, sin, use_rope, sequence_length, state.group, dispatch)
            stats["calls"] += 1
            stats["pipe_calls"] += 1
        else:
            q, k, v = (a.view(t, self.num_heads, self.head_dim)
                       for a in self.qkv_proj(x).split(self.inner_dim, dim=-1))
            q, k = self._normalize_qk(q, k, cos, sin, use_rope)
            pending = dm.ulysses_pre_attn_launch(q, k, v)
            if isinstance(pending, _PendingPackedQKV):
                q, k, v = receive(pending, sequence_length, dispatch)
                stats["calls"] += 1
            else:
                q, k, v = (a[:sequence_length] for a in dm.ulysses_pre_attn_wait(pending))
            del pending
        out = dm.attention_fn(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            backend=self.attn_backend, sparge_attn_topk=self.sparge_attn_topk,
            sparge_attn_pre_sink_length=self.sparge_attn_pre_sink_length,
            sparge_attn_post_sink_length=self.sparge_attn_post_sink_length).squeeze(0)
        if not fuse_post:
            out = F.pad(out, (0, 0, 0, 0, 0, 8 * t - sequence_length))
            return linear(dm.ulysses_post_attn(out).reshape(t, self.inner_dim))
        codes, scales = dispatch("post_block_quant",
            lambda: control(out, t, state.group),
            lambda: exchange(out, t, state.group, by_head, warps))
        stats["post_calls"] += 1
        y = torch.empty((t, 5376), dtype=torch.bfloat16, device=x.device)
        bw.gemm_cuda(codes, scales, linear.int8_weight, linear.scale, y)
        return y

    stack.enter_context(patch.object(cls, "forward", forward))
    return stats


@torch.no_grad()
def micro(repeat):
    from statistics import median
    import json
    group = None
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        parallel.init_parallel(8, use_quant_comm=True, use_async_comm=True)
        group = parallel.get_parallel_state().group
        if dist.get_world_size() != 8:
            raise ValueError("Use exactly one or eight ranks")
    torch.manual_seed(2612 + rank)
    for duration, t, valid in [(5, 4848, 38772), (15, 13768, 110124)]:
        x = torch.randn((valid, 7, 128), dtype=torch.bfloat16, device="cuda")
        x[:129, 1] = 0
        x[127:130, 2] = torch.arange(128, device=x.device).bfloat16() / 128
        x[::137, 5, 17] = 0.5
        funcs = {"control": lambda: control(x, t, group)}
        for layout in (False, True):
            for w in (4, 8):
                key = ("head" if layout else "row") + str(w)
                funcs[key] = lambda h=layout, w=w: exchange(x, t, group, h, w)
        expected = funcs["control"]()
        for key, fn in funcs.items():
            got = fn()
            bad = torch.stack([(a.view(torch.uint8) != b.view(torch.uint8)).sum()
                               for a, b in zip(expected, got)])
            if group is not None:
                dist.all_reduce(bad, group=group)
            if int(bad.sum()):
                raise ValueError(f"{duration}s {key} code and scale byte mismatches: {bad.tolist()}")
            fn()
        if group is not None:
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
        if group is not None:
            dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
        for name, samples in zip(names, times.tolist()):
            if rank == 0:
                print(json.dumps(dict(duration=duration, ranks=8 if group is not None else 1,
                    mode=name, code_scale_mismatches=0, median_ms=median(samples),
                    repeats=repeat, samples_ms=samples)), flush=True)
    if group is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=21)
    micro(parser.parse_args().repeat)
