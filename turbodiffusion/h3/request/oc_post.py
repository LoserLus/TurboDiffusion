"""SP8 attention output to per-token W8A8 inputs for the O projection.

Only the receive side is specialized. The packet format and quantization
on the wire are exactly those of x3_proj_post.pack.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from turbodiffusion.h3.dit.channel_int8 import quantize
from turbodiffusion.h3 import parallel
from .x3_proj_post import _views, pack


@triton.jit
def _post_channel(C, S, Q, A, T: tl.constexpr, CS: tl.constexpr,
                  SS: tl.constexpr, BY_HEAD: tl.constexpr):
    tok = tl.program_id(0)
    # Eight slots per sender keep the indexing a shift and a mask. The
    # eighth slot is virtual and is never read from or written to memory.
    slot = tl.arange(0, 64)
    peer, h = slot // 8, slot % 8
    active = h < 7
    if BY_HEAD:
        row = h * T + tok
    else:
        row = tok * 7 + h
    col = tl.arange(0, 128)
    s = tl.load(S + peer * SS + row, active, 0.)
    code = tl.load(C + (peer * CS + row * 128)[:, None] + col[None, :],
                   active[:, None], 0)

    # pack uses symmetric absmax per head, so each nonzero head has a
    # +/-127 code at its largest element. Rounding to BF16 is monotonic.
    # Reduce 56 scales instead of 7168 dequantized values, retaining the
    # BF16 store/load rounding both at the peak and for each activation.
    peak = (tl.max(s, 0) * 127.).to(tl.bfloat16).to(tl.float32)
    peak = tl.maximum(peak, 1.0e-8)
    x = (code.to(tl.float32) * s[:, None]).to(tl.bfloat16).to(tl.float32)
    q = libdevice.rint(x * tl.div_rn(127.0, peak)).to(tl.int8)
    head = peer * 7 + h
    dst = (tok * 56 + head)[:, None] * 128 + col[None, :]
    tl.store(Q + dst, q, active[:, None])
    tl.store(A + tok, peak / 127.0)


def unpack(packet, t, by_head=False, warps=4):
    """Consume packets from pack() only. Arbitrary INT8/scales lack its absmax invariant."""
    if (packet.shape != (8, t * 7 * 132) or packet.dtype != torch.uint8
            or not packet.is_contiguous() or not packet.is_cuda):
        raise ValueError("Expected a peer-major SP8 output packet")
    c, s = _views(packet, t)
    q = torch.empty((t, 7168), dtype=torch.int8, device=packet.device)
    scale = torch.empty((t, 1), dtype=torch.float32, device=packet.device)
    _post_channel[(t,)](c, s, q, scale, t, c.stride(0), s.stride(0), by_head,
                        num_warps=warps)
    return q, scale


def exchange(x, t, group, by_head=False, warps=4):
    """Pack, exchange and directly produce channel_int8 GEMM inputs."""
    send = pack(x, t, by_head)
    if group is None:
        recv = send
    else:
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group, async_op=True).wait()
    return unpack(recv, t, by_head, warps)


def control(x, t, group):
    """Unfused BF16 reference for a fixed input on one or eight ranks."""
    out = F.pad(x, (0, 0, 0, 0, 0, t * 8 - x.shape[0]))
    if group is None:
        q, s = parallel._quantize_groups(out.view(8, t, 7, 128))
        y = parallel._dequantize_groups(q, s, dtype=x.dtype)
        out = y.permute(1, 0, 2, 3).contiguous()
    else:
        out = parallel.ulysses_post_attn(out)
    return quantize(out.reshape(t, 7168))
