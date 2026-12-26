"""Fused SP8 dequantization, unpadding and THD -> HND for TurboH3, scoped to the hot path."""
from functools import wraps
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from turbodiffusion.h3 import ulysses_comm as comm
from turbodiffusion.h3.ulysses_pack import _check_packet
from turbodiffusion.h3.dit import model as dm

@triton.jit
def _direct(codes,scales,out,Tokens:tl.constexpr,Valid:tl.constexpr,Heads:tl.constexpr,
            CodeStride:tl.constexpr,ScaleStride:tl.constexpr,T:tl.constexpr,ByHead:tl.constexpr):
    peer=tl.program_id(1)
    kind=tl.program_id(2)
    p=tl.program_id(0)
    if ByHead:
        head=p%Heads
        tok=(p//Heads)*T+tl.arange(0,T)
        row=tok*Heads+head
        idx=(kind*Heads+head)*Valid+peer*Tokens+tok
    else:
        row=p*T+tl.arange(0,T)
        head=row%Heads
        tok=row//Heads
        idx=(kind*Heads+head)*Valid+peer*Tokens+tok
    live=(tok<Tokens)&(peer*Tokens+tok<Valid)
    slot=kind*Tokens*Heads+row
    col=tl.arange(0,128)
    x=tl.load(codes+peer*CodeStride+slot[:,None]*128+col[None,:],live[:,None],0).to(tl.float32)
    s=tl.load(scales+peer*ScaleStride+slot,live,0.)
    tl.store(out+idx[:,None]*128+col[None,:],x*s[:,None],live[:,None])


def receive(packet, valid, dispatch):
    """Consume packed work once on the current stream, preserving RCCL ordering."""
    if packet.done:
        raise RuntimeError('Packed Ulysses Q/K/V already awaited')
    for work in packet.works:
        work.wait()
    packet.done = True
    packet.sends = ()
    codes, scales = packet.receives
    t, h, d = packet.shape
    sp = codes.shape[0]
    _check_packet(codes, scales, sp, t*h, d)
    if sp != 8 or d != 128 or not 0 < valid <= t*sp:
        raise ValueError('Incorrect direct unpack shape')

    def direct():
        out = torch.empty((3,h,valid,d), device=codes.device, dtype=torch.bfloat16)
        _direct[(triton.cdiv(t,16)*h,sp,3)](
            codes,scales,out,t,valid,h,codes.stride(0),scales.stride(0),16,True,
            num_warps=4,enable_fp_fusion=False)
        return tuple(out.unbind(0))

    def original():
        return tuple(x[:valid].transpose(0,1).contiguous()
                     for x in comm.unpack_qkv(codes,scales,t,h,d))

    hnd = dispatch('unpack_hnd', original, direct)
    # attention_fn transposes each of these THD views back to HND at no cost.
    return tuple(x.transpose(0,1) for x in hnd)


def install_hnd(stack, dispatch):
    cls = dm.MiniMaxH3Attention
    previous = cls.forward
    stats = {'calls': 0}

    @wraps(previous)
    def forward(self, x, *, cos, sin, use_rope=True, offload_handle=None, sequence_length=None):
        t = x.shape[0]
        if not (self.sequence_parallel and self.head_dim == 128 and self.num_heads == 56
                and self.attn_backend in ('sparge_attn_int8_fp16', 'spargeattn_gfx936') and offload_handle is None
                and isinstance(sequence_length, int) and 0 < sequence_length <= 8*t
                and dm.get_parallel_state().ulysses_degree == 8
                and dm.get_parallel_state().use_async_comm):
            return previous(self,x,cos=cos,sin=sin,use_rope=use_rope,
                            offload_handle=offload_handle,sequence_length=sequence_length)
        q, k, v = (a.view(t, self.num_heads, self.head_dim)
                   for a in self.qkv_proj(x).split(self.inner_dim, dim=-1))
        q, k = self._normalize_qk(q,k,cos,sin,use_rope)
        pending = dm.ulysses_pre_attn_launch(q,k,v)
        if isinstance(pending, comm._PendingPackedQKV):
            q,k,v = receive(pending,sequence_length,dispatch)
            stats['calls'] += 1
        else:
            q,k,v = (a[:sequence_length] for a in dm.ulysses_pre_attn_wait(pending))
        del pending
        out = dm.attention_fn(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                backend=self.attn_backend, sparge_attn_topk=self.sparge_attn_topk,
                sparge_attn_pre_sink_length=self.sparge_attn_pre_sink_length,
                sparge_attn_post_sink_length=self.sparge_attn_post_sink_length).squeeze(0)
        out = F.pad(out, (0,0,0,0,0,t*8-sequence_length))
        return self.out_proj(dm.ulysses_post_attn(out).reshape(t, self.inner_dim))

    stack.enter_context(patch.object(cls,'forward',forward))
    return stats
