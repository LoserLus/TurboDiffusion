"""DiT attention AdaLN directly to LightOp per-token INT8, preserving each BF16 round."""
from types import MethodType
from unittest.mock import patch
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from turbodiffusion.h3.dit import adaln_fusion
from turbodiffusion.h3.dit import channel_int8 as ch
from turbodiffusion.h3.dit import model as dm
from . import x3_proj_pipe as pipe

@triton.jit
def _mod_quant(X,A,B,I,Q,S,M:tl.constexpr,D:tl.constexpr,K:tl.constexpr,
               SX:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr,SI:tl.constexpr):
    r=tl.program_id(0)
    c=tl.arange(0,8192)
    keep=(r<M)&(c<K)
    j=tl.load(I+r*SI,r<M,0).to(tl.int32)
    good=(j>=0)&(j<D)
    tl.device_assert((r>=M)|good,"Invalid projection modulation index")
    x=tl.load(X+r*SX+c,keep,0.).to(tl.float32)
    a=tl.load(A+j*SA+c,keep&good,0.).to(tl.float32)
    b=tl.load(B+j*SB+c,keep&good,0.).to(tl.float32)
    factor=(1.+a).to(tl.bfloat16).to(tl.float32)
    product=(x*factor).to(tl.bfloat16).to(tl.float32)
    v=(product+b).to(tl.bfloat16).to(tl.float32)
    peak=tl.maximum(tl.max(tl.abs(v)),1.e-8)
    codes=libdevice.rint(v*tl.div_rn(127.,peak)).to(tl.int8)
    tl.store(Q+r*K+c,codes,c<K)
    tl.store(S+r,peak/127.)

class Inputs:
    """Defer modulation to each QKV slice. MLP input follows the original path."""
    def __init__(self,x,a,b,i):
        self.x,self.a,self.b,self.i=x,a,b,i
        self.shape,self.dtype,self.device,self.is_cuda=x.shape,x.dtype,x.device,x.is_cuda
    def __getitem__(self,key):
        return Inputs(self.x[key],self.a,self.b,self.i[key])

def quant(mod,align):
    x,a,b,i=mod.x,mod.a,mod.b,mod.i
    m,k=x.shape
    if k!=5376 or not adaln_fusion._supported(x,a,b,i,gate=False):
        raise ValueError('Unexpected AdaLN layout or training mode')
    n=triton.cdiv(m,align)*align
    q=torch.empty((n,k),device=x.device,dtype=torch.int8)
    scale=torch.empty((n,1),device=x.device,dtype=torch.float32)
    _mod_quant[(n,)](x,a,b,i,q,scale,m,a.shape[0],k,x.stride(0),a.stride(0),
                     b.stride(0),i.stride(0),num_warps=4,enable_fp_fusion=False)
    return q,scale

def forward(self,x,*,adaln_input,combined_indices,cos,sin,adaln_params=None,
            offload_handle=None,sequence_length=None):
    if adaln_params is None:adaln_params=self.adaln_proj(adaln_input)
    shift,scale,gate,shift_ff,scale_ff,gate_ff=adaln_params
    inp=Inputs(self.norm1(x),scale,shift,combined_indices)
    h=self.attn(inp,cos=cos,sin=sin,use_rope=True,offload_handle=offload_handle,
                sequence_length=sequence_length)
    x=dm._gate(x,gate,h,combined_indices)
    hidden=dm._modulate(self.norm2(x),shift_ff,scale_ff,combined_indices)
    return dm._gate(x,gate_ff,self.mlp(hidden),combined_indices)

def install(stack,model,align,checks):
    def project(linear,mod):
        m=mod.shape[0]
        a,s=quant(mod,align)
        if checks is not None:
            ref=dm._modulate(mod.x,mod.b,mod.a,mod.i)
            qa,qs=ch.quantize(ref)
            diffs=[(a[:m]!=qa).sum(),(s[:m].view(torch.int32)!=qs.view(torch.int32)).sum()]
        y=ch.lightop_gemm(a,linear.weight,s,linear.weight_scale,linear.chunk)[:m]
        if checks is not None:
            original=ch.lightop_gemm(qa,linear.weight,qs,linear.weight_scale,linear.chunk)
            diffs.append((original.view(torch.int16)!=y.view(torch.int16)).sum())
            checks.append(torch.stack(diffs))
        return y
    stack.enter_context(patch.object(pipe,'_project',project))
    for layer in model.blocks:
        if not isinstance(layer,dm.MiniMaxH3DiTBlock):raise TypeError(type(layer))
        stack.enter_context(patch.object(layer,'forward',MethodType(forward,layer)))
