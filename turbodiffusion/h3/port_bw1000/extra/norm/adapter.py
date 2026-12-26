"""Request-local producer fusion for the DiT's N32 projection inputs."""
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
import channel_int8 as ch
import optimized
import qb_mod
import swiglu_fusion as sw
import x3_proj_pipe as pipe
from turbodiffusion.h3.dit import model as dm

from extra.norm.op import call

class Inputs(qb_mod.Inputs):
    def __init__(self,x,a,b,i,norm):
        super().__init__(x,a,b,i)
        self.norm=norm
    def __getitem__(self,item):
        return Inputs(self.x[item],self.a,self.b,self.i[item],self.norm)

class FoldedInputs:
    def __init__(self,model,duration,verify,plans):
        if duration not in (5,10,15) or len(model.blocks)!=50:
            raise ValueError('Expected 50 SP8 blocks and one of the three measured durations')
        self.model=model
        self.duration=duration
        self.verify=verify
        self.calls={'qkv':0,'fc1':0}
        self.checks=[]
        self.methods={}
        self.plans=plans
    def project(self,linear,mod):
        m=mod.shape[0]
        kind='qkv' if linear.weight.shape[0]==21504 else 'fc1'
        align=128 if kind=='qkv' and self.duration==5 else 1
        name=kind+'-'+str(m)
        n=mod.norm
        x=mod.x
        if n.normalized_shape!=(5376,) or not isinstance(n,torch.nn.RMSNorm) or n.eps is None:
            raise ValueError('Expected TurboH3 RMSNorm')
        q,s=call(x,n.weight,mod.a,mod.b,mod.i,n.eps,align=align,ver=1)
        self.methods[name]='rms_mod_int8'
        self.calls[kind]+=1
        if self.verify:
            from overlap.quant.hip import apply
            old=qb_mod.Inputs(n(x),mod.a,mod.b,mod.i)
            version,exact=map(int,self.plans[name].split(':'))
            ref,scale=apply(old,align,version,exact)
            if ref.shape!=q.shape or scale.shape!=s.shape: raise ValueError('Projection shape drift')
            self.checks.append(torch.stack([(q!=ref).sum(),(s.view(torch.int32)!=scale.view(torch.int32)).sum()]))
        return ch.lightop_gemm(q,linear.weight,s,linear.weight_scale,linear.chunk)[:m]

    def install(self,stack):
        outer=self
        previous=optimized.configure
        def forward(block,x,*,adaln_input,combined_indices,cos,sin,adaln_params=None,
                    offload_handle=None,sequence_length=None):
            if adaln_params is None:adaln_params=block.adaln_proj(adaln_input)
            shift,scale,gate,shift_ff,scale_ff,gate_ff=adaln_params
            inp=Inputs(x,scale,shift,combined_indices,block.norm1)
            h=block.attn(inp,cos=cos,sin=sin,use_rope=True,offload_handle=offload_handle,
                         sequence_length=sequence_length)
            x=dm._gate(x,gate,h,combined_indices)
            hidden=Inputs(x,scale_ff,shift_ff,combined_indices,block.norm2)
            codes,scales=sw.quant_swiglu(outer.project(block.mlp.fc1,hidden))
            out=sw.project_quantized(block.mlp.fc2,codes,scales,x.shape[:-1])
            return dm._gate(x,gate_ff,out,combined_indices)
        def configure(inner,model,mode,cfg):
            final=previous(inner,model,mode,cfg)
            if model is not outer.model or mode!=('row' if outer.duration==5 else 'both'):
                raise ValueError('Unknown projection path')
            inner.enter_context(patch.object(pipe,'_project',outer.project))
            for block in model.blocks:
                inner.enter_context(patch.object(block,'forward',MethodType(forward,block)))
            return final
        def already_installed(inner,model,align,checks):
            if not (model is outer.model and outer.duration==5 and align==128 and checks is None):
                raise ValueError('Unexpected qb_mod.install override')
        stack.enter_context(patch.object(optimized,'configure',configure))
        stack.enter_context(patch.object(qb_mod,'install',already_installed))

    def report(self):
        if self.calls!={'qkv':400,'fc1':200} or len(self.checks)!=(600 if self.verify else 0):
            raise RuntimeError(f'Input-fusion coverage error: {self.calls}, checks={len(self.checks)}')
        diff=torch.stack(self.checks).sum(dim=0).tolist() if self.checks else [0,0]
        if any(diff): raise RuntimeError(f'Input-fusion code/scale differences: {diff}')
        return dict(calls=self.calls,checked=len(self.checks),mismatch=diff,methods=self.methods)

@contextmanager
def folded_inputs(model,duration,verify=False,plans=None):
    """Wrap optimized_request, after the resident packed N32 projections are enabled."""
    from overlap.quant.adapter import load_plans
    active=FoldedInputs(model,duration,verify,load_plans() if plans is None else plans)
    with ExitStack() as stack:
        active.install(stack)
        yield active
