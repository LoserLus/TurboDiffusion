"""Install inside extra.integration.operators(...,rms=True), before pipe_request."""
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch
import torch
from extra.norm.adapter import Inputs, FoldedInputs, ch, sw, pipe, dm, optimized
from .op import call

@contextmanager
def fused_gate(model,verify=False,ver=1):
    previous=optimized.configure
    if len(model.blocks)!=50:raise ValueError('Expected H3 50-layer model')
    checks=[]
    report={'calls':0,'checked':0,'mismatches':[0,0,0]}
    def configure(inner,active,mode,cfg):
        final=previous(inner,active,mode,cfg)
        owner=getattr(pipe._project,'__self__',None)
        if not (active is model and isinstance(owner,FoldedInputs) and owner.model is model):
            raise RuntimeError('Use fused_gate inside the existing RMSNorm operator context')
        def forward(block,x,*,adaln_input,combined_indices,cos,sin,adaln_params=None,
                    offload_handle=None,sequence_length=None):
            if adaln_params is None:adaln_params=block.adaln_proj(adaln_input)
            shift,scale,gate,shift_ff,scale_ff,gate_ff=adaln_params
            inp=Inputs(x,scale,shift,combined_indices,block.norm1)
            h=block.attn(inp,cos=cos,sin=sin,use_rope=True,offload_handle=offload_handle,
                         sequence_length=sequence_length)
            m=x.shape[0]
            n=block.norm2
            v=ver[m] if isinstance(ver,dict) else ver
            if v is None:
                return original(block,x,h,gate,scale_ff,shift_ff,gate_ff,combined_indices)
            y,q,s=call(x,h,gate,n.weight,scale_ff,shift_ff,combined_indices,n.eps,v)
            report['calls']+=1
            owner.calls['fc1']+=1
            key=f'fc1-{m}'
            owner.methods[key]='gate_rms_mod_int8'
            if owner.verify or verify:
                from extra.norm.op import call as reference
                ref=dm._gate(x,gate,h,combined_indices)
                qr,sr=reference(ref,n.weight,scale_ff,shift_ff,combined_indices,n.eps,ver=1)
                diffs=torch.stack([(ref.view(torch.int16)!=y.view(torch.int16)).sum(),
                                   (q!=qr).sum(),(s.view(torch.int32)!=sr.view(torch.int32)).sum()])
                checks.append(diffs)
                if owner.verify:owner.checks.append(diffs[1:])
            linear=block.mlp.fc1
            z=ch.lightop_gemm(q,linear.weight,s,linear.weight_scale,linear.chunk)[:m]
            return post(block,y,z,gate_ff,combined_indices)
        def original(block,x,h,gate,scale_ff,shift_ff,gate_ff,idx):
            y=dm._gate(x,gate,h,idx)
            z=owner.project(block.mlp.fc1,Inputs(y,scale_ff,shift_ff,idx,block.norm2))
            report['fallback']=report.get('fallback',0)+1
            return post(block,y,z,gate_ff,idx)
        def post(block,y,z,gate_ff,idx):
            codes,scales=sw.quant_swiglu(z)
            out=sw.project_quantized(block.mlp.fc2,codes,scales,y.shape[:-1])
            return dm._gate(y,gate_ff,out,idx)
        for block in model.blocks:
            inner.enter_context(patch.object(block,'forward',MethodType(forward,block)))
        return final
    with patch.object(optimized,'configure',configure):
        yield report
    report['checked']=len(checks)
    if checks:report['mismatches']=torch.stack(checks).sum(0).tolist()
    if (any(report['mismatches']) or report['calls']+report.get('fallback',0)!=200
            or (verify and report['checked']!=report['calls'])):raise RuntimeError(report)
