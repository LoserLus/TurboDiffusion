"""Scoped alternative to x3_fuse_pack.fused for the six H3 packet lengths."""
import ctypes as C
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import torch

ROOT=Path(__file__).resolve().parent
P,I,F=C.c_void_p,C.c_int,C.c_float
fn=C.CDLL(str(ROOT/'qpack.so')).h3_qpack
fn.argtypes=[P]*8+[I]*4+[F]*2+[I,P]
fn.restype=I
LENGTHS=(3840,1008,7424,1888,10880,2888)

def apply(attn,q,k,v,c,s,version):
    t=q.shape[0]
    wq,wk=attn.q_norm.weight,attn.k_norm.weight
    operands=(q,k,v,c,s,wq,wk)
    if (not q.is_cuda or t not in LENGTHS
        or any(x.dtype!=torch.bfloat16 or x.device!=q.device or x.stride(-1)!=1 or (x.data_ptr()&15) for x in operands)
        or any(x.shape!=(t,56,128) or x.stride()!=q.stride() or x.stride(1)!=128 for x in (q,k,v))
        or any(x.shape!=(t,96) for x in (c,s)) or any(x.shape!=(128,) for x in (wq,wk))
        or any(x.stride(0)%8 or x.stride(0)*t>=2**31 for x in (q,c,s))):
        raise ValueError('Expected aligned TurboH3 BF16 QKV views and 96-channel RoPE')
    out=torch.empty((8,t*21*132),device=q.device,dtype=torch.uint8)
    rc=fn(*(x.data_ptr() for x in operands),out.data_ptr(),t,q.stride(0),c.stride(0),s.stride(0),
          attn.q_norm.eps,attn.k_norm.eps,int(version),torch.cuda.current_stream(q.device).cuda_stream)
    if rc:raise RuntimeError(f'qpack HIP error {rc}')
    return out

def diff(output,ref):
    if (output.shape,output.dtype)!=(ref.shape,ref.dtype):raise RuntimeError('QKV packet shape changed')
    t=output.shape[1]//(21*132)
    part=t*21*128
    return torch.stack([(output[:,:part]!=ref[:,:part]).sum(),(output[:,part:]!=ref[:,part:]).sum()])

class Pack:
    def __init__(self,original,verify,plans):
        self.original=original
        self.verify=verify
        self.versions={}
        self.calls=0
        self.errors=[]
        self.plans=plans if plans is not None else json.loads((ROOT/'plan.json').read_text())

    def fused(self,attn,q,k,v,cos,sin,mode):
        t=q.shape[0]
        ver=self.plans.get(str(t),'triton')
        args=attn,q,k,v,cos,sin
        if mode!='all32' or t not in LENGTHS or ver=='triton':
            return self.original(*args,mode)
        out=apply(*args,ver)
        if self.verify:self.errors.append(diff(out,self.original(*args,mode)))
        self.calls+=1
        self.versions[str(t)]=ver
        return out

    def report(self,expected=400):
        errs=torch.stack(self.errors).sum(0).tolist() if self.errors else [0,0]
        if (any(errs) or len(self.errors)!=(self.calls if self.verify else 0)
                or (expected is not None and self.calls!=expected)):
            raise RuntimeError(f'QKV packet check failed: calls={self.calls}, diff={errs}, checked={len(self.errors)}')
        return dict(calls=self.calls,checked=len(self.errors),diff=errs,versions=self.versions)

@contextmanager
def qpack(verify=False,plans=None):
    import x3_fuse_pack
    pack=Pack(x3_fuse_pack.fused,verify,plans)
    with patch.object(x3_fuse_pack,'fused',pack.fused):
        yield pack
