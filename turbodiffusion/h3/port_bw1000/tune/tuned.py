"""Resident comparison for H3 SP8. All arms use the exact same N32 packed weights."""
import ctypes as C
import json
from pathlib import Path

import torch
import n32
from silu_tune.adapter import SwigluAB

folder=Path(__file__).parent
grid=C.CDLL(str(folder/'grid.so')).turbo_launch
grid.argtypes=[C.c_void_p]*5+[C.c_int]*9+[C.c_void_p]
grid.restype=C.c_int
table={tuple(map(int,key.split('x'))):tuple(v) for key,v in json.loads((folder/'table.json').read_text()).items()}
assert len(table)==23

class Resident(n32.ProjectionAB):
    def __init__(self,pipeline,stack):
        super().__init__(pipeline,stack)
        self.convert(True)
        self.silu=SwigluAB(pipeline.device,stack,{4848:0,9312:0,13768:0})
        from bias_tune.fused import BiasAB
        self.bias=BiasAB(self,stack)

    def select(self,enabled,verify=False):
        super().select(True,verify)
        self.enabled=enabled
        self.silu.select(enabled,verify)
        self.grid_calls=0
        if self.bias:self.bias.select(enabled,verify)

    def call(self,a,b,sa,sb,chunk=0):
        if not self.enabled:
            return super().call(a,b,sa,sb,chunk)
        m=a.shape[0]
        n,k=b.shape
        plan=table.get((m,n,k))
        if not plan or len(plan)==2 or b.data_ptr() not in self.weights:
            return super().call(a,b,sa,sb,chunk)
        if (chunk or a.shape!=(m,k) or not a.is_contiguous() or a.dtype!=torch.int8 or
            sa.dtype!=torch.float32 or sb.dtype!=torch.float32 or sa.numel()!=m or sb.numel()!=n or
            not sa.is_contiguous() or not sb.is_contiguous()):
            raise ValueError(f'Unexpected N32 shape {m,n,k,chunk}')
        y=torch.empty((m,n),device=a.device,dtype=torch.bfloat16)
        status=grid(a.data_ptr(),b.data_ptr(),sa.data_ptr(),sb.data_ptr(),y.data_ptr(),
                    m,n,k,*plan,torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError(f'grid {m,n,k,plan,status}')
        self.hist[f'{m}x{n}x{k}']+=1
        self.grid_calls+=1
        key=(b.data_ptr(),m)
        if self.verify and key not in self.comparisons:
            ref=self.orig(a,n32.unpack(b),sa,sb)
            self.comparisons[key]=(ref.view(torch.int16)!=y.view(torch.int16)).sum()
        return y

    def report(self,d):
        summary=super().report(d)
        summary['grid_calls']=self.grid_calls
        summary['silu']=self.silu.report(200 if self.enabled else 0)
        if self.bias:summary['bias']=self.bias.report()
        return summary
