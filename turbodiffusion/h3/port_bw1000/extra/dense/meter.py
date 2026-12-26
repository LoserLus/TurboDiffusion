"""Warm-up only. Paired device times on the same Q/K/V and exact BF16 validation."""
import torch,statistics
import torch.nn.functional as F

class Pairs:
    def __init__(self):
        self.events=[]
        self.core=[]
        self.errors=[]
    def compare(self,original,fast,q,k,v):
        a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        rev=bool(len(self.events)%2)
        first,second=(fast,original) if rev else (original,fast)
        a.record()
        x=first()
        b.record()
        y=second()
        c.record()
        if x.shape!=y.shape or x.dtype!=y.dtype or x.stride()!=y.stride():
            raise ValueError((x.shape,x.dtype,x.stride(),y.shape,y.dtype,y.stride()))
        self.events.append((a,b,c,rev))
        self.errors.append((x.view(torch.int16)!=y.view(torch.int16)).sum())
        if len(self.events)%4==0:
            lo,hi=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            lo.record()
            F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
            hi.record()
            self.core.append((lo,hi))
        return x if rev else y
    def report(self):
        if not self.events:return dict(checked=0,differences=0)
        diff=torch.stack(self.errors).sum().item()
        torch.cuda.synchronize()
        out={'ref':[],'fast':[]}
        for a,b,c,rev in self.events:
            left,right=('fast','ref') if rev else ('ref','fast')
            out[left].append(a.elapsed_time(b)*1000)
            out[right].append(b.elapsed_time(c)*1000)
        if self.core:out['raw']=[a.elapsed_time(b)*1000 for a,b in self.core]
        return dict(checked=len(self.events),differences=diff,**{
            k:dict(n=len(v),ms=sum(v)/1000,us=statistics.mean(v),p50_us=statistics.median(v),
                   p95_us=sorted(v)[int(.95*len(v))]) for k,v in out.items()})
