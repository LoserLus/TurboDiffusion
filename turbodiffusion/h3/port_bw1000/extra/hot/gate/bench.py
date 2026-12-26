"""ABBA with the same active gate and RMSNorm kernels as the SP8 resident path."""
import json
from statistics import median
import torch
import adaln_fusion
from extra.norm.op import call as norm2
from extra.hot.gate.op import call

@torch.no_grad()
def bench(m, rounds=15):
    def rand(*shape):return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
    x,h,w=rand(m,5376),rand(m,5376),rand(5376)
    _,_,g,b,a,_=rand(4,5376*6).chunk(6,-1)
    i=torch.arange(m,device=x.device,dtype=torch.int64)%4
    x[0]=0
    h[0]=0
    eps=1.e-6
    def ref():
        y=adaln_fusion._launch(x,g,h,i,gate=True)
        return (y,*norm2(y,w,a,b,i,eps,ver=1))
    def diff(y,z):
        return [int((u.view(torch.uint8)!=v.view(torch.uint8)).sum()) for u,v in zip(y,z)]
    baseline=ref()
    for ver in range(3):
        def candidate():return call(x,h,g,w,a,b,i,eps,ver)
        err=diff(baseline,candidate())
        if any(err):raise RuntimeError(f'{m} v{ver} residual, int8, fp32 differences {err}')
        for _ in range(5):ref();candidate()
        ev=[]
        for j in range(rounds):
            event=[]
            for f in ((ref,candidate,candidate,ref) if j%2==0 else (candidate,ref,ref,candidate)):
                start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(3):f()
                end.record()
                event.append((start,end))
            ev.append(event)
        torch.cuda.synchronize()
        pairs=[]
        for j,events in enumerate(ev):
            t=[s.elapsed_time(e)*1000/3 for s,e in events]
            sample=((t[0]+t[3])/2,(t[1]+t[2])/2)
            pairs.append(sample if j%2==0 else sample[::-1])
        old,new=map(median,zip(*pairs))
        print(json.dumps(dict(m=m,ver=ver,errors=err,base_us=old,gate_us=new,wins=sum(a>b for a,b in pairs),
                              n=rounds,saved_200_ms=(old-new)/5)),flush=True)
if __name__=='__main__':
    torch.manual_seed(7843)
    for m in [4848,9312,13768]:bench(m)
