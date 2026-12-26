import torch
from extra.hot.radix import stable_mask
torch.manual_seed(231224)
def ref(s,k):
    return torch.zeros_like(s,dtype=torch.int8).scatter_(-1,torch.topk(s,k,dim=-1,sorted=False).indices,1)
for n in (1164,1721):
    k=n//2
    shape=(1,7,(n+1)//2,n)
    a=torch.randn(shape,device='cuda',dtype=torch.bfloat16)
    for j in range(4):
        s=(a,a.sign(),a*0,a.round_())[j] if j>2 else (a,a.sign(),a*0)[j]
        s[0,0,0]=1
        s[0,0,1]=0
        s[0,0,1,::2]=-0.
        s[0,0,2,3:6]=torch.nan
        s[0,0,3,::3]=torch.inf
        s[0,0,4,::5]=-torch.inf
        b=ref(s,k)
        print(n,j,'matches',[(w, int((b!=stable_mask(s,k,w)).sum())) for w in (1,2,4)],'self',int((b!=ref(s,k)).sum()),flush=True)
    for w in (0,1,2,4):
        f=(lambda: stable_mask(a,k,w)) if w else (lambda: ref(a,k))
        for i in range(3):f()
        start,end=[torch.cuda.Event(enable_timing=True) for i in range(2)]
        start.record()
        for i in range(50):f()
        end.record();end.synchronize()
        print('timing',n,w,start.elapsed_time(end)*20,'us')
