"""Check the installed baseline and all exact plans independently before use."""
import torch,statistics,json
import torch.nn.functional as F
from extra.dense.fa2805.adapter import call,matches
from functools import partial

def core(q,k,v):
    return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)

@torch.no_grad()
def qualify(device, rounds=18):
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.manual_seed(1171)
        args=dict(device=device,dtype=torch.bfloat16)
        diff={}
        for scale in (.25,3.,None,1.):
            q,k=[torch.randn(2,2805,32,64,**args).mul_(scale or 1.) for _ in range(2)]
            v=torch.randn(2,2805,32,3,64,**args)[...,2,:]
            if scale is None:
                q[1,2804,1,0]=float('nan')
                v[0,2752,0,3]=float('inf')
                k[0,2804,3,0]=-float('inf')
            if not matches(q,k,v):
                raise RuntimeError((torch.cuda.get_device_properties(device),q.stride(),k.stride(),v.stride(),q.dtype))
            if (matches(q[:1],k[:1],v[:1]) or matches(q,k,v.contiguous()) or
                matches(q,k,v,{'mask_mod':True}) or matches(q,k,v,{'cu_seqlens':True})):
                raise RuntimeError('Shape or mask guard failure')
            ref=core(q,k,v).nan_to_num(0.)
            for plan in range(4):
                out=call(q,k,v,plan)
                n=(out.view(torch.int16)!=ref.view(torch.int16)).sum().item()
                diff.setdefault(plan,[]).append(n)
        print('[differences]',diff,flush=True)
        clean=[i for i,vv in diff.items() if sum(vv)==0]
        if not clean:raise RuntimeError('No exact match to the installed FlashAttention. Keep the stock implementation.')
        funcs={'raw':lambda:core(q,k,v),'ref':lambda:core(q,k,v).nan_to_num(0.)}
        for plan in clean:funcs[plan]=partial(call,q,k,v,plan)
        tt={k0:[] for k0 in funcs}
        for f in funcs.values():
            for _ in range(4):f()
        torch.cuda.synchronize()
        tags=list(funcs)
        for r in range(rounds):
            tags=tags[1:]+tags[:1]
            for key in tags if r%2 else tags[::-1]:
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(3):funcs[key]()
                b.record()
                tt[key].append((a,b))
        torch.cuda.synchronize()
        med={tag:round(statistics.median(a.elapsed_time(b)*1000/3 for a,b in pairs),3) for tag,pairs in tt.items()}
        print('[microseconds]',med,flush=True)
        return dict(differences=diff,median_us=med,plan=min(clean,key=med.get))

if __name__=='__main__':
    torch.cuda.set_device(0)
    print(json.dumps(qualify(torch.device('cuda',0))),flush=True)
