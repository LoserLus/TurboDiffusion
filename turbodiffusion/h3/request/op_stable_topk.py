"""Microbenchmark only. Deterministic tie policy changes masks and is not enabled for generation."""
import json
from statistics import median

import torch
import triton
import triton.language as tl


@triton.jit
def _stable_mask(S,Out,N:tl.constexpr,KEEP:tl.constexpr,PAD:tl.constexpr):
    row=tl.program_id(0)
    i=tl.arange(0,PAD)
    x=tl.load(S+row*N+i,i<N,other=0.0)
    b=x.to(tl.uint16,bitcast=True).to(tl.int32)
    b=tl.where((b & 32767)==0,0,b)
    # Monotone unsigned BF16 key, treating both signed zeros identically.
    key=b ^ tl.where(b>=32768,65535,32768)
    key=tl.where(i<N,key,-1)
    cut=tl.full((),0,tl.int32)
    for k in tl.static_range(16):
        trial=cut | (1 << (15-k))
        larger=tl.sum((key >= trial).to(tl.int32),0)
        cut=tl.where(larger >= KEEP,trial,cut)
    n_above=tl.sum((key>cut).to(tl.int32),0)
    order=tl.cumsum((key==cut).to(tl.int32),0)
    chosen=(key>cut) | ((key==cut) & (order<=KEEP-n_above))
    tl.store(Out+row*N+i,chosen.to(tl.int8),i<N)


def stable_mask(scores,keep,warps):
    """Only finite contiguous BF16 scores in this experiment. Lower index wins ties."""
    assert scores.is_contiguous() and scores.dtype==torch.bfloat16
    n=scores.shape[-1]
    assert 0<keep<=n<=2048
    out=torch.empty_like(scores,dtype=torch.int8)
    _stable_mask[(scores.numel()//n,)](scores,out,n,keep,triton.next_power_of_2(n),
                                           num_warps=warps,enable_fp_fusion=False)
    return out


@torch.no_grad()
def benchmark(scores):
    n=scores.shape[-1]
    keep=n//2
    def chosen(indices):
        return torch.zeros_like(scores,dtype=torch.int8).scatter_(-1,indices,1)
    def base():
        return chosen(torch.topk(scores,keep,dim=-1,sorted=False).indices)
    # Include rows with the whole score vector tied, including signed zero.
    scores=scores.clone()
    scores[0,0,0]=0
    scores[0,0,0,::2]=-0.
    scores[0,0,1]=1.
    ref=chosen(torch.argsort(scores.float(),dim=-1,descending=True,stable=True)[...,:keep])
    orig=base()
    boundary=torch.where(orig!=0,scores,torch.inf).amin(-1,keepdim=True)
    assert not torch.any((orig!=ref)&(scores!=boundary))
    versions={'original':base}
    for w in (1,2,4):
        name=f'stable{w}'
        versions[name]=lambda w=w:stable_mask(scores,keep,w)
        for _ in range(2):
            assert torch.equal(ref,versions[name]()),name
    samples={name:[] for name in versions}
    for i in range(24):
        order=list(versions)
        for name in order[i%4:]+order[:i%4]:
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for j in range(5):
                out=versions[name]()
            end.record()
            end.synchronize()
            if i>=3:samples[name].append(start.elapsed_time(end)/5.)
    print(json.dumps(dict(op='stable_mask',shape=list(scores.shape),keep=keep,
                     stable_sort_mismatch=0,changed_outside_ties=0,
                     changed_vs_original=int((ref!=orig).count_nonzero()),
                     median_ms={k:median(a) for k,a in samples.items()},samples_ms=samples)),flush=True)


if __name__=='__main__':
    from turbodiffusion.h3.pooling import mean_pool
    torch.manual_seed(30117)
    for n in (38772,110124):
        q,k=[torch.randn((1,7,n,128),device='cuda',dtype=torch.bfloat16) for _ in range(2)]
        s=mean_pool(q,128) @ mean_pool(k-k.mean(dim=-2,keepdim=True),64).transpose(-1,-2)
        benchmark(s)
