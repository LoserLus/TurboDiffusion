"""Optional microbenchmark of K centering at the pool load. Not installed by op_sp8."""
import json
from statistics import median
import torch
import triton
import triton.language as tl
from turbodiffusion.h3.pooling import mean_pool


@triton.jit
def _center_pool(X, Mean, XM, L:tl.constexpr, D:tl.constexpr, BLOCK_L:tl.constexpr):
    block, batch_head = tl.program_id(0), tl.program_id(1)
    rows = block * BLOCK_L + tl.arange(0,BLOCK_L)
    cols = tl.arange(0,D)
    vals = tl.load(X + batch_head*L*D + rows[:,None]*D + cols[None,:],
                   mask=rows[:,None] < L, other=0)
    center = tl.load(Mean + batch_head*D + cols)
    # Eager subtraction produces BF16 before FP32 pooling. Do not center padded K.
    valid = (vals.to(tl.float32) - center[None,:].to(tl.float32)).to(tl.bfloat16)
    smooth = tl.where(rows[:,None] < L, valid, tl.full((BLOCK_L,D),0.,tl.bfloat16))
    count = tl.minimum(BLOCK_L,L-block*BLOCK_L)
    pooled = tl.sum(smooth,axis=0,dtype=tl.float32) / count
    out = XM + (batch_head*tl.cdiv(L,BLOCK_L)+block)*D + cols
    tl.store(out,pooled.to(XM.dtype.element_ty))


def centered_pool(k, warps=4):
    if not (k.is_cuda and k.ndim==4 and k.is_contiguous() and k.dtype==torch.bfloat16 and k.shape[-1]==128):
        return mean_pool(k-k.mean(dim=-2,keepdim=True),64)
    b,h,n,d=k.shape
    center=k.mean(dim=-2,keepdim=True).contiguous()
    blocks=triton.cdiv(n,64)
    out=torch.empty((b,h,blocks,d),device=k.device,dtype=k.dtype)
    _center_pool[(blocks,b*h)](k,center,out,n,d,64,num_warps=warps,enable_fp_fusion=False)
    return out


@torch.no_grad()
def pool_bench(k, rounds=21):
    n=k.shape[-2]
    versions={'original': lambda:mean_pool(k-k.mean(dim=-2,keepdim=True),64)}
    versions.update({f'fused{w}':(lambda w=w:centered_pool(k,w)) for w in (4,8)})
    reference=versions['original']()
    bad={name:int((reference.view(torch.int16)!=fn().view(torch.int16)).count_nonzero())
         for name,fn in versions.items()}
    samples={name:[] for name in versions}
    for i in range(rounds+3):
        order=list(versions)
        for name in order[i%3:]+order[:i%3]:
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for j in range(4):
                output=versions[name]()
            end.record()
            end.synchronize()
            if i>=3:samples[name].append(start.elapsed_time(end)/4.)
    print(json.dumps(dict(op='K_center_and_pool',tokens=n,shape=list(k.shape),
                     mismatch=bad,median_ms={k:median(a) for k,a in samples.items()},samples_ms=samples)),flush=True)


if __name__=='__main__':
    torch.manual_seed(30117)
    for length in (38772,110124):
        pool_bench(torch.randn((1,7,length,128),device='cuda',dtype=torch.bfloat16))
