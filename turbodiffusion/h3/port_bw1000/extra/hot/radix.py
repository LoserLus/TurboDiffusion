import torch
import triton
import triton.language as tl


@triton.jit
def _stable_mask(S,Out,N:tl.constexpr,KEEP:tl.constexpr,PAD:tl.constexpr):
    row=tl.program_id(0)
    i=tl.arange(0,PAD)
    x=tl.load(S+row*N+i,i<N,other=0.0)
    b=x.to(tl.uint16,bitcast=True).to(tl.int32)

    # Monotone unsigned BF16 key, matching the deployed mbtopk signed zero order.
    key=b ^ tl.where(b>=32768,65535,32768)
    key=tl.where((b & 32767) > 32640,65535,key)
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


