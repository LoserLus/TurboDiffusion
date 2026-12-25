"""H3 HND block pooling and QK quantization in the same HBM traversal.

Inputs and outputs are valid only inside one attention call. The mask is built
by the original selector with the original sinks and only then compacted.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import torch
import triton
from turbodiffusion.h3.sparse.bw_sparse_attn import _prepare_q_kv, _pool_quantize
from turbodiffusion.h3.sparse.explicit import _plan
from turbodiffusion.h3.pooling import mean_pool
from .op_pool import centered_pool
from .pv_fast_pack import prepare, pack


def pooled(q,k,*,mode='both',warps=4):
    if (q.shape!=k.shape or q.shape[0]!=1 or q.shape[3]!=128 or not q.is_contiguous()
        or not k.is_contiguous() or q.dtype!=torch.bfloat16 or k.dtype!=q.dtype or not q.is_cuda):
        raise ValueError('Requires HND BF16 QK')
    _,h,n,d=q.shape
    nq,nk=triton.cdiv(n,128),triton.cdiv(n,64)
    center=k.mean(dim=-2,keepdim=True).contiguous()
    qp=torch.empty((1,h,nq,d),device=q.device,dtype=q.dtype)
    kp=torch.empty((1,h,nk,d),device=k.device,dtype=k.dtype)
    qc=torch.empty((h,n,d),device=q.device,dtype=torch.uint8)
    kc=torch.empty((h,nk*64,d),device=k.device,dtype=torch.uint8)
    qs=torch.empty((h,n),device=q.device,dtype=torch.float32)
    ks=torch.empty((h,nk),device=k.device,dtype=torch.float32)
    if mode=='both':
        _prepare_q_kv[(h,nq+nk)](q,k,None,center,None,qp,kp,qc,kc,qs,ks,None,
            n,h,nq,nk,q.stride(2),q.stride(1),k.stride(2),k.stride(1),0,0,
            8,1,True,1.,False,True,True,num_warps=warps)
    elif mode in ('head','seq','magic'):
        first=mode=='head'
        for x,pool,codes,scale,b,nb,iskey in ((q,qp,qc,qs,128,nq,False),(k,kp,kc,ks,64,nk,True)):
            grid=(h,nb) if first else (nb,h)
            _pool_quantize[grid](x,center,pool,codes,scale,b,nb,n,x.stride(2),x.stride(1),iskey,
                8,first,0,1,iskey,1.,iskey,iskey,False,mode=='magic',num_warps=warps)
    else:raise ValueError(mode)
    return (qp,kp),(qc,kc,qs,ks)


def finish(q,k,v,mask,codes):
    _,h,n,d=q.shape
    q,k,v=(x.transpose(1,2) for x in (q,k,v))
    vc,vs,bad=pack(v)
    nq,nk=triton.cdiv(n,128),triton.cdiv(n,64)
    if mask.shape!=(1,h,nq,nk) or mask.device!=q.device:raise ValueError(mask.shape)
    offsets=torch.empty(mask.shape,dtype=torch.int32,device=q.device)
    counts=torch.empty(mask.shape[:-1],dtype=torch.int32,device=q.device)
    repair=torch.empty_like(counts)
    _plan[(counts.numel(),)](mask.contiguous(),bad,offsets,counts,repair,nq,nk,triton.next_power_of_2(nk),num_warps=4)
    return (q,k,v),((offsets,counts),codes,(vc,vs)),repair


class Combine:
    def __init__(self, mode, warps=4, audit=False):
        self.mode,self.warps,self.audit=mode,warps,audit
        self.pending=None
        self.check=[]
        self.used=0

    def pools(self,q,k):
        if self.pending is not None:raise RuntimeError('Two selections without attention')
        pools,codes=pooled(q,k,mode=self.mode,warps=self.warps)
        self.pending=(q,k,codes)
        if self.audit:self.check.append(equal((mean_pool(q,128),centered_pool(k)),pools))
        return pools

    def prepare(self,q,k,v,mask):
        if self.pending is None:raise RuntimeError('Expected a selection before attention')
        a,b,codes=self.pending
        self.pending=None
        if a is not q or b is not k:raise RuntimeError('QK tensors changed after selection')
        self.used+=1
        if self.audit:self.check.append(equal(prepare(q,k,v,mask)[1][1],codes))
        return finish(q,k,v,mask,codes)

    def result(self):
        if self.pending is not None:raise RuntimeError('Unconsumed QK operands')
        bad=int((~torch.stack(self.check)).sum()) if self.check else 0
        return dict(calls=self.used,compared=len(self.check),bad=bad)


def equal(ref,new):
    return torch.stack([(a.view(torch.uint8)==b.view(torch.uint8)).all() for a,b in zip(ref,new,strict=True)]).all()


@torch.no_grad()
def bench(args):
    from bench_live_int8 import measure
    torch.cuda.set_device(0)
    for f in args.fixtures:
        path=Path(__file__).parent/'sp8-fp16-tail44-conditions'/(f+'.pt')
        q,k,v,mask=(x.cuda().contiguous() for x in torch.load(path,map_location='cpu',weights_only=True))
        def old():
            return (mean_pool(q,128),centered_pool(k)),prepare(q,k,v,mask)
        def together(mode,w):
            pools,codes=pooled(q,k,mode=mode,warps=w)
            return pools,finish(q,k,v,mask,codes)
        pools0,(_,((ids,counts),c0,v0),r0)=old()
        selected=torch.arange(ids.shape[-1],device=q.device)<counts[...,None]
        funcs={'control':old}
        bad={}
        for mode in ['both','seq','head','magic']:
            for w in (4,8):
                label=mode+str(w)
                try:
                    p,(_,((off,c),codes,vt),repair)=together(mode,w)
                    pairs=(*zip(pools0,p),*zip(c0,codes),*zip(v0,vt),(r0,repair),(counts,c),(ids[selected],off[selected]))
                    diffs=[int((x.view(torch.uint8)!=y.view(torch.uint8)).count_nonzero()) for x,y in pairs]
                    if not any(diffs):funcs[label]=partial(together,mode,w)
                    else:bad[label]=diffs
                except Exception as ex:
                    bad[label]=str(ex)[-245:]
        times=measure(funcs,None,args.repeat)
        print(json.dumps(dict(fixture=f,shape=list(q.shape),repeats=args.repeat,bad=bad,times=times)),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--repeat',type=int,default=21)
    a.add_argument('--fixtures',nargs='+',default=[d+'s-r'+r+'-c'+c for d in ('5','15') for r in ('0','7') for c in ('0','99')])
    bench(a.parse_args())
