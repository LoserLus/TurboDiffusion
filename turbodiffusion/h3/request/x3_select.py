"""Scoped selection for TurboH3's mask-only attention adapter. No changes to sink blocks."""
from collections import defaultdict
from statistics import median,mean
from unittest.mock import patch
import torch
from turbodiffusion.h3 import pooling
from .op_pool import centered_pool
from .op_stable_topk import stable_mask


class Select:
    def __init__(self, stable=False, audit=False):
        self.stable=stable
        self.audit=audit
        self.calls=0
        self.combine=None
        self.checks=[]
        self.events=defaultdict(list)
        self.original=pooling.get_block_map

    def timed(self,name,f):
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        y=f()
        b.record()
        self.events[name].append((a,b))
        return y

    def __call__(self,q,k,topk_ratio,BLKQ=64,BLKK=64):
        if not (q.is_cuda and k.is_cuda and q.ndim==4 and q.shape==k.shape and q.shape[0]==1
                and q.shape[1]==7 and q.shape[-1]==128 and q.is_contiguous() and k.is_contiguous()
                and q.dtype==k.dtype==torch.bfloat16 and (BLKQ,BLKK)==(128,64)
                and 128<=q.shape[2]<=131072 and float(topk_ratio)==.5):
            return self.original(q,k,topk_ratio,BLKQ,BLKK)
        self.calls+=1
        qp=key=None
        if self.combine is not None:
            qp,key=self.combine.pools(q,k)
        def old_pool():
            return pooling.mean_pool(k-k.mean(dim=-2,keepdim=True),64)
        def new_pool():
            return centered_pool(k) if key is None else key
        if self.audit:
            plan=[('pool_old',old_pool),('pool_new',new_pool)]
            values={name:self.timed(name,fn) for name,fn in (plan if self.calls%2 else plan[::-1])}
            kp=values['pool_new']
            mismatch=(kp.view(torch.int16)!=values['pool_old'].view(torch.int16)).count_nonzero()
        else:
            kp=new_pool()
        if qp is None:qp=pooling.mean_pool(q,128)
        scores=qp @ kp.transpose(-1,-2)
        count=min(scores.shape[-1],max(1,int(topk_ratio*scores.shape[-1])))
        def old_mask():
            idx=torch.topk(scores,count,dim=-1,sorted=False).indices
            return torch.zeros_like(scores,dtype=torch.int8).scatter_(-1,idx,1),idx
        def new_mask():
            return stable_mask(scores,count,2 if scores.shape[-1]<=1024 else 1),None
        if self.audit:
            plan=[('mask_old',old_mask),('mask_new',new_mask)]
            masks={name:self.timed(name,fn) for name,fn in (plan if self.calls%2 else plan[::-1])}
            base=masks['mask_old'][0]
            cand=masks['mask_new'][0]
            diff=base!=cand
            boundary=torch.where(base.bool(),scores,torch.inf).amin(-1,keepdim=True)
            self.checks.append(torch.stack([mismatch,diff.count_nonzero(),
                (diff & (scores!=boundary)).count_nonzero(),
                (cand.sum(dim=-1)!=count).count_nonzero(),
                (~scores.isfinite()).count_nonzero()]))
            mask,indices=masks['mask_new' if self.stable else 'mask_old']
        else:
            mask,indices=new_mask() if self.stable else old_mask()
        # Existing attention_fn consumes only the first item. In stable mode
        # do not materialize discarded indices. This isn't a general topk API.
        return mask,indices,count

    def result(self):
        data=dict(calls=self.calls,stable=self.stable)
        if self.combine is not None:
            data['combined']=self.combine.result()
            if self.combine.audit:
                # New pools are now computed outside the old/new pool timer.
                self.events.pop('pool_new',None)
                self.events.pop('pool_old',None)
        if self.audit and self.checks:
            checks=torch.stack(self.checks)
            fields=('pool_diff','tie_diff','outside_ties','wrong_count','nonfinite')
            data.update(zip(fields,checks.sum(0).tolist()))
            data['any_changed']=int((checks[:,1]!=0).sum())
            data['timings']={}
            # Discard initialization and early dispatches. Keep identical event
            # windows for the compared functions on each rank.
            for name,pairs in self.events.items():
                samples=[start.elapsed_time(end) for start,end in pairs[8:]]
                data['timings'][name]=dict(median_ms=median(samples),mean_ms=mean(samples),n=len(samples))
        return data


def install_selection(stack,*,stable=False,audit=False):
    selection=Select(stable,audit)
    stack.enter_context(patch.object(pooling,'get_block_map',selection))
    return selection
