"""Mask-only extension for H3 inference on BW1000. Does not replace torch.topk."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from .radix import stable_mask

PLANS={74448:(582,1164,1),110124:(861,1721,1)}
def native(scores, keep):
    idx=torch.topk(scores,keep,dim=-1,sorted=False).indices
    return torch.zeros_like(scores,dtype=torch.int8).scatter_(-1,idx,1),idx

@contextmanager
def selector(*,enabled=False,verify=False,meter=None):
    import x3_select
    original=x3_select.Select.__call__
    report={'calls':0,'checked':0,'differences':0,'enabled':enabled}
    errors=[]
    def timed(key,fn):
        return meter(key,fn) if meter else fn()
    def call(self,q,k,topk_ratio,BLKQ=64,BLKK=64):
        if (self.stable or self.audit or self.combine is None or q.ndim!=4 or q.shape[2] not in PLANS or
            not q.is_cuda or not q.is_contiguous() or q.shape[:2]!=(1,7) or q.shape[-1]!=128 or
            q.dtype!=torch.bfloat16 or k.dtype!=q.dtype or k.shape!=q.shape or not k.is_contiguous() or
            (BLKQ,BLKK)!=(128,64) or float(topk_ratio)!=.5):
            return original(self,q,k,topk_ratio,BLKQ,BLKK)
        self.calls+=1
        qp,kp=self.combine.pools(q,k)
        scores=qp @ kp.transpose(-1,-2)
        rows,width,warps=PLANS[q.shape[2]]
        keep=width//2
        if not (scores.is_contiguous() and scores.dtype==torch.bfloat16 and scores.shape==(1,7,rows,width)):
            return (*native(scores,scores.size(-1)//2),scores.size(-1)//2)
        report['calls']+=1
        if not enabled or verify:
            base,idx=timed('mask_native',lambda:native(scores,keep))
        if enabled or verify:
            new=timed('mask_fast',lambda:stable_mask(scores,keep,warps))
        if verify:
            errors.append((base!=new).count_nonzero())
        return (new,None,keep) if enabled else (base,idx,keep)
    if enabled or verify or meter:
        with patch.object(x3_select.Select,'__call__',call):yield report
    else:yield report
    if errors:report.update(checked=len(errors),differences=int(torch.stack(errors).sum()))
