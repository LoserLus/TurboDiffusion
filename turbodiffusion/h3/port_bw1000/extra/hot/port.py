"""Layer over existing H3 runtime. Install only for one serial SP8 request."""
from contextlib import contextmanager,ExitStack
from .gate.adapter import fused_gate

@contextmanager
def optimize(pipeline,d,*,verify=False,gate=True,mask=False):
    """Install after operators(...,rms=True). Use the original DiT + live masks."""
    if d not in (5,10,15):
        raise ValueError('Unsupported duration')
    detail={}
    with ExitStack() as stack:
        if gate:
            detail['gate']=stack.enter_context(fused_gate(pipeline.dit.model,verify=verify,ver=2))
        if mask and d in (10,15):
            from .mask import selector
            detail['mask']=stack.enter_context(selector(enabled=True,verify=verify))
        yield detail
    if 'mask' in detail:
        r=detail['mask']
        if r['calls']!=200 or r['checked']!=(200 if verify else 0) or r['differences']:
            raise RuntimeError('SP8 selector validation failed: '+str(r))
