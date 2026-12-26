"""Scoped, serial SP8 worker integration. No attention backend or mask changes."""
from contextlib import ExitStack,contextmanager

@contextmanager
def operators(p,d,*,rms=True,pack=True,residual=True,verify=False):
    if d not in (5,10,15) or len(p.dit.model.blocks)!=50:
        raise ValueError('Unsupported H3 request')
    stats={}
    with ExitStack() as stack:
        if rms:
            from extra.norm.adapter import folded_inputs as inputs
        else:
            from overlap.quant.adapter import fused_inputs as inputs
        norm=stack.enter_context(inputs(p.dit.model,d,verify=verify))
        if pack:
            from extra.qpack.adapter import qpack
            packed=stack.enter_context(qpack(verify=verify))
        if residual:
            from extra.vae.hip_residual import hip_residuals
            vae=stack.enter_context(hip_residuals(p.video,verify=verify,plans=(3,3)))
        yield stats
    stats['norm']=norm.report()
    if pack:stats['pack']=packed.report()
    if residual:
        stats['vae']=vae.report()
        if stats['vae']['mismatches']:raise RuntimeError(stats['vae'])
