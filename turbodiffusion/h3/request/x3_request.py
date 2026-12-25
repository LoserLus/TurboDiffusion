"""Request-scoped fast path for the existing TurboH3 SP8 worker. Leave weights and masks alone."""
from contextlib import ExitStack,contextmanager
from .x3_ops import install,overlap_export

@contextmanager
def request_path(p,arm,d,dispatch,options,destination,*,audit=False):
    with ExitStack() as t:
        if arm!='fast' and options.get('plans'):
            from x3_shape import install_shapes
            install_shapes(t,options['plans'])
        if arm!='fast' and options.get('share_o'):
            from x3_proj_gemm import install_gemm
            install_gemm(t,dispatch,{({5:4848,15:13768}[d],5376,7168):'sharea'})
        hnd,sel,tiles,export=install(p,t,arm,d,dispatch,options,audit=audit)
        if tiles is not None and options.get('swap'):
            from .x3_vae_next import install_vae_next
            tiles['mapping']=install_vae_next(p.video,t)
        exporter=overlap_export
        if options.get('late_audio') and export['split']:
            from .x3_late_audio import late_audio
            exporter=late_audio
        with exporter(p,destination,**export) as enc:
            yield hnd,sel,tiles,enc
