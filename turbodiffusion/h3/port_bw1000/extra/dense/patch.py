"""Scoped inference-only patch for the TurboH3 video decoder."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import os
import torch
from .fa2805.adapter import matches,supported,_launch,lib

@contextmanager
def dense_vae(video,*,meter=None,version=None):
    """Pass the tested plan number. A missing plan keeps native SDPA."""
    if version is None:
        yield dict(calls=0,fallback=0,disabled='No qualified plan')
        return
    if version not in (0,1,2,3):
        raise ValueError('Unsupported kernel version')
    model=getattr(video,'model',video)
    stats=dict(calls=0,fallback=0,version=version)
    def wrap(orig):
        def perform_attention(query,key,value,pack_info=None):
            pack={} if pack_info is None else pack_info
            if not matches(query,key,value,pack):
                stats['fallback']+=1
                if meter is not None and 'miss' not in stats:
                    stats['miss']=[list(query.shape),str(query.dtype),list(query.stride()),list(key.stride()),list(value.stride()),list(pack)]
                return orig(query,key,value,pack)
            stats['calls']+=1
            if meter is None:return _launch(query,key,value,version)
            return meter.compare(lambda:orig(query,key,value,pack),
                lambda:_launch(query,key,value,version),query,key,value)
        return perform_attention
    with ExitStack() as stack:
        if os.getenv('MINIMAX_H3_TORCH_SDPA_BACKEND','auto').lower() in ('auto','','default','flash','flash_attention') and supported(torch.cuda.current_device()):
            try:
                lib()
            except (OSError, AttributeError) as error:
                stats['disabled']=str(error)
                yield stats
                return
            for layer in model.decoder.transformer_blocks:
                attn=layer.attn
                if not attn.spatial_parallel and not attn.training and 'perform_attention' not in vars(attn) and '_perform_attention' not in vars(attn):
                    stack.enter_context(patch.object(attn,'perform_attention',wrap(attn.perform_attention)))
        yield stats
