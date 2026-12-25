"""Request-scoped optimizations on top of the resident fast configuration."""
from .op_hnd import install_hnd
from .op_vae_bias import install_vae_bias
from .x3_proj_post import install_hnd_post
from .x3_proj_pipe import install_hnd_pipe
from .x3_tiles import install_tiles
from .x3_select import install_selection
from .x3_export import overlap_export


def install(p,stack,arm,d,dispatch,settings,*,audit=False):
    # The fast baseline retains the same noise prefetch, HND and W1 fusion.
    # Nested ablations: fast -> pool -> post -> wire -> tiles -> rgb -> full.
    rank = ('fast','pool','post','wire','tiles','rgb','full','stable').index(arm)
    select = install_selection(stack,stable=(arm=='stable'),audit=audit) if rank>=1 else None
    split = settings['first'][str(d)] if rank>=3 else 0
    post = rank>=2 and settings['post']
    if split:
        hnd=install_hnd_pipe(stack,dispatch,first5=split if d==5 else 0,first15=split if d in (10,15) else 0,
                             fuse_post=post,by_head=(d==5),warps=8)
    elif post:
        hnd=install_hnd_post(stack,dispatch,by_head=(d==5),warps=8)
    else:
        hnd=install_hnd(stack,dispatch)
    install_vae_bias(p.video,stack,dispatch,warps=8,lookup=True)
    tiles=None
    if rank>=4 and settings['tiles']:
        tiles=install_tiles(p.video,stack,dispatch,split_io=settings['split_io'],
                            split_fa=settings['split_fa'])
    return hnd,select,tiles,dict(enabled=rank>=5,rgb=rank>=5 and settings['rgb'],
                     split=rank>=6 and settings['overlap'],verify=audit,strict=False)
