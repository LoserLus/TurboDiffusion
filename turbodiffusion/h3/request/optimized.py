"""Resident SP8 inference, with live per-request Top-K and no A/B or profiling code."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import os

import torch
import torch.distributed as dist

from turbodiffusion.h3.sparse import explicit
from turbodiffusion.h3.sparse import pv_int8
from . import qb_mod
from .qb_bind import configure
from .sq6_qpool import Combine
from .sq6_stream import stream_output
from .x3_request import request_path
from .x3_image import prefetch_image
from .x3_fuse_pack import install_fused_pack
from .x3_async_rgb import async_rgb
from .op_noise import prefetch_noise

ROOT = Path(__file__).resolve().parent
LIB = {5: 'libt6w800.so', 10: 'liby6vv210.so', 15: 'liby6vv2.so'}
SPLITS = {'5': 3840, '10': 7424, '15': 10880}


def enable_fusion(_name, _original, candidate):
    return candidate()


def _library_for(d):
    override = os.environ.get("H3_INT8_PV_SO")
    if override:
        return override
    local = ROOT / LIB[int(d)]
    if local.is_file():
        return str(local)
    return str(Path(pv_int8.__file__).with_name("libint8_pv.so"))


def optimized_request(p, d, out):
    library = _library_for(d)
    p.sparse_library = library
    cfg = dict(first=SPLITS, post=True, tiles=True, split_io=True, split_fa=False,
               rgb=True, overlap=True, late_audio=True, swap=True, share_o=False,
               image_prefetch=True, plans={}, fused_pack='all32', pool_quant='both4',
               async_rgb=d != 5)
    mode = 'row' if d == 5 else 'both'
    backend = getattr(p.dit.model, 'attn_backend', None) or p.dit_cfg.get('attn_backend')
    dtk_spargeattn = backend == 'spargeattn_gfx936'
    combine = None if dtk_spargeattn else Combine('both', 4, variant='full')
    lengths = set()
    calls = 0

    def prepare(q, k, v, mask):
        lengths.add(q.shape[2])
        return combine.prepare(q, k, v, mask)

    def kernel(q, k, v, packed, flags):
        nonlocal calls
        calls += 1
        return pv_int8.run_int8(q, k, v, packed, flags, library=library)

    bw = __import__('sys').modules.get('bw1000_port')
    port_writer = bw.writer if (bw is not None and bw.active()) else None
    expected_encoders = bw.encoder_count(d) if port_writer is not None else 1
    with ExitStack() as stack:
        reports = stack.enter_context(port_writer(p, d, stream_output) if port_writer is not None
                                      else stream_output(p, mode='pipe'))
        cfg = configure(stack, p.dit.model, mode, cfg)
        if mode == 'row':
            qb_mod.install(stack, p.dit.model, 128, None)
        stack.enter_context(async_rgb(p, enabled=cfg['async_rgb']))
        hnd, sel, tiles, enc = stack.enter_context(
            request_path(p, 'full', d, enable_fusion, cfg, out))
        hnd['fused'] = install_fused_pack(stack, enable_fusion, cfg['fused_pack'])
        if not dtk_spargeattn:
            sel.combine = combine
            stack.enter_context(patch.object(explicit, 'prepare', prepare))
            stack.enter_context(patch.object(explicit, 'forward_stationary_fp16', kernel))
        pixels = stack.enter_context(prefetch_image(p, p.params['image']))
        noise = stack.enter_context(prefetch_noise(p))
        result = p.request(p.params['image'], p.params['prompt'], out)
    diag = dict(calls=calls, tokens=sorted(lengths), select=sel.result(), hnd=hnd,
                mapping=tiles['mapping'], input_prefetch=pixels['used'] and noise['used'])
    checks = [None] * 8
    dist.all_gather_object(checks, diag)
    ranks = result if isinstance(result, list) else [result]
    for i, (r, x) in enumerate(zip(ranks, checks)):
        m = x['mapping']
        if dtk_spargeattn:
            dispatch_ok = (r['rank'] == i and x['select']['calls'] == 200
                           and not x['select']['stable']
                           and x['input_prefetch'] and x['hnd']['fused']['calls'] == 400
                           and x['hnd']['pipe_calls'] == x['hnd']['post_calls'] == 200)
        else:
            dispatch_ok = (r['rank'] == i and r['mixed_calls'] == x['calls'] == x['select']['calls'] == 200
                           and x['select']['combined']['calls'] == 200 and not x['select']['stable']
                           and len(x['tokens']) == 1 and x['input_prefetch']
                           and x['hnd']['fused']['calls'] == 400
                           and x['hnd']['pipe_calls'] == x['hnd']['post_calls'] == 200
                           and r['sparse_library'] == library)
        if not (dispatch_ok
                and not m['fallback'] and m['windows'] == m['single_windows' if i == 0 else 'paired_windows'] == 7 * d // 5):
            raise RuntimeError(f'Unexpected SP8 dispatch on rank {i}: {x}')
        if dtk_spargeattn:
            sparse_precision = os.environ.get('H3_SPARGEATTN_PRECISION', 'int8_bf16')
            r['precision'] = (f'INT8 QK + {"INT8" if sparse_precision == "int8" else "BF16"} PV '
                              '(gfx936 SpargeAttn), BF16 output, channel W8A8 QKV/O, MLP and video VAE')
        else:
            r['precision'] = 'INT8 QK + INT8 PV, BF16 output, channel W8A8 QKV/O, MLP and video VAE'
        r['optimized'] = x
    if p.rank == 0 and (len(reports) != 1 or enc['ffmpeg_processes'] != expected_encoders or
                        bool(enc.get('async_rgb', {}).get('used')) != cfg['async_rgb']):
        raise RuntimeError('Unexpected streaming encoder path')
    return ranks
