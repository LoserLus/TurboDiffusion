"""BW1000 SP8 humming-das port overlay.

The port keeps the reference package's top-level module names.  Importing this
package registers the repository modules under those names and puts the overlay
directory on ``sys.path`` so the unmodified reference modules resolve correctly.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_ALIASES = {
    "channel_int8": "turbodiffusion.h3.dit.channel_int8",
    "swiglu_fusion": "turbodiffusion.h3.dit.swiglu_fusion",
    "channel_vae": "turbodiffusion.h3.channel_vae",
    "fast_export": "turbodiffusion.h3.fast_export",
    "pv_int8": "turbodiffusion.h3.request.pv_int8",
    "op_vae_bias": "turbodiffusion.h3.request.op_vae_bias",
    "qb_bind": "turbodiffusion.h3.request.qb_bind",
    "qb_mod": "turbodiffusion.h3.request.qb_mod",
    "optimized": "turbodiffusion.h3.request.optimized",
    "x3_proj_pipe": "turbodiffusion.h3.request.x3_proj_pipe",
    "x3_proj_post": "turbodiffusion.h3.request.x3_proj_post",
    "x3_fuse_pack": "turbodiffusion.h3.request.x3_fuse_pack",
    "x3_async_rgb": "turbodiffusion.h3.request.x3_async_rgb",
    "x3_export": "turbodiffusion.h3.request.x3_export",
    "x3_late_audio": "turbodiffusion.h3.request.x3_late_audio",
    "x3_request": "turbodiffusion.h3.request.x3_request",
    "x3_ops": "turbodiffusion.h3.request.x3_ops",
    "x3_select": "turbodiffusion.h3.request.x3_select",
    "x3_tiles": "turbodiffusion.h3.request.x3_tiles",
    "x3_vae_next": "turbodiffusion.h3.request.x3_vae_next",
    "x3_qk_pool": "turbodiffusion.h3.request.x3_qk_pool",
    "x3_image": "turbodiffusion.h3.request.x3_image",
    "op_hnd": "turbodiffusion.h3.request.op_hnd",
    "op_noise": "turbodiffusion.h3.request.op_noise",
    "op_pool": "turbodiffusion.h3.request.op_pool",
    "op_qo": "turbodiffusion.h3.request.op_qo",
    "op_stable_topk": "turbodiffusion.h3.request.op_stable_topk",
    "oc_post": "turbodiffusion.h3.request.oc_post",
    "sq6_stream": "turbodiffusion.h3.request.sq6_stream",
    "sq6_qpool": "turbodiffusion.h3.request.sq6_qpool",
    "pv_fast_pack": "turbodiffusion.h3.request.pv_fast_pack",
    "pv_stationary": "turbodiffusion.h3.request.pv_stationary",
    "run_sp8": "turbodiffusion.h3.request.run_sp8",
}

for name, target in _ALIASES.items():
    sys.modules.setdefault(name, importlib.import_module(target))
