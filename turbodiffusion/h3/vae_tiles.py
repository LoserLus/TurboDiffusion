"""Batch two H3 spatial decoder tiles per rank for the parallel 320-tile decoder."""
from contextvars import ContextVar
from unittest.mock import patch

import torch


def install_vae_tile_pairing(video_model, stack, *, split_io: bool = True):
    model = getattr(video_model, "model", video_model)
    decoder = model.decoder
    if (model.training or not model.use_vit_decoder or not model.decoder_tiling
            or not model.parallel_tiling or model.decoder_tile_size != 320
            or model.stack_tiling):
        return None
    original = model._run_tile_tasks
    active = ContextVar("h3_vae_tile_pair", default=None)
    counters = {"pairs": 0, "singles": 0, "fallback": 0}

    def split_layer(previous, *, conv=False):
        def forward(x):
            source = active.get()
            if source is None:
                return previous(x)
            if x.shape[0] != 2:
                raise RuntimeError("VAE entry/exit batch was not preserved")
            inputs = source if conv else x.split(1, dim=0)
            return torch.cat([previous(t) for t in inputs], dim=0)
        return forward

    if split_io:
        for module in (model.post_quant_conv, decoder.x_embedder, decoder.norm_out, decoder.proj_out):
            stack.enter_context(patch.object(
                module, "forward",
                split_layer(module.forward, conv=module is model.post_quant_conv),
            ))

    def tasks(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        def usual():
            return original(tiles, tile_indices, forward_fn, stack_tiling, cls_agg)
        if (forward_fn != model.decode or stack_tiling or cls_agg is not None
                or model.training or torch.is_grad_enabled()):
            return usual()
        if len(tile_indices) == 1:
            counters["singles"] += 1
            return usual()
        if len(tile_indices) != 2:
            counters["fallback"] += 1
            return usual()
        a, b = (tiles[idx] for idx in tile_indices)
        if (a.ndim != 5 or a.shape[0] != 1 or a.shape != b.shape
                or a.device != b.device or a.dtype != b.dtype or tiles[0].shape[0] != 1):
            counters["fallback"] += 1
            return usual()
        counters["pairs"] += 1
        token = active.set((a, b))
        try:
            out = original(tiles, tile_indices, forward_fn, True, None)
        finally:
            active.reset(token)
        if len(out) != 2 or out[0].shape[0] != 1 or out[0].shape != out[1].shape:
            raise RuntimeError("Unexpected output splitting two video VAE tiles")
        return tuple(out)

    stack.enter_context(patch.object(model, "_run_tile_tasks", tasks))
    return counters
