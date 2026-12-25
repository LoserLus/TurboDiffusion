"""Batch two H3 spatial decoder tiles, keeping time windows and attention independent.

The model's native stack_tiling combines samples on dimension 0. Restrict it
to equal-size pairs assigned to this rank in tiled_decode. In particular,
do not change the encoder, the singleton rank, or a single-card 15-tile run.
Install after any VAE block replacements, within the request's ExitStack.
"""
from contextvars import ContextVar
from unittest.mock import patch

import torch


def install_tiles(video_model, stack, dispatch=None, *, split_io=False, split_fa=False):
    """Return mutable counters. dispatch('vae_tiles', old, new) receives two tile tuples.

    By default a single decoder call sees B=2. In the optional compatibility
    modes, run only the entry/exit layers or FA at B=1, keeping W8A8 at B=2.
    """
    model = getattr(video_model, 'model', video_model)
    decoder = model.decoder
    if (model.training or not model.use_vit_decoder or not model.decoder_tiling
            or not model.parallel_tiling or getattr(model, 'decoder_tile_size', None) != 320
            or getattr(decoder, 'spatial_parallel', False) or any(
                getattr(layer.attn, 'spatial_parallel', False) for layer in decoder.transformer_blocks)):
        raise ValueError('The pair path requires an eval, tile-local ViT decoder, parallel 320 tiles')
    if model.stack_tiling:
        raise ValueError('Decoder already has native stack_tiling enabled')
    original = model._run_tile_tasks
    counters = dict(pairs=0, singles=0, fallback=0, split_io=0, split_fa=0)
    active = ContextVar('turboh3_vae_pair', default=None)

    def split_layer(previous, *, conv=False):
        def forward(x):
            source = active.get()
            if source is None:
                return previous(x)
            if x.shape[0] != 2:
                raise RuntimeError('VAE entry/exit batch was not preserved')
            # For the convolution use the exact same noncontiguous spatial
            # views as two standalone decodes, including the original strides.
            inputs = source if conv else x.split(1, dim=0)
            counters['split_io'] += 1
            return torch.cat([previous(t) for t in inputs], dim=0)
        return forward

    def split_attention(previous):
        def perform(query, key, value, pack_info):
            if active.get() is None:
                return previous(query, key, value, pack_info)
            if not all(x.ndim == 4 and x.size(0) == 2 for x in (query, key, value)):
                raise RuntimeError('Expected two independent [B, N, H, D] samples')
            counters['split_fa'] += 1
            return torch.cat([previous(query[i:i+1], key[i:i+1], value[i:i+1], pack_info)
                              for i in (0, 1)], dim=0)
        return perform

    if split_io:
        for module in (model.post_quant_conv, decoder.x_embedder, decoder.norm_out, decoder.proj_out):
            stack.enter_context(patch.object(module, 'forward',
                split_layer(module.forward, conv=module is model.post_quant_conv)))
    if split_fa:
        for layer in decoder.transformer_blocks:
            attn = layer.attn
            stack.enter_context(patch.object(attn, 'perform_attention',
                                               split_attention(attn.perform_attention)))

    def tasks(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        def usual():
            return original(tiles, tile_indices, forward_fn, stack_tiling, cls_agg)

        if (forward_fn != model.decode or stack_tiling or cls_agg is not None
                or model.training or torch.is_grad_enabled()):
            return usual()
        if len(tile_indices) == 1:
            counters['singles'] += 1
            return usual()
        if len(tile_indices) != 2:
            counters['fallback'] += 1
            return usual()
        a, b = (tiles[idx] for idx in tile_indices)
        if (a.ndim != 5 or a.shape[0] != 1 or a.shape != b.shape
                or a.device != b.device or a.dtype != b.dtype or tiles[0].shape[0] != 1):
            counters['fallback'] += 1
            return usual()

        def batch():
            counters['pairs'] += 1
            token = active.set((a, b))
            try:
                out = original(tiles, tile_indices, forward_fn, True, None)
            finally:
                active.reset(token)
            if len(out) != 2 or out[0].shape[0] != 1 or out[0].shape != out[1].shape:
                raise RuntimeError('Unexpected output splitting two video VAE tiles')
            return tuple(out)

        result = batch() if dispatch is None else dispatch('vae_tiles', lambda: tuple(usual()), batch)
        return list(result)

    stack.enter_context(patch.object(model, '_run_tile_tasks', tasks))
    return counters
