"""Give the exporting rank the one-tile job during TurboH3 SP8 video decode.

Original owners 0..7 have [0,8], [1,9], ..., [6,14], [7]. Exchange whole
jobs 0 and 7, keeping paired inputs and their order unchanged. Rank zero
can then overlap previous-window host export with the other ranks' second
tile. Restore row-major order before the original spatial blend. The same
variable-shape all-gather, barrier, decoder, and temporal pipeline run.
"""
from contextvars import ContextVar
from unittest.mock import patch


def _swap(rank):
    return 7 - rank if rank in (0, 7) else rank


def _restore_slots(slots):
    # Native gather put the physical rank at index k * 8 + rank. Slot 8,
    # rank zero's unused second slot, is the only hole after exchanging jobs.
    if len(slots) != 16 or slots[8] is not None:
        raise RuntimeError('Unexpected sparse layout for the fifteen gathered tiles')
    tiles = [slots[(i // 8) * 8 + _swap(i % 8)] for i in range(15)]
    if any(t is None for t in tiles):
        raise RuntimeError('Missing decoded tile after mapping physical ranks to logical owners')
    return tiles


def install_vae_next(video_model, stack):
    """Install on *all* SP8 ranks after x3_tiles. Return per-request counters.

    Scope the remap to a single decoder instance and its tiled_decode calls.
    Encoder tiling, other geometries and other group sizes use the old order.
    """
    model = getattr(video_model, 'model', video_model)
    if (model.training or not model.decoder_tiling or not model.parallel_tiling
            or getattr(model, 'decoder_tile_size', None) != 320
            or getattr(model.decoder, 'spatial_parallel', False)):
        raise ValueError('Requires the parallel 320-tile eval video decoder')
    decode = model.tiled_decode
    local = model._local_tile_indices
    gather = model._all_gather_tiled_results
    current = ContextVar('x3_sp8_decoder_work', default=None)
    stats = dict(windows=0, single_windows=0, paired_windows=0, fallback=0)

    def tiled_decode(z):
        if model.training or z.ndim != 5 or z.shape[0] != 1:
            return decode(z)
        state = {}
        token = current.set(state)
        try:
            return decode(z)
        finally:
            current.reset(token)

    def local_indices(num_tiles, sp_rank, sp_size):
        state = current.get()
        if state is None or num_tiles != 15 or sp_size != 8:
            if state is not None:
                stats['fallback'] += 1
            return local(num_tiles, sp_rank, sp_size)
        logical = _swap(sp_rank)
        ids = local(num_tiles, logical, sp_size)
        if list(ids) != list(range(logical, 15, 8)):
            raise RuntimeError('Expected round-robin VAE tile assignment')
        state['count'] = len(ids)
        return ids

    def gather_results(tasks, num_tiles):
        state = current.get()
        if not state or 'count' not in state:
            return gather(tasks, num_tiles)
        if num_tiles != 15 or len(tasks) != state['count']:
            raise RuntimeError('Unexpected local tile count during decoder gather')
        # The bundled gather uses num_tiles only to size its Python result
        # list and trim global indices. Request 16 slots to preserve rank 7's
        # second tile. Do not pad inputs or schedule any extra network work.
        tiles = _restore_slots(gather(tasks, 16))
        stats['windows'] += 1
        stats['single_windows' if len(tasks) == 1 else 'paired_windows'] += 1
        return tiles

    stack.enter_context(patch.object(model, 'tiled_decode', tiled_decode))
    stack.enter_context(patch.object(model, '_local_tile_indices', local_indices))
    stack.enter_context(patch.object(model, '_all_gather_tiled_results', gather_results))
    return stats
