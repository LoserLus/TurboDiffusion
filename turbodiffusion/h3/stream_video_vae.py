"""Emit finalized H3 temporal decode portions as CPU RGB batches."""

import sys
import time
from unittest.mock import patch

import torch

from turbodiffusion.h3.vae import normalize_latents, pixels_to_uint8


def _stream_finalized(model, z, z_head, z_tail, num_chunks, pad_tokens, temporal_cat_dtype, emit):
    # decode_temporal has already planned the clips and added latent padding.
    # Follow the resident decoder's temporal blend and crop order, replacing
    # only the writes to the full reconstruction with writes to the consumer.
    total_frames, pad_frames, output_frames = model._decode_temporal_output_frame_plan(
        z, z_head, z_tail, num_chunks, pad_tokens,
    )
    if output_frames <= 0:
        raise ValueError(f"Planned non-positive temporal output of {output_frames} frames")

    chunk_tokens = model.tokens_chunk_size
    time_ratio = model.vae_ratio_t
    chunk_frames = chunk_tokens * time_ratio
    split_count = 1 + int(model.token_drop > 0)
    overlap = None
    logical_frames = 0
    written_frames = 0

    def write(part):
        nonlocal logical_frames, written_frames
        logical_frames += part.shape[2]
        usable = min(part.shape[2], output_frames - written_frames)
        if usable > 0:
            if emit is not None:
                emit(part[:, :, :usable, :, :])
            written_frames += usable

    for i in range(num_chunks):
        first = i == 0
        last = i == num_chunks - 1
        start = i * chunk_tokens
        clip_z = z[:, :, start:start + chunk_tokens + model.token_overlap, :, :]
        if first and z_head is not None:
            clip_z = torch.cat([z_head, clip_z], dim=2)
        if last and z_tail is not None:
            clip_z = torch.cat([clip_z, z_tail], dim=2)

        clip = model._adaptive_decode(clip_z)
        if temporal_cat_dtype is not None and clip.dtype != temporal_cat_dtype:
            clip = clip.to(temporal_cat_dtype)
        if clip.device != z.device:
            clip = clip.to(z.device)

        if first and z_head is not None:
            write(clip[:, :, time_ratio - 1:time_ratio, :, :])
            clip = clip[:, :, time_ratio:, :, :]
        tail = None
        if last and z_tail is not None:
            tail = clip[:, :, -1:, :, :]
            clip = clip[:, :, :-time_ratio, :, :]

        for j in range(split_count):
            start_frame = j * chunk_frames
            end_frame = min(start_frame + chunk_frames, clip.shape[2])
            part = clip[:, :, start_frame:end_frame, :, :]
            part = part[:, :, model.frame_pre_padding:, :, :]
            if j == 0:
                if overlap is not None:
                    part = model.blend(overlap, part, model.frame_overlap, dim=-3)
                    overlap = None
                write(part)
            else:
                overlap = part.contiguous()
        if last:
            if overlap is not None:
                write(overlap)
            if tail is not None:
                write(tail)
        del clip, clip_z, part

    if (logical_frames != total_frames or written_frames != output_frames
            or logical_frames - written_frames != pad_frames):
        raise RuntimeError(
            "Streaming temporal frame plan mismatch "
            f"({written_frames=} {output_frames=} {logical_frames=} {total_frames=} {pad_frames=})"
        )
    return written_frames


@torch.no_grad()
def decode_video_to_sink(pipeline, video_latents, sink):
    """Decode collectively and emit only complete display frames on rank zero.

    The sink takes a CPU uint8 tensor shaped [1, 3, T, H, W] and is free to
    enqueue it for an asynchronous consumer. All ranks call this function.
    """
    model = pipeline.video.model
    temporal = model.decode_temporal
    bundle = sys.modules[temporal.__module__]
    if model.training or not model.use_3d_conv or not bundle._resolve_temporal_stream_cat():
        raise ValueError("Streaming export requires the eval temporal decoder")
    if pipeline.rank == 0 and sink is None:
        raise ValueError("Rank zero requires a finalized-frame sink")

    z = normalize_latents(video_latents.to(torch.bfloat16), pipeline.vae.video_mean,
                          pipeline.vae.video_std, inverse=True)
    pixel_norm = pipeline.vae.video_config.get("pixel_norm_type", "imagenet")
    started = time.perf_counter()
    chunks = []
    first_emit = None
    rgb_seconds = 0.0
    sink_seconds = 0.0
    sink_error = None

    def emit(part):
        nonlocal first_emit, rgb_seconds, sink_seconds, sink_error
        if sink_error is not None:
            return
        try:
            if part.shape[:2] != (1, 3):
                raise ValueError(f"Expected a single RGB video, found {tuple(part.shape)}")
            before = time.perf_counter()
            rgb = pixels_to_uint8(part, pixel_norm)
            ready = time.perf_counter()
            rgb_seconds += ready - before
            if first_emit is None:
                first_emit = ready - started
            sink(rgb)
            chunks.append(rgb.shape[2])
            sink_seconds += time.perf_counter() - ready
        except Exception as error:
            # Finish every spatial decode collective before reporting an
            # encoder failure that only happened on the output rank.
            sink_error = error.with_traceback(None)

    def stream(*args):
        return _stream_finalized(model, *args, emit if pipeline.rank == 0 else None)

    with patch.object(model, "_decode_temporal_streaming", stream):
        frames = temporal(z)
    if sink_error is not None:
        raise sink_error
    if pipeline.rank == 0 and sum(chunks) != frames:
        raise RuntimeError(f"Expected to emit {frames} frames, emitted {sum(chunks)}")
    return {"frames": frames, "chunks": chunks, "first_emit_seconds": first_emit,
            "rgb_seconds": rgb_seconds, "sink_seconds": sink_seconds}
