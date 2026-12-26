"""Overlap H3's two CPU random draws with text and image encoding in a resident rank.

Use once per request, around pipeline.request(...).  Set verify=True only for
an audit run: it repeats the original draws serially to check every byte.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import get_ident
from time import perf_counter
from unittest.mock import patch

import torch

from turbodiffusion.h3.dit.legacy_noise import legacy_bf16_normal


def _spec(pack, arch, duration, hw, seed, dtype):
    frames = pack.aligned_frame_count(duration)
    extents = (pack.video_latent_time(frames), *hw)
    grid = tuple(max(p, n // p * p) for n, p in zip(extents, arch.patch_size))
    return (int(seed), dtype, (1, arch.latents_dim, *grid),
            (pack._AUDIO_CHANNELS, pack.audio_latent_time(frames), arch.audio_latents_dim))


def _generate(spec):
    start = perf_counter()
    seed, dtype, video, audio = spec
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if dtype == torch.bfloat16:
        tensors = [legacy_bf16_normal(shape, rng) for shape in (video, audio)]
    else:
        tensors = [torch.randn(*shape, device="cpu", dtype=dtype, generator=rng)
                   for shape in (video, audio)]
    return tensors, start, perf_counter()


class _NoiseDraws:
    """Private torch binding for pack only. Never replace process-wide torch.randn."""

    def __init__(self, tensors, seed, verify):
        self.tensors, self.seed, self.verify = tensors, seed, verify

    def __getattr__(self, key):
        return getattr(torch, key)

    def randn(self, *shape, generator, dtype):
        value = self.tensors.pop(0)
        if (tuple(value.shape) != shape or value.dtype != dtype or
                generator.initial_seed() != self.seed % (1 << 64) or
                generator.device.type != "cpu"):
            raise RuntimeError("H3 pack draw signature changed")
        if self.verify:
            if dtype == torch.bfloat16:
                expected = legacy_bf16_normal(shape, generator)
            else:
                expected = torch.randn(*shape, generator=generator, dtype=dtype)
            if not torch.equal(value.view(torch.uint8), expected.view(torch.uint8)):
                raise RuntimeError(f"Noise mismatch at seed={self.seed}, shape={shape}")
        return value


@contextmanager
def prefetch_noise(pipeline, *, enabled=True, verify=False):
    """One context per request. The worker starts *inside* text_encode's timer."""
    stats = dict(used=False, verified=False, generate_ms=0., wait_ms=0., lead_ms=0.,
                 submit_ms=0., queue_ms=0., overlap_ms=0.)
    if not enabled:
        yield stats
        return

    from turbodiffusion.h3.dit import pack, processor

    owner = get_ident()
    original_text = pipeline.text_encode
    original_pack = processor.build_i2va_packed
    if original_pack is not pack.build_i2va_packed:
        raise RuntimeError("Noise prefetch requires the original H3 pack function")
    future = spec = submitted = None

    def encode(*args, **kwargs):
        nonlocal future, spec, submitted
        if get_ident() == owner and submitted is None:
            submitted = perf_counter()
            params = pipeline.params
            spec = _spec(pack, pipeline.dit.model.cfg, float(params["duration_seconds"]),
                         (pipeline.height // 16, pipeline.width // 16),
                         params["seed"], pipeline.dit.dtype)
            future = pool.submit(_generate, spec)
            stats["submit_ms"] = (perf_counter() - submitted) * 1e3
        return original_text(*args, **kwargs)

    def consume(**kwargs):
        nonlocal future
        if get_ident() != owner or future is None:
            return original_pack(**kwargs)
        hw = kwargs.get("canvas_latent_hw")
        if hw is None or spec != _spec(pack, kwargs["arch"], kwargs["duration_seconds"],
                                       hw, kwargs["seed"], kwargs["dtype"]):
            stats["fallback"] = "pack request changed"
            return original_pack(**kwargs)

        needed = perf_counter()
        tensors, started, finished = future.result()
        ready = perf_counter()
        future = None
        stats.update(generate_ms=(finished - started) * 1e3, wait_ms=(ready - needed) * 1e3,
                     lead_ms=(needed - submitted) * 1e3, queue_ms=(started - submitted) * 1e3,
                     overlap_ms=max(0., min(finished, needed) - started) * 1e3,
                     shapes=spec[2:], dtype=str(spec[1]), seed=spec[0])
        # Reuse the pinned pack implementation including its device copies,
        # position IDs and masks. Only its two local randn calls are supplied.
        draws = _NoiseDraws(tensors, spec[0], verify)
        original_draw = pack._pack_noise

        def draw(shape, generator, dtype):
            return draws.randn(*shape, generator=generator, dtype=dtype)

        pack._pack_noise = draw
        try:
            result = original_pack(**kwargs)
        finally:
            pack._pack_noise = original_draw
        if tensors:
            raise RuntimeError("H3 pack did not consume both noise tensors")
        stats.update(used=True, verified=verify)
        return result

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-noise") as pool, \
            patch.object(pipeline, "text_encode", encode), \
            patch.object(processor, "build_i2va_packed", consume):
        yield stats
