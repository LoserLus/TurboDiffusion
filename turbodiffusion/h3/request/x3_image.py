"""Read a fresh first frame on each resident rank during text encoding.

with prefetch_image(p, sample['image'], verify=not idx) as pixels, \
        prefetch_noise(p, verify=not idx) as noise:
    ranks = p.request(sample['image'], sample['prompt'], destination)

No file access occurs on entry. The audit repeats the original CPU preamble
and checks its actual ndarray before the model receives the prefetched pixels.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import os
from threading import get_ident
from time import perf_counter as now
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps


def _read(path, size):
    start = now()
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        decoded = now()
        pixels = np.asarray(rgb.resize(size, Image.Resampling.LANCZOS))
    return pixels, start, decoded, now()


class _Prepared:
    """The three PIL operations already ran. Validate the resident call contract."""

    def __init__(self, pixels):
        self.pixels = pixels

    def convert(self, mode):
        if mode != 'RGB':
            raise RuntimeError('The resident image color mode changed')
        return self

    def resize(self, size, resample):
        if size != self.pixels.shape[1::-1] or resample != Image.Resampling.LANCZOS:
            raise RuntimeError('The resident resize parameters changed')
        return self.pixels


def _encode(pipeline, method, path, pixels, stats, verify):
    # Bind PIL only in this method's private namespace. The resident's RNG,
    # VAE call, normalization, patch layout and broadcast remain unmodified.
    fn = method.__func__
    scope = dict(fn.__globals__)
    if not verify:
        prepared = _Prepared(pixels)
        scope.update(Image=SimpleNamespace(open=lambda _: nullcontext(prepared),
                                           Resampling=Image.Resampling),
                     ImageOps=SimpleNamespace(exif_transpose=lambda image: image))

    def checked_asarray(image):
        value = np.asarray(image)
        if verify:
            if not (value.shape == pixels.shape and value.dtype == pixels.dtype
                    and value.strides == pixels.strides and np.array_equal(value, pixels)):
                raise RuntimeError('Prefetched first frame differs from resident PIL preprocessing')
            stats.update(verified=True, sha256=sha256(pixels).hexdigest())
        elif value is not pixels:
            raise RuntimeError('Unexpected first-frame conversion in resident image_encode')
        stats['used'] = True
        return pixels

    scope['np'] = SimpleNamespace(asarray=checked_asarray)
    private = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    result = private(pipeline, path)
    if not stats['used']:
        raise RuntimeError('Resident image_encode did not consume prefetched pixels')
    return result


@contextmanager
def prefetch_image(pipeline, image=None, *, enabled=True, verify=False):
    """One p.request per context. Pass its image path, or use p.params['image']."""
    stats = dict(used=False, verified=False, decode_ms=0., open_rgb_ms=0., resize_ms=0.,
                 wait_ms=0., lead_ms=0., overlap_ms=0., submit_ms=0., queue_ms=0.)
    if not enabled:
        yield stats
        return

    owner = get_ident()
    text = pipeline.text_encode
    encode = pipeline.image_encode
    source = future = submitted = size = None

    def start(*args, **kwargs):
        nonlocal source, future, submitted, size
        if get_ident() == owner and submitted is None:
            submitted = now()
            source = os.fspath(pipeline.params['image'] if image is None else image)
            size = (pipeline.width, pipeline.height)
            future = pool.submit(_read, source, size)
            stats['submit_ms'] = (now() - submitted) * 1e3
        return text(*args, **kwargs)

    def consume(path):
        nonlocal future
        if get_ident() != owner or future is None:
            return encode(path)
        if source != os.fspath(path) or size != (pipeline.width, pipeline.height):
            stats['fallback'] = 'request path or geometry changed'
            return encode(path)
        need = now()
        pixels, began, decoded, finished = future.result()
        ready = now()
        future = None
        if pixels.dtype != np.uint8 or pixels.shape != (size[1], size[0], 3):
            raise RuntimeError('Unexpected prefetched image layout')
        stats.update(shape=pixels.shape, decode_ms=(finished-began)*1e3,
                     open_rgb_ms=(decoded-began)*1e3, resize_ms=(finished-decoded)*1e3,
                     queue_ms=(began-submitted)*1e3, wait_ms=(ready-need)*1e3,
                     lead_ms=(need-submitted)*1e3,
                     overlap_ms=max(0., min(finished, need)-began)*1e3)
        return _encode(pipeline, encode, path, pixels, stats, verify)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='h3-image') as pool, \
            patch.object(pipeline, 'text_encode', start), \
            patch.object(pipeline, 'image_encode', consume):
        yield stats
