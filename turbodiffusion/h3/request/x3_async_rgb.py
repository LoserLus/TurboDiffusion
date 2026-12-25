"""Request-scoped asynchronous RGB24 for the single-encoder late_audio path.

Enter async_rgb(p) *outside* x3_request.request_path. The main stream produces
interleaved bytes, a private device stream copies them to fresh pinned storage,
and the FFmpeg worker waits for its chunk before taking the first CPU view.
"""
from contextlib import contextmanager
from queue import Full
from threading import get_ident
from time import perf_counter
from unittest.mock import patch


def _rgb_device(part, norm, constants):
    """Same eager FP32 operations as the resident VAE, cast directly to NTHWC."""
    import torch
    if part.ndim == 4:
        part = part.unsqueeze(0)
    if part.ndim != 5 or tuple(part.shape[:2]) != (1, 3):
        raise ValueError('Expected one NCTHW RGB chunk')
    if norm not in constants:
        pair = {
            'imagenet': ((.485, .456, .406), (.229, .224, .225)),
            'simple': ((.5, .5, .5), (.5, .5, .5)),
            'raw': ((0., 0., 0.), (1., 1., 1.)),
        }[norm]
        constants[norm] = tuple(torch.tensor(x, device=part.device).view(1, 3, 1, 1, 1)
                                for x in pair)
    mean, std = constants[norm]
    x = part.float() * std + mean
    # Cast and interleave in the same TensorIterator operation.
    rgb = x.clamp_(0, 1).mul_(255).round_().to(
        dtype=torch.uint8, memory_format=torch.channels_last_3d)
    return rgb.permute(0, 2, 3, 4, 1)


class _Transfer:
    """Pins both allocations until the copy completes, even if writing is cancelled."""
    def __init__(self, device_pixels, host, begin, ready, stats):
        self.device_pixels, self.host = device_pixels, host
        self.begin, self.ready, self.stats = begin, ready, stats
        self.reference = None
        self.complete = False

    def wait(self):
        if self.complete:
            return
        start = perf_counter()
        self.ready.synchronize()
        self.stats['consumer_wait_ms'] += (perf_counter() - start) * 1e3
        self.stats['d2h_ms'] += self.begin.elapsed_time(self.ready)
        if self.reference is not None:
            import torch
            if not torch.equal(self.host, self.reference):
                raise RuntimeError('Asynchronous RGB24 differs from the resident VAE bytes')
            self.stats['rgb_checked_frames'] += self.host.shape[2]
        self.complete = True
        # Each 8-frame view in the queue still owns its pinned storage until
        # pack_rgb24's memoryview has been fully written to FFmpeg.
        self.device_pixels = self.host = self.reference = None
        self.begin = self.ready = None


class _ReadyQueue:
    """Adapt just this LateWriter's queue. Preserve EOF and producer cancellation."""
    def __init__(self, queue):
        self.queue = queue
        self.current = None

    def qsize(self):
        return self.queue.qsize()

    def put_nowait(self, item):
        self.queue.put_nowait(item if self.current is None else (self.current, item))

    def get(self, *args, **kwargs):
        item = self.queue.get(*args, **kwargs)
        if not isinstance(item, tuple):  # stream_ffmpeg._END
            return item
        transfer, batch = item
        transfer.wait()
        return batch


def _bind_writer(writer, pending, verify):
    """The original submit still validates and slices the CPU tensor, without reading it."""
    queue = writer._queue = _ReadyQueue(writer._queue)
    original_submit = writer.submit

    def submit(frames):
        transfer = pending.pop(id(frames), None)
        if transfer is None or transfer.host is not frames or queue.current is not None:
            raise RuntimeError('Missing or reused RGB transfer')
        reference = transfer.reference
        queue.current = transfer
        try:
            original_submit(frames)
        finally:
            queue.current = None
        if verify:
            # The audit MP4 must use the *independent* original pixels, not a
            # second encode of the candidate's (possibly corrupted) buffers.
            writer.frames_for_check[-1] = reference

    writer.submit = submit
    return writer


@contextmanager
def async_rgb(p, *, enabled=True):
    """One resident request per context. Only rank zero and late_audio can activate it."""
    stats = dict(used=False, verified=False, frames=0, chunks=0, bytes=0, rgb_checked_frames=0,
                 d2h_ms=0., consumer_wait_ms=0., alloc_ms=0., submit_ms=0.)
    if not enabled or p.rank != 0:
        yield stats
        return

    import torch
    from turbodiffusion.h3 import stream_video_vae as video
    from . import x3_late_audio as late
    owner = get_ident()
    original = late.late_audio
    factory = late._late_writer

    @contextmanager
    def route(pipeline, output, **kwargs):
        if (pipeline is not p or get_ident() != owner or
                not all(kwargs.get(k, True) for k in ('enabled', 'rgb', 'split'))):
            with original(pipeline, output, **kwargs) as enc:
                yield enc
            return

        verify = kwargs.get('verify', False)
        reference_rgb = video.pixels_to_uint8
        stream = None
        pending, transfers, constants = {}, [], {}

        def convert(part, norm_type='imagenet'):
            nonlocal stream
            if not part.is_cuda or part.device != p.device or get_ident() != owner:
                raise RuntimeError('Expected RGB pixels on the resident rank-zero device')
            start = perf_counter()
            if stream is None:
                stream = torch.cuda.Stream(device=p.device)
            packed = _rgb_device(part, norm_type, constants)
            if not packed.is_contiguous():
                raise RuntimeError('GPU RGB24 output is not interleaved')
            before_alloc = perf_counter()
            host = torch.empty(packed.shape, dtype=packed.dtype, device='cpu', pin_memory=True)
            stats['alloc_ms'] += (perf_counter() - before_alloc) * 1e3
            if not host.is_pinned():
                raise RuntimeError('D2H destination is not pinned')
            frames = host.permute(0, 4, 1, 2, 3)
            begin, ready = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            transfer = _Transfer(packed, frames, begin, ready, stats)
            transfers.append(transfer)
            pending[id(frames)] = transfer
            # Source storage is independent of VAE scratch and kept alive by
            # transfer until the consumer observes ready. No host wait here.
            stream.wait_stream(torch.cuda.current_stream(p.device))
            with torch.cuda.stream(stream):
                begin.record(stream)
                host.copy_(packed, non_blocking=True)
                ready.record(stream)
            stats['submit_ms'] += (perf_counter() - start) * 1e3
            stats['frames'] += frames.shape[2]
            stats['bytes'] += frames.numel()
            stats['chunks'] += 1
            if verify:
                transfer.reference = reference_rgb(part, norm_type)
            return frames

        @contextmanager
        def intercept(*args, **kw):
            # Replace only late_audio's local reference to its RGB context.
            # Patching x3_export.rgb24 alone would let its audit access pinned
            # host bytes before the device event had fired.
            if not kw.get('enabled') or not kw.get('rgb') or kw.get('split'):
                raise RuntimeError('Unexpected nested RGB export mode')
            report = {}
            with patch.object(video, 'pixels_to_uint8', convert):
                yield report
            report.update(rgb_frames=stats['frames'], rgb_checked_frames=stats['rgb_checked_frames'])

        def writer(*args, **kw):
            return _bind_writer(factory(*args, **kw), pending, verify)

        try:
            with patch.object(late, '_original', intercept), patch.object(late, '_late_writer', writer):
                with original(pipeline, output, **kwargs) as enc:
                    enc['async_rgb'] = stats
                    yield enc
            if not transfers or pending or not all(t.complete for t in transfers):
                raise RuntimeError('The encoder did not consume every RGB chunk')
            if verify:
                keys = ('mp4', 'encoded_v', 'encoded_a', 'decoded_v', 'decoded_a')
                if (stats['rgb_checked_frames'] != stats['frames'] or
                        not all(enc['equal'][key] for key in keys)):
                    raise RuntimeError('Asynchronous RGB audit did not match the reference MP4')
            stats.update(used=True, verified=verify)
        finally:
            # Error-only cleanup: an encoder may exit while copies are in flight.
            # Do not release either allocation until its device stream drains.
            if stream is not None and any(not t.complete for t in transfers):
                stream.synchronize()

    with patch.object(late, 'late_audio', route):
        yield stats
