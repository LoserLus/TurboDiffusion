"""Opt-in CPU-only streaming experiments for one resident pipeline per process.

Install before request_path, e.g. scope.enter_context(stream_output(p,mode='pipe')).
Mode 'observe' only records metrics. 'pipe' also requests a larger stdin pipe.
'local' uses the original stdin and stages the compressed MP4 on local storage.
'both' combines these changes. 'off' is an untouched reference. All modes keep
the original FFmpeg invocation, RGB blocks, WAV, frame order and final fsync.
"""
import fcntl
import os
from pathlib import Path
import resource
import shutil
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def _pipe(fd, requested, stats):
    """Best effort only. Linux can deny growth under per-user page limits."""
    stats.update(pipe_before=None, pipe_after=None, pipe_resize_errno=None)
    if not hasattr(fcntl, 'F_GETPIPE_SZ'):
        return
    try:
        current = fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ)
        stats.update(pipe_before=current, pipe_after=current)
        candidate = requested
        while candidate > current:
            try:
                stats['pipe_after'] = fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, candidate)
                stats['pipe_resize_errno'] = None
                break
            except OSError as exc:
                stats['pipe_resize_errno'] = exc.errno
                candidate //= 2
    except OSError as exc:
        stats['pipe_resize_errno'] = exc.errno


class _Meter:
    """Forward each original write unmodified, recording stalls in the CPU writer."""
    def __init__(self, pipe, stats):
        self.pipe, self.stats = pipe, stats

    def __getattr__(self, key):
        return getattr(self.pipe, key)

    def write(self, buf):
        start = perf_counter()
        size = self.pipe.write(buf)
        elapsed = perf_counter() - start
        if size != memoryview(buf).nbytes:
            raise BrokenPipeError('FFmpeg received a short RGB write')
        s = self.stats
        s['rgb_bytes'] += size
        s['writes'] += 1
        if elapsed > s['longest_write_s']:
            s['longest_write_s'] = elapsed
            s['longest_write_index'] = s['writes']
        if elapsed > .100:
            s['writes_over_100ms'] += 1
            s['time_over_100ms_s'] += elapsed
        return size


def _publish(src, dst):
    # One small compressed file, never the ~1.1 GB raw RGB stream. Avoid exposing
    # a partial MP4 even across filesystems. StreamingMP4.finish performs fsync.
    with TemporaryDirectory(prefix='.ffmpeg-', dir=dst.parent) as folder:
        stage = Path(folder)/dst.name
        shutil.copyfile(src, stage)
        if stage.stat().st_size != src.stat().st_size or not stage.stat().st_size:
            raise OSError('Incomplete encoded MP4 copy')
        os.replace(stage, dst)


@contextmanager
def stream_output(p, mode='pipe', *, pipe_bytes=1 << 20, local_dir='/tmp'):
    """No affinity/thread changes, since they can change x264's automatic settings.

    Each rank-zero request returns telemetry in
    ranks[0]['export_details_seconds']['stream_cpu']. The context yields a list
    of these dictionaries too. Use a fresh pipeline context for each process.
    """
    if mode not in ('observe','pipe','local','both','off'):
        raise ValueError('Unknown stream output mode')
    if not isinstance(pipe_bytes,int) or not 0 < pipe_bytes <= 1 << 20:
        raise ValueError('pipe_bytes must be in [1, 1048576]')
    reports = []
    if mode == 'off' or p.rank != 0:
        yield reports
        return
    if p.export_mode != 'stream':
        raise ValueError('Expected stream export mode')
    from turbodiffusion.h3 import stream_ffmpeg
    native = stream_ffmpeg.encode_mp4
    requested = pipe_bytes if mode in ('pipe','both') else 0
    local = mode in ('local','both')

    def encode(chunks, wav, output, *, on_start=None, **kwargs):
        destination = Path(output)
        details = dict(mode=mode, requested_pipe=requested, writes=0,
                       longest_write_s=0., longest_write_index=0,
                       writes_over_100ms=0, time_over_100ms_s=0.,
                       rgb_bytes=0, publish_s=0.)
        def register(child):
            if on_start is not None:
                on_start(child)
            _pipe(child.stdin.fileno(), requested, details)
            child.stdin = _Meter(child.stdin, details)

        t0 = perf_counter()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        if local:
            with TemporaryDirectory(prefix='sq6-mp4-', dir=local_dir) as folder:
                part = Path(folder)/destination.name
                result = native(chunks, wav, part, on_start=register, **kwargs)
                pub = perf_counter()
                _publish(part, destination)
            details['publish_s'] = perf_counter() - pub
            result['finish_seconds'] += details['publish_s']
            result['ffmpeg_seconds'] = perf_counter() - t0
        else:
            result = native(chunks, wav, destination, on_start=register, **kwargs)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        details.update(child_user_s=after.ru_utime-before.ru_utime,
                       child_system_s=after.ru_stime-before.ru_stime,
                       voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,
                       preemptions=after.ru_nivcsw-before.ru_nivcsw)
        if details['writes'] != result['pipe_chunks']:
            raise RuntimeError('Mismatch in FFmpeg chunk count')
        reports.append(details)
        return dict(result, stream_cpu=details)

    with patch.object(stream_ffmpeg, 'encode_mp4', encode):
        yield reports
