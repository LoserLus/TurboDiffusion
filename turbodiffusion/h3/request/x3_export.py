"""Request-local TurboH3 RGB and audio/export overlap for the resident stream mode.

with overlap_export(pipeline, output_directory, verify=not round_index) as stats:
    ranks = pipeline.request(image, prompt, output_directory)

Only rank zero changes. split=False retains the original single FFmpeg process.
rgb=False retains the original planar host copy. No FFmpeg tuning flags are set.
"""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import perf_counter as now
from unittest.mock import patch


def video_command(ffmpeg, width, height, fps=24, user_hw=None, wav=None):
    """Reproduce fast_export.encode_mp4's command; WAV is optional for the split pass."""
    args = [str(ffmpeg), '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}', '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-']
    if wav is not None:
        args += ['-i', str(wav)]
    args += ['-map', '0:v:0']
    if wav is not None:
        args += ['-map', '1:a:0']
    if user_hw and tuple(user_hw) != (height, width):
        args += ['-vf', f'scale={user_hw[1]}:{user_hw[0]}:flags=bicubic']
    args += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18']
    if wav is not None:
        args += ['-c:a', 'aac']
    return args


def feed(command, chunks, output, on_start=None):
    """Encode once, propagating process errors to the bounded queue's producer."""
    start = now()
    with TemporaryFile() as log, subprocess.Popen(
        [*command, str(output)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
    ) as child:
        ready, pipe, count = now(), 0., 0
        try:
            if on_start:
                on_start(child)
            for chunk in chunks:
                t = now()
                child.stdin.write(chunk)
                pipe += now() - t
                count += 1
            child.stdin.close()
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
        sent = now()
        if child.wait():
            log.seek(0)
            raise RuntimeError(log.read()[-2000:].decode(errors='replace'))
    done = now()
    return dict(ffmpeg_seconds=done-start, start_seconds=ready-start, feed_seconds=sent-ready,
                finish_seconds=done-sent, pipe_write_seconds=pipe, pipe_chunks=count)


def mux(ffmpeg, video, wav, output):
    """Stream-copy H.264. Encode PCM exactly once with the original AAC defaults."""
    with TemporaryDirectory(prefix='.x3-mux-', dir=output.parent) as directory:
        partial = Path(directory) / output.name
        subprocess.run([str(ffmpeg), '-v', 'error', '-y', '-i', str(video), '-i', str(wav),
                        '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', str(partial)],
                       stdin=subprocess.DEVNULL, check=True)
        os.replace(partial, output)


def compare_files(reference, result, ffmpeg='ffmpeg', strict=True):
    """Check the container, both compressed streams, and decoded YUV/PCM independently."""
    hashes = []
    for path in (reference, result):
        row = dict(mp4=sha256(path.read_bytes()).hexdigest())
        for key, codec in [('encoded', ['-c', 'copy']),
                           ('decoded', ['-c:v', 'rawvideo', '-pix_fmt', 'yuv420p',
                                        '-c:a', 'pcm_f32le'])]:
            text = subprocess.check_output(
                [str(ffmpeg), '-nostdin', '-v', 'error', '-i', str(path), '-map', '0:v:0',
                 '-map', '0:a:0', *codec, '-f', 'streamhash', '-hash', 'sha256', '-'], text=True)
            rows = [line.split(',', 2) for line in text.splitlines() if line.strip()]
            if [(index, kind) for index, kind, _ in rows] != [('0', 'v'), ('1', 'a')]:
                raise RuntimeError(f'Expected video and audio hashes in {text!r}')
            for _, kind, digest in rows:
                row[key + '_' + kind] = digest.split('=', 1)[-1]
        hashes.append(row)
    ref, new = hashes
    same = {k: ref[k] == new[k] for k in ref}
    if not all(v for k, v in same.items() if strict or k != 'mp4'):
        raise RuntimeError(f'Export changed the reference output: {same}, {hashes}')
    return dict(equal=same, reference_sha256=ref, output_sha256=new)


def rgb24(part, norm_type='imagenet'):
    """Preserve the pinned VAE's FP32 arithmetic; transfer interleaved RGB once."""
    import torch
    mean, std = {
        'imagenet': ((.485, .456, .406), (.229, .224, .225)),
        'simple': ((.5, .5, .5), (.5, .5, .5)),
        'raw': ((0., 0., 0.), (1., 1., 1.)),
    }[norm_type]
    if part.ndim == 4:
        part = part.unsqueeze(0)
    shape = (1, 3, 1, 1, 1)
    mean = torch.tensor(mean, device=part.device).view(shape)
    std = torch.tensor(std, device=part.device).view(shape)
    value = part.float() * std + mean
    rgb = value.clamp(0, 1).mul(255).round().to(torch.uint8)
    # Keep the sink's NCTHW interface. fast_export.pack_rgb24 permutes back
    # to THWC, where contiguous() and numpy() now require no additional copy.
    return rgb.permute(0, 2, 3, 4, 1).contiguous().cpu().permute(0, 4, 1, 2, 3)


def _writer(p, output, directory, chunk, ffmpeg, verify, stats):
    from turbodiffusion.h3.fast_export import write_wav
    from turbodiffusion.h3.stream_ffmpeg import StreamingMP4, _END

    class SplitWriter(StreamingMP4):
        """Retain the resident writer's queue, backpressure and error cleanup."""
        def __enter__(self):
            self._started = now()
            self.video_path = directory / 'video.mp4'
            self._wav = (directory / 'audio.wav').open('w+b')
            self.audit = []
            try:
                self._worker = Thread(target=self._encode, name='x3-video')
                self._worker.start()
            except BaseException:
                self._wav.close()
                raise
            return self

        def _encode(self):
            try:
                cmd = video_command(self.ffmpeg, self.width, self.height, self.fps, self.user_hw)
                self._timings = feed(cmd, self._queued_chunks(), self.video_path, self._child_ready)
            except BaseException as exc:
                self._error = exc
            finally:
                self.video_done = now()
                self._done.set()

        def submit(self, frames):
            if verify:
                # Hold only the audit request's finalized host tensors until replay.
                self.audit.append(frames)
            super().submit(frames)

        def seal(self):
            if self._closing or not self._frames:
                raise RuntimeError('Expected one nonempty stream')
            self._closing = True
            self._put(_END)
            self.sealed = now()

        def finish_after_audio(self, audio):
            ready = now()
            write_wav(self.vae, audio, self._wav)
            self._wav.flush()
            prepared = now()
            self._worker.join()
            self._raise_worker_error()
            mux_start = now()
            mux(self.ffmpeg, self.video_path, self._wav.name, self.output)
            sync = now()
            with self.output.open('rb') as f:
                os.fsync(f.fileno())
            done = now()
            stats.update(used=True, audio_window_seconds=ready-self.sealed,
                         video_audio_overlap_seconds=max(0., min(ready, self.video_done)-self.sealed),
                         residual_video_seconds=mux_start-prepared, mux_aac_seconds=sync-mux_start,
                         video_drain_seconds=self._timings['finish_seconds'])
            return dict(self._timings, prepare_audio_seconds=prepared-ready,
                        first_submit_seconds=self._first_submit-self._started,
                        last_submit_seconds=self._last_submit-self._started,
                        enqueue_seconds=self._enqueue_seconds, rgb24_pack_seconds=self._pack_seconds,
                        finish_wait_seconds=sync-ready, fsync_seconds=done-sync,
                        stream_wall_seconds=done-self._started,
                        submitted_frames=self._frames, submitted_chunks=self._submissions,
                        mux_aac_seconds=sync-mux_start, residual_video_seconds=mux_start-prepared,
                        video_audio_overlap_seconds=stats['video_audio_overlap_seconds'])

        def check(self, strict):
            from turbodiffusion.h3.fast_export import encode_mp4, rgb_chunks
            ref = directory / 'original.mp4'
            chunks = (chunk for frames in self.audit for chunk in rgb_chunks(frames))
            encode_mp4(chunks, self._wav, ref, height=self.height, width=self.width,
                       user_hw=self.user_hw, fps=self.fps, ffmpeg=self.ffmpeg)
            stats.update(compare_files(ref, self.output, self.ffmpeg, strict))
            self.audit.clear()

    return SplitWriter(p.vae, None, output, height=chunk.shape[-2], width=chunk.shape[-1],
                       user_hw=p.user_hw, ffmpeg=ffmpeg)


@contextmanager
def overlap_export(p, output, *, enabled=True, rgb=True, split=True, verify=False,
                   ffmpeg='ffmpeg', strict=True):
    """One p.request per context. Keep original rank-zero waveform validation.

    The normal video collective begins on rank zero before audio, matching all
    other ranks. GPU work stays on the request thread. Only FFmpeg runs in parallel.
    """
    stats = dict(used=False, split=split, rgb=rgb, verified=False, rgb_checked_frames=0)
    if not enabled or p.rank != 0 or not (rgb or split):
        yield stats
        return
    import torch
    from turbodiffusion.h3 import stream_video_vae as video

    if p.export_mode != 'stream':
        raise ValueError('x3_export requires resident stream mode')
    output = Path(output)
    writer = metadata = latents = None
    original_measure, original_rgb = p._measure_phase, video.pixels_to_uint8
    directory = None

    def convert(part, norm_type='imagenet'):
        packed = rgb24(part, norm_type)
        if verify:
            if not torch.equal(packed, original_rgb(part, norm_type)):
                raise RuntimeError('RGB24 differs from the resident conversion')
            stats['rgb_checked_frames'] += packed.shape[2]
        stats['rgb_frames'] = stats.get('rgb_frames', 0) + packed.shape[2]
        return packed

    def submit(chunk):
        nonlocal writer
        if writer is None:
            writer = stack.enter_context(_writer(p, output, directory, chunk, ffmpeg, verify, stats))
        writer.submit(chunk)

    def measure(name, fn, phases):
        nonlocal metadata, latents
        if name == 'audio_decode':
            if latents is None or writer is not None:
                raise RuntimeError('Unexpected resident phase ordering')
            def decode():
                result = video.decode_video_to_sink(p, latents, submit)
                if writer is None:
                    raise RuntimeError('No RGB frames emitted')
                writer.seal()
                return result
            metadata = original_measure('video_decode', decode, phases)
        value = original_measure(name, fn, phases)
        if name == 'dit':
            latents = value[0]
        return value

    def stream(video_latents, audio, target, measure, *, inspect_chunk=None):
        if (inspect_chunk is not None or target != output or video_latents is not latents
                or writer is None or metadata is None):
            raise RuntimeError('Unexpected resident stream arguments')
        details = measure('mp4_export', lambda: writer.finish_after_audio(audio))
        return dict(details, vae_stream=metadata)

    with ExitStack() as stack:
        if rgb:
            stack.enter_context(patch.object(video, 'pixels_to_uint8', convert))
        if split:
            directory = Path(stack.enter_context(TemporaryDirectory(prefix='x3-video-')))
            stack.enter_context(patch.object(p, '_measure_phase', measure))
            stack.enter_context(patch.object(p, 'stream_video', stream))
        yield stats
        if split:
            if not stats['used']:
                raise RuntimeError('The resident request did not reach split export')
            if verify:
                writer.check(strict)
        else:
            stats['used'] = bool(stats.get('rgb_frames'))
        if rgb and (not stats.get('rgb_frames') or
                    (verify and stats['rgb_frames'] != stats['rgb_checked_frames'])):
            raise RuntimeError('The resident request did not verify all RGB frames')
        stats['verified'] = verify
