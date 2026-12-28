"""Run the rank-zero H3 audio decoder concurrently with video, using one FFmpeg.

Drop-in for x3_sp8: import late_audio as overlap_export. The existing 'split'
switch enables overlap here, not a second encoder. split=False keeps the
original sequential request with optional RGB conversion. verify=True replays
the same audio latent on the main stream and encodes the same RGB frames for
a byte check *outside* the measured request.

The additive phase 'audio_decode' is exposed wait after video. See
audio_decode_seconds in the diagnostics for the full worker time.
"""
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from queue import Full
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Thread, Timer
from time import perf_counter as now
from unittest.mock import patch

from .x3_export import compare_files, overlap_export as _original

_FRAMES = {5: 124, 10: 243, 15: 362}


def _launch(p, fn, stats):
    """Fence only the audio input and its own stream. Never sync the whole device."""
    import torch
    done = Future()
    cuda = p.device.type == 'cuda'
    inference = torch.is_inference_mode_enabled()
    if cuda:
        # The resident worker runs requests serially and joins the previous
        # audio thread before returning. Keep the input fence per request.
        reuse = (os.getenv("H3_SP8_REUSE_AUDIO_STREAM", "0") == "1"
                 and float(p.params["duration_seconds"]) == 5.0)
        lane = getattr(p, "_sp8_audio_lane_5s", None) if reuse else None
        if lane is None or lane.device != p.device:
            lane = torch.cuda.Stream(device=p.device)
            if reuse:
                p._sp8_audio_lane_5s = lane
        lane.wait_stream(torch.cuda.current_stream(p.device))

    def worker():
        try:
            with ExitStack() as stack:
                stack.enter_context(torch.inference_mode(inference))
                stack.enter_context(torch.no_grad())
                if cuda:
                    stack.enter_context(torch.cuda.device(p.device))
                    stack.enter_context(torch.cuda.stream(lane))
                begin = now()
                audio = fn()
                if cuda:
                    lane.synchronize()
                if (audio.device.type != 'cpu' or not torch.isfinite(audio).all()
                        or not audio.abs().any()):
                    raise RuntimeError('Expected a finite non-silent CPU waveform')
                end = now()
                stats['audio_decode_seconds'] = end - begin
                done.set_result((audio, begin, end))
        except BaseException as error:
            if not done.done():
                done.set_exception(error)

    thread = Thread(target=worker, name='h3-audio-decode', daemon=True)
    thread.start()
    return done, thread


def _late_writer(p, output, chunk, expected, future, ffmpeg, timeout, audit, stats):
    from turbodiffusion.h3.stream_ffmpeg import StreamingMP4
    from turbodiffusion.h3.fast_export import write_wav

    class LateWriter(StreamingMP4):
        """No FFmpeg input is opened until its entire seekable WAV is ready."""

        def __enter__(self):
            self._started = now()
            self._wav = TemporaryFile()
            self.frames_for_check = []
            self._worker = Thread(target=self._wait_and_encode, name='h3-late-wav', daemon=True)
            try:
                self._worker.start()
            except BaseException:
                self._wav.close()
                raise
            return self

        def _wait_and_encode(self):
            try:
                ready = Event()
                future.add_done_callback(lambda _: ready.set())
                while not ready.wait(.05):
                    if self._cancelled.is_set():
                        return
                    if now() - self._started > timeout:
                        raise TimeoutError('Audio decoder did not produce the WAV in time')
                if self._cancelled.is_set():
                    return
                audio, _, _ = future.result()
                begin = now()
                write_wav(self.vae, audio, self._wav)
                self._audio_seconds = now() - begin
                stats['writer_delay_seconds'] = begin - self._started
                stats['queued_before_encode'] = self._queue.qsize()
                super()._encode()
            except BaseException as error:
                self._error = error
            finally:
                self._done.set()

        def _put(self, item):
            # Each queued view represents at least one frame. The queue can
            # hold the entire bounded request plus EOF even with no consumer.
            self._raise_worker_error()
            if self._done.is_set():
                raise RuntimeError('FFmpeg finished before receiving the full request')
            try:
                self._queue.put_nowait(item)
            except Full as error:
                raise RuntimeError('H3 request exceeded its bounded RGB queue') from error
            stats['peak_queued_chunks'] = max(stats['peak_queued_chunks'], self._queue.qsize())

        def submit(self, frames):
            super().submit(frames)
            if audit:
                self.frames_for_check.append(frames)

        def finish(self):
            def abort():
                self._cancelled.set()
                self._kill_process()
            timer = Timer(timeout, abort)
            timer.daemon = True
            timer.start()
            try:
                return super().finish()
            finally:
                timer.cancel()

        def verify_output(self, reference_audio, strict):
            from turbodiffusion.h3.fast_export import encode_mp4, rgb_chunks
            with TemporaryDirectory(prefix='late-audio-check-') as directory, TemporaryFile() as wav:
                write_wav(self.vae, reference_audio, wav)
                reference = Path(directory) / 'original.mp4'
                chunks = (c for frames in self.frames_for_check for c in rgb_chunks(frames))
                encode_mp4(chunks, wav, reference, height=self.height, width=self.width,
                           user_hw=self.user_hw, fps=self.fps, ffmpeg=self.ffmpeg)
                stats.update(compare_files(reference, self.output, self.ffmpeg, strict))
            self.frames_for_check.clear()

    return LateWriter(p.vae, None, output, height=chunk.shape[-2], width=chunk.shape[-1],
                      user_hw=p.user_hw, expected_frames=expected, queue_depth=expected + 1,
                      ffmpeg=ffmpeg)


@contextmanager
def late_audio(p, output, *, enabled=True, rgb=True, split=True, verify=False,
               ffmpeg='ffmpeg', strict=True, timeout=180.):
    """Use around one p.request. Only rank zero needs this context's worker.

    All GPU communication stays on the original video thread. The CPU queue is
    bounded by one request (at most 1.13 GB for 362 frames at 1344x768).
    """
    if not enabled or p.rank != 0 or not split:
        with _original(p, output, enabled=enabled, rgb=rgb, split=False, verify=verify,
                       ffmpeg=ffmpeg, strict=strict) as stats:
            yield stats
        return

    import torch
    from turbodiffusion.h3 import stream_video_vae as video
    if p.export_mode != 'stream' or timeout <= 0:
        raise ValueError('Expected resident stream mode and a positive timeout')
    output = Path(output)
    expected = _FRAMES[float(p.params['duration_seconds'])]
    original_measure = p._measure_phase
    stats = dict(used=False, verified=False, rgb=rgb, split=True, mode='late_audio',
                 late_audio=True, ffmpeg_processes=1, mux_aac_seconds=0., peak_queued_chunks=0)
    latents = thread = future = writer = metadata = None

    def submit(chunk):
        nonlocal writer
        if writer is None:
            writer = stack.enter_context(_late_writer(
                p, output, chunk, expected, future, ffmpeg, timeout, verify, stats))
        writer.submit(chunk)

    def measure(name, fn, phases):
        nonlocal latents, thread, future, metadata
        if name != 'audio_decode':
            value = original_measure(name, fn, phases)
            if name == 'dit':
                latents = value
            return value
        if latents is None or thread is not None:
            raise RuntimeError('Unexpected resident audio/DiT phase order')
        start = now()
        future, thread = _launch(p, fn, stats)
        video_begin = now()
        # Do not use device-wide synchronize here. It would also wait for audio.
        metadata = video.decode_video_to_sink(p, latents[0], submit)
        if p.device.type == 'cuda':
            torch.cuda.current_stream(p.device).synchronize()
        video_done = now()
        if writer is None or writer._frames != expected:
            raise RuntimeError('Video decode did not emit every requested frame')
        # First wait on the request thread, after all video collectives.
        audio, audio_begin, audio_done = future.result(timeout=timeout)
        ready = now()
        phases.update(video_decode=video_done-start, audio_decode=ready-video_done)
        stats.update(audio_wait_seconds=ready-video_done, audio_startup_seconds=video_begin-start,
                     audio_window_seconds=audio_done-start, video_audio_overlap_seconds=max(
                         0., min(audio_done, video_done) - max(audio_begin, video_begin)))
        return audio

    def finish(video_latents, audio, target, measure, *, inspect_chunk=None):
        if (inspect_chunk is not None or Path(target) != output or writer is None
                or video_latents is not latents[0] or audio is not future.result()[0]):
            raise RuntimeError('Unexpected resident stream invocation')
        details = measure('mp4_export', writer.finish)
        stats.update(used=True, video_drain_seconds=details['finish_seconds'])
        for key in ('audio_decode_seconds', 'audio_wait_seconds', 'writer_delay_seconds',
                    'video_audio_overlap_seconds', 'peak_queued_chunks', 'mux_aac_seconds'):
            details[key] = stats[key]
        return dict(details, vae_stream=metadata)

    with ExitStack() as stack:
        rgb_stats = stack.enter_context(_original(p, output, enabled=rgb, rgb=rgb, split=False,
                                                   verify=verify, ffmpeg=ffmpeg, strict=strict))
        stack.enter_context(patch.object(p, '_measure_phase', measure))
        stack.enter_context(patch.object(p, 'stream_video', finish))
        try:
            yield stats
            if not stats['used']:
                raise RuntimeError('Resident request did not reach MP4 output')
            if verify:
                # Bypass only this request's waveform audit wrapper. Re-run the
                # actual resident audio decoder on the original main stream.
                with torch.no_grad():
                    reference = type(p).decode_audio(p, latents[1])
                got = future.result()[0]
                if (reference.shape != got.shape or reference.dtype != got.dtype
                        or not torch.equal(reference.contiguous().view(torch.uint8),
                                           got.contiguous().view(torch.uint8))):
                    raise RuntimeError('Concurrent audio waveform differs from serial decode')
                stats['waveform_exact'] = True
                writer.verify_output(reference, strict)
                stats['verified'] = True
        finally:
            if thread is not None:
                thread.join(timeout=timeout if future.done() else 1.)
                if thread.is_alive():
                    raise TimeoutError('GPU audio decoder did not return. Stop this worker rank.')
    for key in ('rgb_frames', 'rgb_checked_frames'):
        stats[key] = rgb_stats.get(key, 0)
