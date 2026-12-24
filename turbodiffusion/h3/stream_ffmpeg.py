"""Feed finalized TurboH3 frame chunks to the resident FFmpeg command."""

import os
from pathlib import Path
from queue import Empty, Full, Queue
import tempfile
from threading import Event, Thread
import time

import torch

from .fast_export import encode_mp4, frame_batches, pack_rgb24, write_wav


_END = object()
_POLL_SECONDS = 0.05


class StreamingMP4:
    """One encoder and a bounded RGB queue, with all child errors propagated."""

    def __init__(self, vae, audio, output_dir, *, height, width, user_hw=None,
                 fps=24, expected_frames=None, queue_depth=2, ffmpeg="ffmpeg"):
        if queue_depth < 1:
            raise ValueError("The RGB queue must hold at least one chunk")
        if expected_frames is not None and expected_frames < 1:
            raise ValueError("The expected frame count must be positive")
        self.vae = vae
        self.audio = audio
        self.output = Path(output_dir) / "i2va.mp4"
        self.height, self.width = height, width
        self.user_hw, self.fps = user_hw, fps
        self.expected_frames = expected_frames
        self.ffmpeg = ffmpeg
        self._queue = Queue(maxsize=queue_depth)
        self._done, self._cancelled = Event(), Event()
        self._process = None
        self._worker = None
        self._wav = None
        self._error = None
        self._closing = False
        self._timings = None
        self._frames = 0
        self._submissions = 0
        self._first_submit = None
        self._last_submit = None
        self._enqueue_seconds = 0.0
        self._pack_seconds = 0.0

    def __enter__(self):
        if self._wav is not None:
            raise RuntimeError("Cannot enter a stream twice")
        self._started = time.perf_counter()
        self._wav = tempfile.TemporaryFile()
        try:
            write_wav(self.vae, self.audio, self._wav)
            self.audio = None
            self._audio_seconds = time.perf_counter() - self._started
            self._worker = Thread(target=self._encode, name="h3-ffmpeg-writer")
            self._worker.start()
        except BaseException:
            self._wav.close()
            raise
        return self

    def _child_ready(self, process):
        self._process = process
        if self._cancelled.is_set():
            self._kill_process()

    def _kill_process(self):
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.kill()
            except ProcessLookupError:
                pass

    def _queued_chunks(self):
        while not self._cancelled.is_set():
            try:
                chunk = self._queue.get(timeout=_POLL_SECONDS)
            except Empty:
                # A child that exited while the queue was empty must never
                # leave a producer waiting for a writer that stopped consuming.
                if self._process.poll() is not None:
                    raise BrokenPipeError("FFmpeg exited before the stream ended")
                continue
            if chunk is _END:
                return
            started = time.perf_counter()
            packed = pack_rgb24(chunk)
            self._pack_seconds += time.perf_counter() - started
            yield packed
        raise RuntimeError("FFmpeg stream cancelled")

    def _encode(self):
        try:
            self._timings = encode_mp4(
                self._queued_chunks(), self._wav, self.output,
                height=self.height, width=self.width, user_hw=self.user_hw,
                fps=self.fps, ffmpeg=self.ffmpeg, on_start=self._child_ready,
            )
        except BaseException as error:
            self._error = error
        finally:
            self._done.set()

    def _raise_worker_error(self):
        if self._error is not None:
            raise RuntimeError(f"Streaming FFmpeg failed: {self._error}") from self._error

    def _put(self, item):
        while True:
            self._raise_worker_error()
            if self._done.is_set():
                raise RuntimeError("FFmpeg finished before all video frames were sent")
            try:
                self._queue.put(item, timeout=_POLL_SECONDS)
                return
            except Full:
                continue

    def submit(self, frames):
        """Queue a CPU uint8 NCTHW chunk after its temporal blending is final."""
        if self._worker is None or self._closing:
            raise RuntimeError("The FFmpeg stream is not accepting frames")
        if (
            frames.dtype != torch.uint8 or frames.device.type != "cpu"
            or frames.ndim != 5 or tuple(frames.shape[:2]) != (1, 3)
            or tuple(frames.shape[-2:]) != (self.height, self.width) or frames.shape[2] < 1
        ):
            raise ValueError("Expected a nonempty CPU uint8 NCTHW chunk with the configured size")
        if self.expected_frames is not None and self._frames + frames.shape[2] > self.expected_frames:
            raise ValueError("Video VAE submitted more frames than expected")
        if self._first_submit is None:
            self._first_submit = time.perf_counter()
        for chunk in frame_batches(frames):
            enqueue_start = time.perf_counter()
            self._put(chunk)
            self._enqueue_seconds += time.perf_counter() - enqueue_start
        self._frames += frames.shape[2]
        self._submissions += 1
        self._last_submit = time.perf_counter()

    def finish(self):
        """Finish muxing, sync the output and report producer/encoder timings."""
        if self._worker is None or self._closing:
            raise RuntimeError("The FFmpeg stream cannot be finished twice")
        if not self._frames or (self.expected_frames is not None and self._frames != self.expected_frames):
            raise RuntimeError(f"FFmpeg received {self._frames} frames, expected {self.expected_frames}")
        self._closing = True
        finish_start = time.perf_counter()
        self._put(_END)
        self._worker.join()
        self._raise_worker_error()
        sync_start = time.perf_counter()
        with self.output.open("rb") as file:
            os.fsync(file.fileno())
        finished = time.perf_counter()
        return {
            **self._timings,
            "prepare_audio_seconds": self._audio_seconds,
            "first_submit_seconds": self._first_submit - self._started,
            "last_submit_seconds": self._last_submit - self._started,
            "enqueue_seconds": self._enqueue_seconds,
            "rgb24_pack_seconds": self._pack_seconds,
            "finish_wait_seconds": sync_start - finish_start,
            "fsync_seconds": finished - sync_start,
            "stream_wall_seconds": finished - self._started,
            "submitted_frames": self._frames,
            "submitted_chunks": self._submissions,
        }

    def __exit__(self, exc_type, exc_value, traceback):
        self._closing = True
        if not self._done.is_set():
            self._cancelled.set()
            self._kill_process()
            self._worker.join()
        self._wav.close()
