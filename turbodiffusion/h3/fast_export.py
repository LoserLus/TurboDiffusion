"""Encode TurboH3 video and waveform directly into a single MP4."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave


def encode_mp4(chunks, wav, output, *, height, width, user_hw=None, fps=24, ffmpeg="ffmpeg",
               on_start=None):
    """Stream bounded RGB24 chunks and the matching WAV through one FFmpeg."""
    started = time.perf_counter()
    output = Path(output)
    with tempfile.TemporaryDirectory(prefix=".ffmpeg-", dir=output.parent) as directory:
        partial = Path(directory) / output.name
        command = [
            str(ffmpeg), "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-i", f"/proc/self/fd/{wav.fileno()}",
            "-map", "0:v:0", "-map", "1:a:0",
        ]
        if user_hw and tuple(user_hw) != (height, width):
            command += ["-vf", f"scale={user_hw[1]}:{user_hw[0]}:flags=bicubic"]
        command += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", str(partial),
        ]
        wav.seek(0)
        with tempfile.TemporaryFile() as error_log, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=error_log, pass_fds=(wav.fileno(),),
        ) as proc:
            send_started = time.perf_counter()
            broken_pipe = False
            pipe_write_seconds = 0.0
            pipe_chunks = 0
            try:
                if on_start is not None:
                    on_start(proc)
                for chunk in chunks:
                    before_write = time.perf_counter()
                    proc.stdin.write(chunk)
                    pipe_write_seconds += time.perf_counter() - before_write
                    pipe_chunks += 1
                proc.stdin.close()
            except BrokenPipeError:
                broken_pipe = True
            except BaseException:
                proc.kill()
                raise
            send_finished = time.perf_counter()
            exit_code = proc.wait()
            if exit_code or broken_pipe:
                error_log.seek(0, os.SEEK_END)
                error_log.seek(max(error_log.tell() - 2000, 0))
                message = error_log.read().decode(errors="replace")
                raise RuntimeError(message or f"FFmpeg closed its input early (exit {exit_code})")
        os.replace(partial, output)
    finished = time.perf_counter()
    return {
        "ffmpeg_seconds": finished - started,
        "start_seconds": send_started - started,
        "feed_seconds": send_finished - send_started,
        "finish_seconds": finished - send_finished,
        "pipe_write_seconds": pipe_write_seconds,
        "pipe_chunks": pipe_chunks,
    }


def write_wav(vae, audio, wav):
    """Write the resident encoder's exact PCM format to a seekable file."""
    if audio is None:
        raise RuntimeError("H3 audio VAE returned no waveform")
    samples = audio.detach().float().cpu()
    if samples.ndim == 3:
        samples = samples[:, 0, :] if samples.shape[1] == 1 else samples[0]
    if samples.ndim == 1:
        samples = samples.unsqueeze(0)
    sample_rate = json.loads((vae.audio_path / "config.json").read_text()).get("sample_rate", 32000)
    pcm = (samples.clamp(-1, 1).numpy() * 32767).astype("int16").T.copy()
    with wave.open(wav, "wb") as stream:
        stream.setnchannels(samples.shape[0])
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())


def frame_batches(frames):
    for start in range(0, frames.shape[2], 8):
        yield frames[:, :, start:start + 8]


def pack_rgb24(frames):
    batch = frames[0].permute(1, 2, 3, 0).contiguous().numpy()
    return memoryview(batch).cast("B")


def rgb_chunks(frames):
    """Yield CPU NCTHW frames in the packed RGB24 format passed to FFmpeg."""
    for batch in frame_batches(frames):
        yield pack_rgb24(batch)


def export_mp4(vae, frames, audio, output_dir, *, user_hw=None, fps=24):
    """Drop-in export for the resident runner. Frames are CPU uint8 NCTHW."""
    started = time.perf_counter()
    with tempfile.TemporaryFile() as wav:
        write_wav(vae, audio, wav)
        audio_seconds = time.perf_counter() - started
        timings = encode_mp4(
            rgb_chunks(frames), wav, Path(output_dir) / "i2va.mp4",
            height=frames.shape[-2], width=frames.shape[-1], user_hw=user_hw, fps=fps,
        )
    return {"prepare_audio_seconds": audio_seconds, **timings}
