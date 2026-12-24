"""Distributed encode, DMD sample and decode stages, all implemented in this package."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from .utils import load_yaml


def encode(cfg, *, run=None, part="encode"):
    from PIL import Image, ImageOps

    from .resolution import aspect_string, delivery_size, model_canvas, parse_aspect
    from .textencoder.processor import encode_prompt
    from .vae import H3VAEProcessor

    sample = cfg["sample"]
    output = Path(cfg["output_dir"])
    if part in ("encode", "text"):
        embeds = encode_prompt(cfg, sample["prompt"], run=run)
        if dist.get_rank() == 0:
            torch.save({"prompt_embeds": embeds}, output / "prompt_embeds.pt")
        if part == "text":
            return
    with Image.open(sample["image"]) as image:
        source_wh = ImageOps.exif_transpose(image).size
    aspect = sample.get("encode_aspect_ratio") or aspect_string(*source_wh)
    ratio = parse_aspect(aspect)
    short = int(sample.get("short_edge", 768))
    resolution = sample.get("resolution", "768p")
    height, width = model_canvas(*ratio, resolution=resolution, short_edge=short)
    user_hw = delivery_size(*ratio, resolution=resolution, short_edge=short)
    vae = H3VAEProcessor(cfg)
    latent = vae.encode_image(sample["image"], height, width, run=run)
    _, channels, time, lh, lw = latent.shape
    rows = latent.reshape(1, channels, time, lh // 2, 2, lw // 2, 2)
    rows = rows.permute(0, 2, 3, 5, 1, 4, 6).reshape(-1, channels * 4).contiguous()
    if dist.get_rank() == 0:
        torch.save({
            "visual_cond_rows": rows, "keyframe_anchors": [0],
            "latent_hw": [lh, lw], "user_hw": list(user_hw),
        }, output / "visual_cond.pt")


def sample(cfg, *, run=None):
    from .dit.processor import H3DiTProcessor

    output = Path(cfg["output_dir"])
    prompt = torch.load(output / "prompt_embeds.pt", map_location="cpu", weights_only=True)
    visual = torch.load(output / "visual_cond.pt", map_location="cpu", weights_only=True)
    processor = H3DiTProcessor(cfg)
    processor.setup()
    params, dit = cfg["sample"], cfg["dit"]
    def forward():
        return processor.sample_i2va(
            prompt["prompt_embeds"], visual["visual_cond_rows"],
            duration_seconds=float(params.get("duration_seconds", 5)),
            short_edge=int(params.get("short_edge", 768)),
            aspect_ratio=params.get("aspect_ratio", "16:9"),
            seed=int(params.get("seed", 0)), steps=int(dit["steps"]),
            video_shift=float(dit["video_shift"]), audio_shift=float(dit["audio_shift"]),
            keyframe_anchors=tuple(visual.get("keyframe_anchors") or (0,)),
            canvas_latent_hw=tuple(visual["latent_hw"]),
        )

    video, audio = forward() if run is None else run("dit", forward)
    if dist.get_rank() == 0:
        if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
            raise RuntimeError("DiT returned non-finite latents")
        torch.save({"video_latents": video.cpu(), "audio_latents": audio.cpu()}, output / "latents.pt")
    processor.release()


def decode(cfg, *, run=None):
    from .vae import H3VAEProcessor

    output = Path(cfg["output_dir"])
    latent = torch.load(output / "latents.pt", map_location="cpu", weights_only=True)
    visual = torch.load(output / "visual_cond.pt", map_location="cpu", weights_only=True)
    vae = H3VAEProcessor(cfg)
    if run is None:
        frames, audio = vae.decode(latent["video_latents"], latent["audio_latents"])
    else:
        video, z = vae.prepare_video_decoder(latent["video_latents"])
        frames = run("video_decode", lambda: vae.decode_video(video, z))
        del video, z
        torch.cuda.empty_cache()
        audio_args = vae.prepare_audio_decoder(latent["audio_latents"]) if dist.get_rank() == 0 else None
        audio = run("audio_decode", lambda: vae.decode_audio(*audio_args) if audio_args else None)
    if dist.get_rank() == 0:
        if not torch.isfinite(audio).all() or not audio.abs().any():
            raise RuntimeError("Audio VAE returned invalid audio")
        print(f"[media] frames={tuple(frames.shape)} audio={tuple(audio.shape)}", flush=True)
        vae.export(frames, audio, output, user_hw=visual.get("user_hw"))


def measure(phase, forward, *, output, repeats, local):
    timings = []
    world = dist.get_world_size()
    device = torch.device("cuda", local)
    torch.cuda.reset_peak_memory_stats(device)
    result = None
    for i in range(repeats + 1):
        del result
        dist.barrier(device_ids=[local])
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = forward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        value = torch.tensor([elapsed, torch.cuda.max_memory_allocated(device)], device=device, dtype=torch.float64)
        records = torch.empty(world * value.numel(), device=device, dtype=torch.float64)
        dist.all_gather_into_tensor(records, value)
        rank_values = records.reshape(world, -1).tolist()
        timings.append({
            "seconds": max(row[0] for row in rank_values),
            "seconds_per_rank": [row[0] for row in rank_values],
            "peak_allocated_bytes_per_rank": [int(row[1]) for row in rank_values],
        })
        if dist.get_rank() == 0:
            print(f"[bench] {phase} {'warmup' if i == 0 else f'run {i}'} {timings[-1]['seconds']:.6f}s", flush=True)
            data = {"phase": phase, "ranks": world, "warmup": timings[0], "measured": timings[1:]}
            if i:
                data["mean_seconds"] = statistics.mean(row["seconds"] for row in timings[1:])
            (output / f"benchmark_{phase}.json").write_text(json.dumps(data, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "text", "image", "sample", "decode"))
    parser.add_argument("-i", "--config", required=True)
    parser.add_argument("--repeat", type=int, default=0, help="one warmup then this many timed repetitions")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local))
    try:
        output = Path(cfg["output_dir"])
        if dist.get_rank() == 0:
            output.mkdir(parents=True, exist_ok=True)
        dist.barrier(device_ids=[local])

        def run(phase, forward):
            return measure(phase, forward, output=output, repeats=args.repeat, local=local)

        run = run if args.repeat else None
        if args.stage in ("encode", "text", "image"):
            encode(cfg, run=run, part=args.stage)
        else:
            {"sample": sample, "decode": decode}[args.stage](cfg, run=run)
        dist.barrier(device_ids=[local])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
