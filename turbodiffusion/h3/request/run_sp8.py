"""Time different clip lengths on one resident BW1000 SP8 pipeline."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import torch
import torch.distributed as dist
import yaml

from turbodiffusion.h3.dit.pack import aligned_frame_count
from turbodiffusion.inference.h3_i2va_resident import ResidentH3Pipeline
from . import dtk_native
from .optimized import optimized_request, ROOT, LIB


def label_for(seconds):
    return f"{seconds:g}s".replace(".", "p")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


@torch.no_grad()
def bench(args, device):
    cfg = yaml.safe_load(args.config.read_text())
    sample = cfg["sample"]
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 8:
        raise RuntimeError("Expected the eight-card resident SP8 configuration")
    if rank == 0:
        args.out.mkdir()
    dist.barrier(device_ids=[device.index])
    kernels = LIB
    if dtk_native.enabled():
        _, library = dtk_native.load()
        kernels = dict.fromkeys(args.durations, dtk_native.ENTRY)
        if rank == 0:
            print(f"[dtk] {dtk_native.ENTRY} from {library}, INT8 QK/PV, "
                  "internal Top-K without H3 sink protection", flush=True)
    started = time.perf_counter()
    with ExitStack() as stack:
        pipeline = ResidentH3Pipeline(cfg, device, stack)
        if not (pipeline.vae.cfg.get('tile_size') == 320 and
                float(pipeline.dit_params.get('sparge_attn_topk', 0.5)) == 0.5 and
                int(pipeline.dit_params['steps']) == 5):
            raise ValueError('Expected tile 320, Top-K 0.5 and 4 updates')
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        port = None
        if os.environ.get("H3_PORT_ENABLE", "1") != "0":
            import turbodiffusion.h3.port_bw1000  # noqa: F401  register reference module aliases
            from bw1000_port import Session
            port = Session(pipeline, stack)
        result = {
            "cards": world, "topk": 0.5, "kernels": kernels, "seed": sample["seed"],
            "warmup_per_duration": 1, "repeats": args.repeats,
            "durations": args.durations, "setup_seconds": time.perf_counter() - started,
            "resolution": [pipeline.width, pipeline.height], "video_vae_tile": 320,
            "fps": 24, "denoise_updates": int(pipeline.dit_params["steps"]) - 1,
            "requests": [],
        }
        if rank == 0:
            print(f"[setup] {result['setup_seconds']:.3f}s", flush=True)

        def request(duration, round_idx):
            pipeline.params["duration_seconds"] = duration
            tag = "warmup" if round_idx == 0 else f"request-{round_idx}"
            label = f"{label_for(duration)}-{tag}"
            frames = aligned_frame_count(duration)
            info = (port.invoke(optimized_request, duration, args.out / label, warm=round_idx == 0)
                    if port is not None else
                    optimized_request(pipeline, duration, args.out / label))
            if rank == 0:
                submitted = info[0]["export_details_seconds"]["submitted_frames"]
                if submitted != frames:
                    raise RuntimeError(f"{label} sent {submitted} frames, expected {frames}")
                row = {"duration_seconds": duration, "round": round_idx, "label": label,
                       "frames": frames, "wall_seconds": info[0]["wall_seconds"], "ranks": info}
                result["requests"].append(row)
                write_json(args.out / "results.json", result)
                print(f"[{tag if round_idx == 0 else 'request'}] " + json.dumps({
                    **row, "ranks": None, "phases": info[0]["seconds"],
                }), flush=True)

        for duration in args.durations:
            request(duration, 0)
        for i in range(1, args.repeats + 1):
            order = args.durations if i % 2 == 1 else reversed(args.durations)
            for duration in order:
                request(duration, i)
        if rank == 0:
            for duration in args.durations:
                walls = [r["wall_seconds"] for r in result["requests"]
                         if r["round"] > 0 and r["duration_seconds"] == duration]
                print(f"[mean] {duration:g}s {mean(walls):.6f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--durations", nargs="+", type=int, choices=(5, 10, 15), default=[5, 10, 15])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--text-gpu-gib", type=int, default=24)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    if not all(math.isfinite(d) and d > 0 for d in args.durations):
        p.error("durations must be finite and positive")
    if len({label_for(d) for d in args.durations}) != len(args.durations):
        p.error("use distinct durations")
    if os.environ.get("RESIDENT_EXPORT_MODE") != "stream":
        p.error("Expected the streaming encoder")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        bench(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
