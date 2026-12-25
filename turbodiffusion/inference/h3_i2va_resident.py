"""Resident 8-rank H3 I2VA inference.

The process group, text encoder, DiT, image encoder and VAE decoders are
constructed once and reused for every request.  This is the low-risk resident
baseline; streaming export and fused BW1000 kernels are layered on separately.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.func import functional_call
from PIL import Image, ImageOps
from transformers import AutoProcessor

from turbodiffusion.h3.components import load_vae_module
from turbodiffusion.h3.dit.processor import H3DiTProcessor
from turbodiffusion.h3.resolution import delivery_size, model_canvas, parse_aspect
from turbodiffusion.h3.textencoder.encoder import MiniMaxH3Qwen3VLEncoder
from turbodiffusion.h3.textencoder.group import EncoderGroup
from turbodiffusion.h3 import vae as h3_vae
from turbodiffusion.h3.sparse import explicit


def _module_bytes(module) -> int:
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


class _HostTextLayer(nn.Module):
    """Stage one immutable text layer to GPU at a time for resident streaming."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, **kwargs):
        state = {name: tensor.to(hidden.device) for name, tensor in (
            *self.layer.named_parameters(), *self.layer.named_buffers()
        )}
        return functional_call(self.layer, state, (hidden,), kwargs, strict=True)


class ResidentH3Pipeline:
    def __init__(self, cfg: dict, device: torch.device, stack: ExitStack | None = None):
        self.cfg = cfg
        self._stack = stack or ExitStack()
        self.device = device
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.sample_cfg = cfg["sample"]
        self.params = self.sample_cfg
        self.text_cfg = cfg["text_encoder"]
        self.dit_cfg = cfg["dit"]
        self.dit_params = self.dit_cfg
        self.vae_cfg = cfg["vae"]
        self.request_fast = os.environ.get("RESIDENT_REQUEST_FAST", "1") != "0"

        # The reference request-level path uses the mask-only FP16 PV backend
        # and patches explicit.prepare/forward_stationary_fp16 per request.
        if self.request_fast:
            self.dit_cfg["attn_backend"] = "sparge_attn_int8_fp16"
        else:
            requested_backend = os.environ.get("RESIDENT_ATTN_BACKEND")
            if requested_backend:
                self.dit_cfg["attn_backend"] = requested_backend
            elif torch.version.hip is not None and torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx936"):
                self.dit_cfg["attn_backend"] = "sparge_attn_int8_fp16"
        sparse_dir = Path(__file__).resolve().parents[2] / "h3" / "sparse"
        request_dir = Path(__file__).resolve().parents[2] / "h3" / "request"
        reference_tail = request_dir / "libtail52.so"
        tail52 = reference_tail if reference_tail.is_file() else sparse_dir / "libbw_sparse_int_fp16_tail52.so"
        if tail52.is_file():
            os.environ.setdefault("BW_SPARSE_INT_TAIL52_SO", str(tail52))
            os.environ.setdefault("RESIDENT_SPARSE_SO", str(tail52))
        self.export_mode = os.environ.get("RESIDENT_EXPORT_MODE", self.vae_cfg.get("export_mode", "legacy"))
        if self.export_mode not in {"legacy", "direct", "stream"}:
            raise ValueError(f"Unknown resident export mode: {self.export_mode}")

        ratio = parse_aspect(self.sample_cfg.get("encode_aspect_ratio") or self.sample_cfg["aspect_ratio"])
        self.height, self.width = model_canvas(
            *ratio,
            resolution=self.sample_cfg.get("resolution", "768p"),
            short_edge=int(self.sample_cfg.get("short_edge", 768)),
        )
        self.user_hw = delivery_size(
            *ratio,
            resolution=self.sample_cfg.get("resolution", "768p"),
            short_edge=int(self.sample_cfg.get("short_edge", 768)),
        )

        # Keep the Qwen TP group on the last four ranks while all eight ranks
        # remain available to the DiT and VAE sequence-parallel groups.
        tp_size = int(self.text_cfg.get("tp_size", 4))
        if tp_size != 4 or self.world != 8:
            raise ValueError("resident H3 validation requires world=8 and text tp_size=4")
        text_ranks = list(range(self.world - tp_size, self.world))
        self.text_root = text_ranks[0]
        self.text = None
        torch.backends.cuda.enable_cudnn_sdp(True)
        text_path = Path(self.text_cfg["model_path"])
        tokenizer_path = text_path if (text_path / "processor_config.json").is_file() else text_path.parent / "processor"
        self.tokenizer = AutoProcessor.from_pretrained(str(tokenizer_path))
        self.text_group = dist.new_group(ranks=text_ranks)
        self.text_placement = {"cuda_bytes": 0, "host_bytes": 0, "host_layers": 0}
        if self.rank in text_ranks:
            group = EncoderGroup(tp_size, text_ranks.index(self.rank), self.text_group)
            self.text = MiniMaxH3Qwen3VLEncoder(
                self.text_cfg["model_path"], device=device, load_model=True, encoder_group=group,
            ).eval()
            core = self.text.text_model
            for module in (core.embed_tokens, core.rotary_emb):
                module.to(device)
                self.text_placement["cuda_bytes"] += _module_bytes(module)
            # Keep only the configured prefix on GPU; remaining immutable layers
            # are staged through functional_call during text encoding. The
            # reference resident path places the full text backbone on GPU on
            # every multi-rank run.
            budget = (int(self.text_cfg.get("gpu_memory_gib", 24)) * (1 << 30)
                      if self.world == 1 else float("inf"))
            for index, layer in enumerate(core.layers):
                size = _module_bytes(layer)
                if self.text_placement["cuda_bytes"] + size <= budget:
                    layer.to(device)
                    self.text_placement["cuda_bytes"] += size
                else:
                    core.layers[index] = _HostTextLayer(layer)
                    self.text_placement["host_bytes"] += size
                    self.text_placement["host_layers"] += 1

        # Respect the configured resident/streaming placement.  The reference
        # BW1000 runner uses the same processor with use_offload=true, while
        # setting it false remains available for a fully GPU-resident run.
        self.dit = H3DiTProcessor(cfg)
        self.dit.setup()

        self.vae = h3_vae.H3VAEProcessor(cfg)
        self.image_encoder = self.vae._load_encoder()
        # The SP8 reference encodes the first frame at 256 before switching to 320 for decode.
        self.vae._configure_tiles(
            self.image_encoder, self.height, self.width, decode=False,
            encoder_tile_size=256 if self.request_fast else None,
        )

        # Load the video decoder once.  The latent temporal length is request
        # dependent, but decoder weights and spatial tile configuration are not.
        dummy = torch.zeros(
            (1, 24, 1, self.height // 16, self.width // 16),
            device=device, dtype=torch.bfloat16,
        )
        self.video, _ = self.vae.prepare_video_decoder(dummy)
        self.audio = None
        self.audio_mean = self.audio_std = None
        if self.rank == 0:
            module = load_vae_module(self.vae.audio_path, "audio", trust_model_code=self.vae.trust)
            self.audio = module.MiniMaxH3AudioVAE.from_pretrained(str(self.vae.audio_path)).to(device).eval()
            self.audio_mean, self.audio_std = h3_vae._stats(self.vae.audio_path)
        self.audio_stats = (self.audio_mean, self.audio_std) if self.rank == 0 else None

        self.sparse_library = os.environ.get("RESIDENT_SPARSE_SO")
        self.use_sparse_candidate = bool(self.sparse_library)
        self.check_sparse = False
        self.checked_sparse_calls = 0
        self.sparse_mismatches = 0
        self.mixed_calls = 0
        if self.sparse_library:
            library = Path(self.sparse_library)
            if not library.is_file():
                raise FileNotFoundError(library)
            stationary = explicit.forward_stationary_fp16

            def candidate(q, k, v, prepared, repair, **kwargs):
                if not self.use_sparse_candidate:
                    return stationary(q, k, v, prepared, repair, **kwargs)
                if self.check_sparse:
                    base_repair = repair.clone()
                    expected = stationary(q, k, v, prepared, base_repair, **kwargs)
                result = stationary(q, k, v, prepared, repair, path=str(library), **kwargs)
                if self.check_sparse:
                    self.checked_sparse_calls += 1
                    if not torch.equal(result, expected) or not torch.equal(repair, base_repair):
                        self.sparse_mismatches += 1
                return result

            self._stack.enter_context(patch.object(explicit, "forward_stationary_fp16", candidate))
        original_forward = explicit.forward

        def counted_forward(*args, **kwargs):
            self.mixed_calls += 1
            return original_forward(*args, **kwargs)

        self._stack.enter_context(patch.object(explicit, "forward", counted_forward))
        dist.barrier(device_ids=[device.index])
        self._closed = False

    def close(self) -> None:
        """Release resident model state without tearing down the process group."""
        if self._closed:
            return
        self._closed = True
        if self.dit is not None:
            self.dit.release()
        if self.vae is not None:
            self.vae.close()
        for name in ("image_encoder", "video", "audio", "text"):
            if hasattr(self, name):
                setattr(self, name, None)
        self.audio_mean = self.audio_std = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def text_encode(self, prompt: str) -> torch.Tensor:
        inputs = self.tokenizer(
            text=[prompt], return_tensors="pt", padding=True, truncation=True,
            max_length=int(self.text_cfg.get("max_length", 4096)),
        )
        ids = inputs["input_ids"][0]
        if "attention_mask" in inputs:
            ids = ids[: int(inputs["attention_mask"][0].sum())]
        if self.rank in range(self.text_root, self.world):
            embeds = self.text._encode(ids).to(self.device, dtype=torch.bfloat16).contiguous()
        else:
            embeds = torch.empty(
                (ids.numel(), int(self.text_cfg.get("text_dim", 5120))),
                device=self.device, dtype=torch.bfloat16,
            )
        dist.broadcast(embeds, src=self.text_root)
        return embeds

    def image_encode(self, path: str) -> tuple[torch.Tensor, tuple[int, int]]:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            pixels = np.asarray(image.convert("RGB").resize(
                (self.width, self.height), Image.Resampling.LANCZOS,
            ))
        # The video VAE encoder uses distributed spatial tiling internally.
        # Every rank must enter encode_images in the same collective order;
        # only the packed conditioning rows are broadcast afterwards.
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            latent = self.image_encoder.encode_images([pixels], use_fp16_latent=True)[0]
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        latent = h3_vae.normalize_latents(
            latent[:, :, :1].float().cpu(), self.vae.video_mean, self.vae.video_std,
        )
        _, channels, temporal, lh, lw = latent.shape
        rows = latent.reshape(1, channels, temporal, lh // 2, 2, lw // 2, 2)
        rows = rows.permute(0, 2, 3, 5, 1, 4, 6).reshape(-1, channels * 4).contiguous()
        rows = rows.to(self.device)
        dist.broadcast(rows, src=0)
        return rows, (int(lh), int(lw))

    def decode_video(self, video_latents: torch.Tensor) -> torch.Tensor:
        z = h3_vae.normalize_latents(
            video_latents.to(torch.bfloat16), self.vae.video_mean, self.vae.video_std, inverse=True,
        )
        return self.vae.decode_video(self.video, z)

    def decode_audio(self, audio_latents: torch.Tensor) -> torch.Tensor:
        z = audio_latents.float().cpu().transpose(1, 2).contiguous()
        z = h3_vae.normalize_latents(z, *self.audio_stats, inverse=True).to(self.device)
        return self.vae.decode_audio(self.audio, z)

    def denoise(self, embeds, rows, latent_hw):
        params, dit = self.params, self.dit_params
        return self.dit.sample_i2va(
            embeds, rows, duration_seconds=float(params["duration_seconds"]),
            short_edge=int(params.get("short_edge", 768)),
            aspect_ratio=params.get("aspect_ratio", "7:4"),
            seed=int(params.get("seed", 0)), steps=int(dit["steps"]),
            video_shift=float(dit["video_shift"]), audio_shift=float(dit["audio_shift"]),
            keyframe_anchors=(0,), canvas_latent_hw=latent_hw,
        )

    def _measure_phase(self, name, fn, phases):
        started = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(self.device)
        phases[name] = time.perf_counter() - started
        return result

    def export(self, mode: str, frames, audio, output: Path) -> dict:
        if mode == "direct":
            from turbodiffusion.h3.fast_export import export_mp4
            details = export_mp4(self.vae, frames, audio, output, user_hw=self.user_hw)
        else:
            self.vae.export(frames, audio, output, user_hw=self.user_hw)
            details = {}
        sync_started = time.perf_counter()
        with (output / "i2va.mp4").open("rb") as stream:
            os.fsync(stream.fileno())
        return {**details, "fsync_seconds": time.perf_counter() - sync_started}

    def stream_video(self, video_latents, audio, output, measure, *, inspect_chunk=None):
        from turbodiffusion.h3.stream_ffmpeg import StreamingMP4
        from turbodiffusion.h3.stream_video_vae import decode_video_to_sink
        with ExitStack() as stack:
            writer = None

            def submit(chunk):
                nonlocal writer
                if writer is None:
                    h, w = chunk.shape[-2:]
                    writer = stack.enter_context(StreamingMP4(
                        self.vae, audio, output, height=h, width=w, user_hw=self.user_hw,
                    ))
                if inspect_chunk is not None:
                    inspect_chunk(chunk)
                writer.submit(chunk)

            metadata = measure("video_decode", lambda: decode_video_to_sink(
                self, video_latents, submit if self.rank == 0 else None,
            ))
            details = {"vae_stream": metadata}
            if self.rank == 0:
                if writer is None:
                    raise RuntimeError("The video VAE did not emit any frames")
                details.update(measure("mp4_export", writer.finish))
            return details

    @torch.no_grad()
    def request(self, image: str, prompt: str, output: Path, *, warmup=False, reference=False) -> list[dict]:
        phases = {}

        def measure(name, fn):
            return self._measure_phase(name, fn, phases)

        torch.cuda.synchronize(self.device)
        dist.barrier(device_ids=[self.device.index])
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        if self.rank == 0:
            output.mkdir()
        embeds = measure("text_encode", lambda: self.text_encode(prompt))
        rows, latent_hw = measure("image_encode", lambda: self.image_encode(image))
        calls_before = self.mixed_calls
        self.use_sparse_candidate = bool(self.sparse_library) and not reference
        self.check_sparse = warmup and self.use_sparse_candidate
        video_latents, audio_latents = measure("dit", lambda: self.denoise(embeds, rows, latent_hw))
        self.check_sparse = False
        calls = self.mixed_calls - calls_before
        if self.dit_cfg["attn_backend"] == "sparge_attn_int8_fp16":
            expected_calls = len(self.dit.model.blocks) * (int(self.dit_params["steps"]) - 1)
            if calls != expected_calls:
                raise RuntimeError(
                    f"Unexpected mixed sparse attention dispatch count on rank {self.rank}: "
                    f"{calls} != {expected_calls}"
                )
        if self.use_sparse_candidate and warmup:
            audit = torch.tensor(
                [self.checked_sparse_calls != calls, self.sparse_mismatches],
                device=self.device, dtype=torch.int32,
            )
            dist.all_reduce(audit)
            if audit.any().item():
                raise RuntimeError(
                    f"Candidate sparse library differs in output or repair selection: {audit.tolist()}"
                )
        if not torch.isfinite(video_latents).all() or not torch.isfinite(audio_latents).all():
            raise RuntimeError("DiT produced non-finite latents")

        export_details = {}
        export_mode = "legacy" if reference else self.export_mode
        frames, audio = None, None

        def valid_audio():
            audio = measure("audio_decode", lambda: self.decode_audio(audio_latents))
            if not torch.isfinite(audio).all() or not audio.abs().any():
                raise RuntimeError("Audio decoder produced invalid waveform")
            return audio

        if export_mode == "stream":
            if self.rank == 0:
                audio = valid_audio()
            export_details = self.stream_video(video_latents, audio, output, measure)
        else:
            frames = measure("video_decode", lambda: self.decode_video(video_latents))
            if self.rank == 0:
                audio = valid_audio()
                export_details = measure(
                    "mp4_export", lambda: self.export(export_mode, frames, audio, output),
                )
        wall = time.perf_counter() - started
        stream_details = None
        if self.rank == 0 and export_mode == "stream":
            stream_details = dict(export_details.get("vae_stream", {}))
            for key, value in export_details.items():
                if key != "vae_stream":
                    stream_details[key] = value
        stats = {
            "rank": self.rank,
            "duration_seconds": float(self.params["duration_seconds"]),
            "precision": "INT8 QK + FP16 PV, channel W8A8 QKV/O, MLP and VAE, LightOp RMS/SwiGLU",
            "mixed_calls": calls,
            "verified_sparse_calls": self.checked_sparse_calls if warmup else 0,
            "sparse_library": self.sparse_library if self.use_sparse_candidate else None,
            "export_mode": export_mode,
            "export_details_seconds": export_details,
            "phases": phases,
            "seconds": phases,
            "wall_seconds": wall,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
        }
        if stream_details is not None:
            stats["stream"] = stream_details
        all_stats = [None] * self.world
        dist.all_gather_object(all_stats, stats)
        return all_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--durations", type=float, nargs="+", default=[5.0, 10.0, 15.0])
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    stack = ExitStack()
    try:
        pipeline = ResidentH3Pipeline(cfg, device, stack)
        if pipeline.rank == 0:
            print("[resident-placement] " + json.dumps(pipeline.text_placement), flush=True)
        if pipeline.rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
        fast = pipeline.request_fast

        def run_request(duration, output, *, warmup=False):
            pipeline.params["duration_seconds"] = duration
            if fast:
                from turbodiffusion.h3.request.optimized import optimized_request
                ranks = optimized_request(pipeline, int(duration), output)
                return ranks[0]
            ranks = pipeline.request(
                cfg["sample"]["image"], cfg["sample"]["prompt"], output, warmup=warmup,
            )
            return ranks[0]

        if args.warmup:
            warmup = args.output / "warmup"
            run_request(args.durations[0], warmup, warmup=True)
            if pipeline.rank == 0:
                import shutil
                shutil.rmtree(warmup)
        for duration in args.durations:
            output = args.output / f"{int(duration)}s"
            result = run_request(duration, output)
            if pipeline.rank == 0:
                (output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
                print("[resident] " + json.dumps(result), flush=True)
        dist.barrier(device_ids=[device.index])
    finally:
        try:
            if "pipeline" in locals():
                pipeline.close()
        finally:
            stack.close()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
