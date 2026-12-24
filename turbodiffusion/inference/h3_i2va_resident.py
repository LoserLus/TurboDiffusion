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
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from PIL import Image, ImageOps
from transformers import AutoProcessor

from turbodiffusion.h3.components import load_vae_module
from turbodiffusion.h3.dit.processor import H3DiTProcessor
from turbodiffusion.h3.resolution import delivery_size, model_canvas, parse_aspect
from turbodiffusion.h3.textencoder.encoder import MiniMaxH3Qwen3VLEncoder
from turbodiffusion.h3.textencoder.group import EncoderGroup
from turbodiffusion.h3 import vae as h3_vae


def _module_bytes(module) -> int:
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


class ResidentH3Pipeline:
    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.sample_cfg = cfg["sample"]
        self.text_cfg = cfg["text_encoder"]
        self.dit_cfg = cfg["dit"]
        self.vae_cfg = cfg["vae"]

        # BW1000 reference dispatch uses INT8 Q/K with FP16 PV. Keep an
        # explicit environment override for diagnostics, but select the native
        # backend automatically on gfx936 instead of silently falling back to
        # the generic SpargeAttn path.
        requested_backend = os.environ.get("RESIDENT_ATTN_BACKEND")
        if requested_backend:
            self.dit_cfg["attn_backend"] = requested_backend
        elif torch.version.hip is not None and torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx936"):
            self.dit_cfg["attn_backend"] = "sparge_attn_int8_fp16"
        sparse_dir = Path(__file__).resolve().parents[2] / "h3" / "sparse"
        tail52 = sparse_dir / "libbw_sparse_int_fp16_tail52.so"
        if tail52.is_file():
            os.environ.setdefault("BW_SPARSE_INT_TAIL52_SO", str(tail52))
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
        text_path = Path(self.text_cfg["model_path"])
        tokenizer_path = text_path if (text_path / "processor_config.json").is_file() else text_path.parent / "processor"
        self.tokenizer = AutoProcessor.from_pretrained(str(tokenizer_path))
        self.text_group = dist.new_group(ranks=text_ranks)
        if self.rank in text_ranks:
            group = EncoderGroup(tp_size, text_ranks.index(self.rank), self.text_group)
            self.text = MiniMaxH3Qwen3VLEncoder(
                self.text_cfg["model_path"], device=device, load_model=True, encoder_group=group,
            ).eval()
            self.text.load_to_device()

        # Respect the configured resident/streaming placement.  The reference
        # BW1000 runner uses the same processor with use_offload=true, while
        # setting it false remains available for a fully GPU-resident run.
        self.dit = H3DiTProcessor(cfg)
        self.dit.setup()

        self.vae = h3_vae.H3VAEProcessor(cfg)
        self.image_encoder = self.vae._load_encoder()
        self.vae._configure_tiles(self.image_encoder, self.height, self.width, decode=False)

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
        dist.barrier(device_ids=[device.index])

    @torch.no_grad()
    def _text_encode(self, prompt: str) -> torch.Tensor:
        inputs = self.tokenizer(
            text=[prompt], return_tensors="pt", padding=True, truncation=True,
            max_length=int(self.text_cfg.get("max_length", 4096)),
        )
        ids = inputs["input_ids"][0]
        if "attention_mask" in inputs:
            ids = ids[: int(inputs["attention_mask"][0].sum())]
        if self.rank in range(self.text_root, self.world):
            embeds = self.text._encode(ids).detach().to(self.device, dtype=torch.bfloat16).contiguous()
        else:
            embeds = torch.empty(
                (ids.numel(), int(self.text_cfg.get("text_dim", 5120))),
                device=self.device, dtype=torch.bfloat16,
            )
        dist.broadcast(embeds, src=self.text_root)
        return embeds

    @torch.no_grad()
    def _image_encode(self, path: str) -> tuple[torch.Tensor, tuple[int, int]]:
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

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> torch.Tensor:
        z = latent.float().transpose(1, 2).contiguous()
        z = h3_vae.normalize_latents(z, self.audio_mean, self.audio_std, inverse=True).to(self.device)
        audio = self.audio.decode(z)
        if isinstance(audio, tuple):
            audio = audio[0]
        return audio.cpu()

    @torch.no_grad()
    def request(self, image: str, prompt: str, output: Path, duration: float) -> dict:
        output.mkdir(parents=True, exist_ok=False) if self.rank == 0 else None
        dist.barrier(device_ids=[self.device.index])
        phases = {}
        started = time.perf_counter()

        def measure(name, fn):
            begin = time.perf_counter()
            value = fn()
            torch.cuda.synchronize(self.device)
            phases[name] = time.perf_counter() - begin
            return value

        embeds = measure("text_encode", lambda: self._text_encode(prompt))
        rows, latent_hw = measure("image_encode", lambda: self._image_encode(image))
        video_latents, audio_latents = measure("dit", lambda: self.dit.sample_i2va(
            embeds, rows, duration_seconds=float(duration),
            short_edge=int(self.sample_cfg.get("short_edge", 768)),
            aspect_ratio=self.sample_cfg.get("aspect_ratio", "7:4"),
            seed=int(self.sample_cfg.get("seed", 0)), steps=int(self.dit_cfg["steps"]),
            video_shift=float(self.dit_cfg["video_shift"]), audio_shift=float(self.dit_cfg["audio_shift"]),
            keyframe_anchors=(0,), canvas_latent_hw=latent_hw,
        ))
        if self.rank == 0:
            torch.save({"video_latents": video_latents.cpu(), "audio_latents": audio_latents.cpu()}, output / "latents.pt")
        if self.export_mode == "stream":
            # Decode audio first because StreamingMP4 writes the WAV before it
            # starts the bounded RGB producer/FFmpeg consumer pipeline.
            audio = measure("audio_decode", lambda: self._decode_audio(audio_latents)) if self.rank == 0 else None
            stream = None
            if self.rank == 0:
                from turbodiffusion.h3.stream_ffmpeg import StreamingMP4
                stream = StreamingMP4(
                    self.vae, audio, output, height=self.height, width=self.width,
                    user_hw=self.user_hw, expected_frames=None,
                )
                stream.__enter__()
            try:
                from turbodiffusion.h3.stream_video_vae import decode_video_to_sink
                details = measure(
                    "video_decode",
                    lambda: decode_video_to_sink(
                        self, video_latents, stream.submit if stream is not None else None
                    ),
                )
                if self.rank == 0:
                    details.update(stream.finish())
            finally:
                if stream is not None and stream._worker is not None and not stream._closing:
                    stream.__exit__(None, None, None)
        else:
            frames = measure("video_decode", lambda: self.vae.decode_video(
                self.video,
                h3_vae.normalize_latents(video_latents.to(torch.bfloat16), self.vae.video_mean, self.vae.video_std, inverse=True),
            ))
            audio = measure("audio_decode", lambda: self._decode_audio(audio_latents)) if self.rank == 0 else None
            if self.rank == 0:
                if not torch.isfinite(frames).all() or not torch.isfinite(audio).all():
                    raise RuntimeError("resident decoder returned non-finite output")
                if self.export_mode == "direct":
                    from turbodiffusion.h3.fast_export import export_mp4
                    export_mp4(self.vae, frames, audio, output, user_hw=self.user_hw)
                else:
                    self.vae.export(frames, audio, output, user_hw=self.user_hw)
        dist.barrier(device_ids=[self.device.index])
        return {"duration_seconds": duration, "wall_seconds": time.perf_counter() - started, "phases": phases}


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
    try:
        pipeline = ResidentH3Pipeline(cfg, device)
        if args.warmup:
            warmup = args.output / "warmup"
            pipeline.request(cfg["sample"]["image"], cfg["sample"]["prompt"], warmup, args.durations[0])
            if pipeline.rank == 0:
                import shutil
                shutil.rmtree(warmup)
        for duration in args.durations:
            output = args.output / f"{int(duration)}s"
            result = pipeline.request(cfg["sample"]["image"], cfg["sample"]["prompt"], output, duration)
            if pipeline.rank == 0:
                (output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
                print("[resident] " + json.dumps(result), flush=True)
        dist.barrier(device_ids=[device.index])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
