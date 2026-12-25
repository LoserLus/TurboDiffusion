"""Switch TurboH3 DiT attention projections outside requests.

Only these 50 QKV and 50 O projections are changed. The token refiner,
SpargeAttn, and MLP are untouched. Keep one bank per rank. Projection changes
alter activations, so the Top-K policy stays fixed but selected blocks can differ.
"""
from contextlib import contextmanager
from hashlib import sha256

import torch
from safetensors import safe_open

REVISION = "60266aa6c44e2ff371bc6aa89af8437ed9494507"
REPO = "TurboDiffusion/TurboH3-FL2VA-I2VA"
FORMAT = "turboh3_dit_attn_channel_w8a8"
SHAPES = {"qkv_proj": (21504, 5376), "out_proj": (5376, 7168)}
MODES = {"block": (), "qkv": ("qkv_proj",), "out": ("out_proj",), "both": tuple(SHAPES)}
LAYERS = 50


def update_signature(digest, key, codes, scales):
    """Bind the candidate to all block scales and one code per reference block."""
    digest.update(key.encode())
    digest.update(scales.detach().cpu().contiguous().numpy().tobytes())
    digest.update(codes[::128, ::128].detach().cpu().contiguous().numpy().tobytes())


class QOBank:
    """Load an opt-in candidate. No change to the model until set().

    Default caches both layouts (+7.18 GiB/device). low_memory=True keeps
    inactive modules on CPU, moving one pair at a time during set(). Keep
    set() and warm-up outside the measured interval.
    """

    @torch.no_grad()
    def __init__(self, model, path, device, *, low_memory=False, allow_proxy=False,
                 backend="lightop", chunk=0):
        from turbodiffusion.h3.dit.channel_int8 import ChannelInt8Linear
        if len(model.blocks) != LAYERS or backend not in ("lightop", "triton"):
            raise ValueError("Expected TurboH3 50-layer DiT and lightop or triton")
        self.low_memory = low_memory
        self.mode = "block"
        self._pairs = []
        signature = sha256()
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {}
            if (meta.get("format") != FORMAT or meta.get("source_revision") != REVISION
                    or meta.get("source_repo") != REPO or len(reader.keys()) != LAYERS * 4):
                raise ValueError("Incorrect checkpoint for TurboH3 QKV/O")
            self.source = meta.get("source_kind")
            if self.source != "bf16" and not (allow_proxy and self.source == "dequantized_proxy"):
                raise ValueError("Experimental QKV/O requires BF16 source by default")
            for i, block in enumerate(model.blocks):
                for name, (n, k) in SHAPES.items():
                    key = f"blocks.{i}.attn.{name}"
                    old = getattr(block.attn, name)
                    if (old.bias is not None or old.int8_weight.shape != (n, k)
                            or old.int8_weight.dtype != torch.int8 or old.scale.dtype != torch.float32
                            or old.scale.shape != (n // 128, k // 128)):
                        raise ValueError(f"Unexpected reference projection {key}")
                    update_signature(signature, key, old.int8_weight, old.scale)
                    weight = reader.get_tensor(key + ".weight")
                    scale = reader.get_tensor(key + ".weight_scale")
                    if weight.shape != (n, k) or scale.shape != (n, 1):
                        raise ValueError(f"Invalid shapes for {key}")
                    candidate = ChannelInt8Linear(weight, scale, backend, chunk).eval()
                    candidate.in_features, candidate.out_features = k, n
                    candidate.bias = None
                    if not low_memory:
                        candidate.to(device)
                    self._pairs.append((block.attn, name, old, candidate, old.int8_weight.device))
            if signature.hexdigest() != meta.get("block_signature"):
                raise ValueError("Reference W8A8 weights differ from conversion checkpoint")

    def _switch(self, mode):
        for attn, name, old, new, device in self._pairs:
            target = new if name in MODES[mode] else old
            current = getattr(attn, name)
            if self.low_memory:
                # A failed host-to-device copy may leave a partially moved target.
                # Reapply .to(device) also on rollback.
                if current is not target:
                    current.cpu()
                target.to(device)
            if current is not target:
                setattr(attn, name, target)

    @torch.no_grad()
    def set(self, mode):
        if mode not in MODES or not self._pairs:
            raise ValueError("Closed bank or invalid mode. Use block, qkv, out or both.")
        if mode != self.mode:
            try:
                self._switch(mode)
            except Exception:
                self._switch(self.mode)
                raise
            self.mode = mode
        return self

    @contextmanager
    def use(self, mode):
        previous = self.mode
        self.set(mode)
        try:
            yield self
        finally:
            self.set(previous)

    def close(self):
        if self._pairs:
            self.set("block")
            self._pairs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
