"""TurboDiffusion W8A8 wrappers for H3 DiT projections."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from turbodiffusion.h3.dit.model import MiniMaxH3DiTModel
from turbodiffusion.h3.dit.weight_loader import FP32_PROJECTIONS

FORMAT = "h3_fl2va_turbo_w8a8_128"


def is_mlp_alias_key(key: str) -> bool:
    parts = key.split(".")
    return (
        len(parts) == 5 and parts[0] == "blocks" and parts[1].isdigit()
        and parts[2] == "mlp" and parts[3] in ("w1", "w2")
        and parts[4] in ("int8_weight", "scale")
    )


def is_mlp_tensor_key(key: str) -> bool:
    parts = key.split(".")
    return (
        len(parts) == 5 and parts[0] == "blocks" and parts[1].isdigit()
        and parts[2] == "mlp" and parts[3] in ("fc1", "fc2", "w1", "w2")
        and parts[4] in ("int8_weight", "scale", "weight", "weight_scale")
    )


def apply_turbo_int8(
    model: MiniMaxH3DiTModel, *, quantize: bool, include_mlp: bool = True
) -> int:
    """Wrap H3 projections with the repository block-scaled INT8 Linear.

    ``include_mlp=False`` leaves MLP linears untouched so the caller can install
    the faster per-output-channel LightOp layout instead.
    """
    try:
        from turbodiffusion.ops.core import Int8Linear
    except ImportError as exc:
        raise ImportError("install TurboDiffusion with its CUDA ops to use turbo W8A8") from exc

    count = 0
    targets = [("attn", "qkv_proj", None), ("attn", "out_proj", None)]
    if include_mlp:
        targets += [("mlp", "fc1", "w1"), ("mlp", "fc2", "w2")]
    for block in model.blocks:
        for parent_name, name, alias in targets:
            parent = getattr(block, parent_name)
            original = getattr(parent, name)
            if not isinstance(original, torch.nn.Linear):
                raise TypeError(f"{name} is not an unwrapped Linear: {type(original)}")
            replacement = Int8Linear.from_linear(original, quantize=quantize)
            setattr(parent, name, replacement)
            if alias is not None:
                setattr(parent, alias, replacement)
            count += 1
    return count


def load_fl2va_turbo_int8(
    model: MiniMaxH3DiTModel, path: Path | str, *, rank: int = 0, skip_mlp: bool = False
) -> None:
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if (f.metadata() or {}).get("format") != FORMAT:
            raise ValueError(f"expected {FORMAT} checkpoint: {path}")
    state = load_file(str(path), device="cpu")
    if skip_mlp:
        state = {key: value for key, value in state.items() if not is_mlp_tensor_key(key)}
    required_fp32 = [
        name for name in model.state_dict()
        if name == "rope.inv_freq" or name.startswith(FP32_PROJECTIONS)
    ]
    if any(name in state and state[name].dtype != torch.float32 for name in required_fp32):
        raise ValueError(
            "W8A8 checkpoint lost H3 FP32 tensors; re-export from the full model "
            "with turbodiffusion.inference.export_h3_w8a8"
        )
    incompatible = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in incompatible.missing_keys if not is_mlp_alias_key(k)]
    if skip_mlp:
        missing = [k for k in missing if not is_mlp_tensor_key(k)]
    unexpected = [k for k in incompatible.unexpected_keys if not (skip_mlp and is_mlp_tensor_key(k))]
    if missing or unexpected:
        raise RuntimeError(
            f"turbo W8A8 checkpoint mismatch: missing={missing[:8]} "
            f"unexpected={unexpected[:8]}"
        )
    if rank == 0:
        suffix = " (MLP supplied by channel checkpoint)" if skip_mlp else ""
        print(f"[dit] loaded turbo W8A8 from {path} ({len(state)} tensors){suffix}", flush=True)
