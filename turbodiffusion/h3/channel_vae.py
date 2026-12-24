"""Channel INT8 projections and optional native LightOp operators for H3 video VAE."""
from functools import wraps
import sys
from types import MethodType
from unittest.mock import patch

import lightop
import torch
from torch import nn

from turbodiffusion.h3.dit.channel_int8 import ChannelInt8Linear, lightop_gemm, quantize


def projections(model):
    for block in model.decoder.transformer_blocks:
        yield block.attn, "to_qkv"
        yield block.attn, "to_out"
        yield block.ff, "w1"
        yield block.ff, "w2"


class VideoChannelLinear(ChannelInt8Linear):
    def __init__(self, linear):
        weight, scale = quantize(linear.weight.detach())
        super().__init__(weight, scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def from_codes(self, codes, scale, batch_shape):
        y = lightop_gemm(codes, self.weight, scale, self.weight_scale)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*batch_shape, self.out_features)

    def forward(self, x):
        codes, scale = quantize(x.reshape(-1, self.in_features))
        return self.from_codes(codes, scale, x.shape[:-1])


@torch.inference_mode()
def apply_video_vae_channel_w8a8(model):
    targets = list(projections(model))
    if not targets:
        raise ValueError("No video ViT projections found")
    for parent, name in targets:
        layer = getattr(parent, name)
        if (not isinstance(layer, nn.Linear) or layer.weight.dtype != torch.bfloat16 or
                not layer.weight.is_cuda or layer.in_features % 128 or layer.out_features % 128 or
                layer.in_features < 256):
            raise ValueError(f"{name} must be a supported BF16 VAE Linear on GPU")
    for parent, name in targets:
        setattr(parent, name, VideoChannelLinear(getattr(parent, name)).eval())
    return len(targets)


def _swiglu_int8(ff, x):
    y = ff.w1(x).reshape(-1, 2 * ff.w2.in_features)
    codes, scale = lightop.fuse_silu_mul_quant(y)
    return ff.w2.from_codes(codes, scale, x.shape[:-1])


class VideoLightOpRMSNorm(nn.Module):
    def __init__(self, original, device):
        super().__init__()
        self.eps = original.eps
        weight = original.weight
        if weight is None:
            weight = torch.ones(original.normalized_shape, device=device, dtype=torch.bfloat16)
        self.register_buffer("weight", weight.detach().to(torch.bfloat16))

    def forward(self, x):
        shape = x.shape
        rows = x.reshape(-1, shape[-1]).contiguous()
        return lightop.rms_norm(rows, self.weight, self.eps,
                                out=torch.empty_like(rows)).reshape(shape)


def _native_norm_input(original):
    @wraps(original)
    def dispatch(norm, x):
        return x if isinstance(norm, VideoLightOpRMSNorm) else original(norm, x)
    return dispatch


def install_small_ops(model, stack, options):
    """Patch this decoder's blocks for the duration of the decode session."""
    options = set(options)
    if options - {"silu", "rms"}:
        raise ValueError(f"Unknown video LightOp options: {options}")
    blocks = model.decoder.transformer_blocks
    if not len(blocks):
        raise ValueError("No video ViT blocks found")
    counts = {}
    if "silu" in options:
        for block in blocks:
            ff = block.ff
            if (not ff.use_gated or not isinstance(ff.act_fn, nn.SiLU) or
                    not isinstance(ff.w2, VideoChannelLinear)):
                raise ValueError("LightOp SwiGLU+INT8 requires gated SiLU and channel-W8A8 w2")
            stack.enter_context(patch.object(ff, "_forward_impl", MethodType(_swiglu_int8, ff)))
        counts["fused_swiglu_int8"] = len(blocks)
    if "rms" in options:
        # The original ViT normally casts BF16 activations to FP32 before RMSNorm.
        # LightOp accepts BF16 directly and accumulates in FP32.
        modules = {sys.modules[type(blocks[0]).__module__],
                   sys.modules[type(blocks[0].attn).__module__]}
        for module in modules:
            previous = module._vit_norm_input
            stack.enter_context(patch.object(module, "_vit_norm_input", _native_norm_input(previous)))
        count = 0
        for block in blocks:
            device = block.ff.w1.weight.device
            for parent, name in ((block, "norm1"), (block, "norm2"),
                                 (block.attn, "norm_q"), (block.attn, "norm_k")):
                old = getattr(parent, name)
                if not isinstance(old, nn.RMSNorm):
                    raise ValueError(f"{name} is not a VAE RMSNorm")
                stack.enter_context(patch.object(parent, name, VideoLightOpRMSNorm(old, device).eval()))
                count += 1
        counts["rms_norm"] = count
    return counts
