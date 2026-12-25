"""Opt-in TurboH3 video VAE W1 bias + SwiGLU + per-token W8A8.

Install after channel_vae.install_small_ops(..., {'silu', 'rms'}).
The projection itself stays in LightOp, including its BF16 rounding.
"""
import argparse
import json
import statistics
from functools import partial
from types import MethodType
from unittest.mock import patch

import lightop
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from turbodiffusion.h3.dit.channel_int8 import lightop_gemm, quantize
from turbodiffusion.h3.channel_vae import VideoChannelLinear, _swiglu_int8


@triton.jit
def _bias_swiglu(Y, B, Q, S, LUT, D: tl.constexpr, LOOKUP: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, D)
    lo = tl.load(Y + i * (2 * D) + j)
    hi = tl.load(Y + i * (2 * D) + D + j)
    blo = tl.load(B + j)
    bhi = tl.load(B + D + j)
    # Match the BF16 tensor returned by VideoChannelLinear.from_codes.
    gate = (lo.to(tl.float32) + blo.to(tl.float32)).to(tl.bfloat16)
    up = (hi.to(tl.float32) + bhi.to(tl.float32)).to(tl.bfloat16)
    if LOOKUP:
        idx = gate.to(tl.uint16, bitcast=True).to(tl.int32)
        activated = tl.load(LUT + idx)
    else:
        g = gate.to(tl.float32)
        activated = tl.div_rn(g, 1.0 + tl.exp(-g)).to(tl.bfloat16)
    prod = (activated.to(tl.float32) * up.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(prod), axis=0)
    # LightOp emits zero scale and all-zero codes for an exactly zero row.
    denom = tl.where(peak == 0.0, 1.0, peak)
    code = libdevice.rint(prod * tl.div_rn(127.0, denom)).to(tl.int8)
    tl.store(Q + i * D + j, code)
    tl.store(S + i, peak / 127.0)


def silu_table(device):
    """Optional BF16 SiLU table generated once per resident decoder."""
    keys = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
    return torch.nn.functional.silu(keys.view(torch.bfloat16))


def bias_swiglu(y, bias, *, warps=4, table=None):
    m, width = y.shape
    if (width != 16384 or bias.shape != (width,) or not m or
            y.dtype != torch.bfloat16 or bias.dtype != y.dtype or
            not y.is_contiguous() or not bias.is_contiguous() or
            y.device != bias.device or not y.is_cuda):
        raise ValueError("Expected contiguous BF16 W1 [M,16384], bias [16384] on one GPU")
    q = torch.empty((m, width // 2), device=y.device, dtype=torch.int8)
    s = torch.empty((m, 1), device=y.device, dtype=torch.float32)
    _bias_swiglu[(m,)](y, bias, q, s, table, width // 2, table is not None,
                      num_warps=warps, enable_fp_fusion=False)
    return q, s


def _reference(y, bias):
    q, s = lightop.fuse_silu_mul_quant(y + bias)
    return q, s.view(-1, 1)


def _project(linear, x):
    q, s = quantize(x.reshape(-1, linear.in_features))
    return lightop_gemm(q, linear.weight, s, linear.weight_scale)


def _check_linear(linear, width):
    return (isinstance(linear, VideoChannelLinear) and linear.out_features == width
            and linear.bias is not None and linear.bias.dtype == torch.bfloat16
            and linear.bias.shape == (width,) and linear.bias.is_contiguous()
            and linear.bias.is_cuda and linear.weight.device == linear.bias.device)


def install_vae_bias(video_model, stack, dispatch, *, warps=8, lookup=True):
    """Patch only the selected decoder. dispatch(name, baseline, candidate) returns (Q,S)."""
    model = getattr(video_model, "model", video_model)
    blocks = model.decoder.transformer_blocks
    if not len(blocks):
        raise ValueError("No video VAE blocks")
    device = blocks[0].ff.w1.weight.device
    table = silu_table(device) if lookup else None

    def gate_codes(ff, x):
        y = _project(ff.w1, x)
        bias = ff.w1.bias
        return dispatch("vae_bias_w1", lambda: _reference(y, bias),
                        lambda: bias_swiglu(y, bias, warps=warps, table=table))

    def fused(ff, x):
        q, s = gate_codes(ff, x)
        return ff.w2.from_codes(q, s, x.shape[:-1])

    # Optional op_vae_tail can consume these codes before the W2 bias add.
    fused.gate_codes = gate_codes
    for block in blocks:
        ff = block.ff
        if (getattr(ff._forward_impl, "__func__", None) is not _swiglu_int8
                or not _check_linear(ff.w1, 16384) or ff.w1.weight.device != device
                or ff.w2.in_features != 8192 or ff._compile_forward_enabled):
            raise ValueError("Requires LightOp VAE SwiGLU, W1 BF16 bias and eager forward")
    for block in blocks:
        ff = block.ff
        stack.enter_context(patch.object(ff, "_forward_impl", MethodType(fused, ff)))
    return {"vae_bias_w1": len(blocks)}


def _mismatches(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(f"{expected.shape}, {expected.dtype} vs {actual.shape}, {actual.dtype}")
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32}[expected.element_size()]
    return (expected.contiguous().view(bits) != actual.contiguous().view(bits)).count_nonzero().item()


def _bench(arms, iters):
    samples = {k: [] for k in arms}
    names = list(arms)
    for i in range(iters + 6):
        for name in names:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = arms[name]()
            end.record()
            end.synchronize()
            if i >= 6:
                samples[name].append(start.elapsed_time(end))
            del out
        names = names[1:] + names[:1]
    return {k: round(statistics.median(v), 6) for k, v in samples.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2805)
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()
    torch.manual_seed(2309)
    y = torch.empty((args.rows, 16384), device="cuda", dtype=torch.bfloat16)
    b = torch.empty((16384,), device=y.device, dtype=y.dtype)
    lut = silu_table(y.device)
    arms = {"baseline": partial(_reference, y, b)}
    for name, table in (("exp", None), ("lut", lut)):
        for warps in (4, 8):
            arms[f"{name}{warps}"] = partial(bias_swiglu, y, b, warps=warps, table=table)
    bad = set()
    for std in (0.125, 4.0, 1.0):
        y.normal_(std=std)
        b.normal_(std=std / 4)
        y[0].copy_(-b)
        q, s = arms["baseline"]()
        summary = {"std": std, "zero_scale": float(s[0].item()), "mismatches_q_s": {}}
        for name, run in arms.items():
            if name == "baseline":
                continue
            qq, ss = run()
            counts = [_mismatches(q, qq), _mismatches(s, ss)]
            summary["mismatches_q_s"][name] = counts
            if any(counts):
                bad.add(name)
        print(json.dumps(summary), flush=True)
    medians = _bench(arms, args.iters)
    print(json.dumps({"shape": list(y.shape), "median_ms": medians,
                      "inexact": sorted(bad)}), flush=True)
    if len(bad) == len(arms) - 1:
        raise RuntimeError("No bit-exact bias + SwiGLU candidate")


if __name__ == "__main__":
    main()
