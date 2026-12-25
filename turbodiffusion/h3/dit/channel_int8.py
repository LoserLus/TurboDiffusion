"""Per-token activation / per-output-channel INT8 MLP projections for H3."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import triton
import triton.language as tl
from safetensors import safe_open
from safetensors.torch import load_file
from triton.language.extra import libdevice

FORMAT = "turboh3_mlp_int8_channel_v1"


@triton.jit
def _quantize_rows(X, Q, S, K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    value = tl.load(X + row * K + cols, cols < K, other=0).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(value)), 1.0e-8)
    code = libdevice.rint(value * tl.div_rn(127.0, peak)).to(tl.int8)
    tl.store(Q + row * K + cols, code, cols < K)
    tl.store(S + row, peak / 127.0)


def quantize(x: torch.Tensor):
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 activation matrix")
    x = x.contiguous()
    m, k = x.shape
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _quantize_rows[(m,)](x, q, scale, k, triton.next_power_of_2(k), num_warps=4)
    return q, scale


@triton.jit
def _scaled_gemm(A, B, AS, BS, O, M, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    mt = tl.cdiv(M, BM)
    nt = tl.cdiv(N, BN)
    group = pid // (nt * 8)
    first = group * 8
    actual = tl.minimum(mt - first, 8)
    local = pid % (nt * 8)
    mi = first + local % actual
    ni = local // actual
    rows = mi * BM + tl.arange(0, BM)
    cols = ni * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    d = tl.zeros((BM, BN), tl.int32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        a = tl.load(A + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0)
        b = tl.load(B + cols[None, :] * K + k[:, None],
                    (cols[None, :] < N) & (k[None, :] < K), other=0)
        d = tl.dot(a, b, d, out_dtype=tl.int32)
    sa = tl.load(AS + rows, rows < M, other=0)
    sb = tl.load(BS + cols, cols < N, other=0)
    y = d.to(tl.float32) * (sa[:, None] * sb[None, :])
    tl.store(O + rows[:, None] * N + cols[None, :], y,
             (rows[:, None] < M) & (cols[None, :] < N))


def triton_gemm(a, b, sa, sb, tile=(128, 128, 128, 8)):
    m, k = a.shape
    n = b.shape[0]
    bm, bn, bk, warps = tile
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    output = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    _scaled_gemm[grid](a, b, sa, sb, output, m, n, k, bm, bn, bk,
                       num_warps=warps, num_stages=2, matrix_instr_nonkdim=16, kpack=2)
    return output


def lightop_gemm(a, b, sa, sb, chunk=0):
    import lightop

    def run(activation, scale):
        supported, out = lightop.gemm_w8a8_smooth(
            activation, b.t(), scale, sb, None, torch.bfloat16
        )
        if not supported:
            raise RuntimeError(f"LightOp declined INT8 {(activation.shape, b.shape)}")
        if out is None or out.dtype != torch.bfloat16 or out.shape[1] != b.shape[0] or out.shape[0] < activation.shape[0]:
            raise RuntimeError("LightOp returned an invalid INT8 GEMM result")
        return out[:activation.shape[0]]

    if chunk and a.shape[0] > chunk:
        return torch.cat([run(x, scale) for x, scale in zip(a.split(chunk), sa.split(chunk))])
    return run(a, sa)


class ChannelInt8Linear(nn.Module):
    def __init__(self, weight, weight_scale, backend="lightop", chunk=0):
        super().__init__()
        if weight.dtype != torch.int8 or weight_scale.dtype != torch.float32:
            raise TypeError("Expected INT8 weights and FP32 weight scales")
        if weight.ndim != 2 or weight_scale.shape != (weight.shape[0], 1):
            raise ValueError("Weight scale must contain one value per output channel")
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.backend = backend
        self.chunk = chunk

    @classmethod
    def empty_from_linear(cls, linear: nn.Linear, *, device="meta", backend="lightop", chunk=0):
        weight = torch.empty((linear.out_features, linear.in_features), dtype=torch.int8, device=device)
        scale = torch.empty((linear.out_features, 1), dtype=torch.float32, device=device)
        return cls(weight, scale, backend=backend, chunk=chunk)

    def forward(self, x):
        shape = x.shape
        q, scale = quantize(x.reshape(-1, shape[-1]))
        if self.backend == "lightop":
            output = lightop_gemm(q, self.weight, scale, self.weight_scale, self.chunk)
        else:
            output = triton_gemm(q, self.weight, scale, self.weight_scale)
        return output.reshape(*shape[:-1], self.weight.shape[0])


def _channel_targets(model):
    for index, block in enumerate(model.blocks):
        for name, alias in (("fc1", "w1"), ("fc2", "w2")):
            yield index, block.mlp, name, alias


def wrap_channel_mlp(model, *, backend="lightop", chunk=0):
    """Replace DiT MLP linears with empty channel-scaled modules on meta."""
    count = 0
    for _, parent, name, alias in _channel_targets(model):
        old = getattr(parent, name)
        if not isinstance(old, nn.Linear) or old.bias is not None:
            raise ValueError(f"{name} must be an unwrapped bias-free Linear")
        replacement = ChannelInt8Linear.empty_from_linear(
            old, device=old.weight.device, backend=backend, chunk=chunk
        ).eval()
        setattr(parent, name, replacement)
        setattr(parent, alias, replacement)
        count += 1
    return count


def load_channel_mlp(model, path: Path | str, *, device, rank=0, backend="lightop", chunk=0):
    """Load channel-scaled weights into modules prepared by wrap_channel_mlp."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError(f"expected {FORMAT} checkpoint: {path}")
        keys = set(reader.keys())
        expected = 4 * len(model.blocks)
        if len(keys) != expected:
            raise ValueError(f"expected {expected} channel tensors, found {len(keys)}")
        for index, parent, name, _ in _channel_targets(model):
            key = f"blocks.{index}.mlp.{name}"
            layer = getattr(parent, name)
            if not isinstance(layer, ChannelInt8Linear):
                raise TypeError(f"{key} was not prepared as a ChannelInt8Linear")
            weight = reader.get_tensor(key + ".weight")
            scale = reader.get_tensor(key + ".weight_scale")
            if weight.shape != tuple(layer.weight.shape) or scale.shape != tuple(layer.weight_scale.shape):
                raise ValueError(f"incompatible channel checkpoint shape for {key}")
            layer.weight = weight.to(device=device)
            layer.weight_scale = scale.to(device=device)
            layer.backend = backend
            layer.chunk = chunk
    if rank == 0:
        print(f"[dit] loaded channel INT8 MLP projections={2 * len(model.blocks)} backend={backend}", flush=True)
    return 2 * len(model.blocks)


def install_channel_mlp(model, path: Path | str, device, *, rank=0, backend="lightop", chunk=0):
    """Prepare and load channel-scaled MLP weights in one call."""
    wrap_channel_mlp(model, backend=backend, chunk=chunk)
    return load_channel_mlp(model, path, device=device, rank=rank, backend=backend, chunk=chunk)

QO_FORMAT = "turboh3_dit_attn_channel_w8a8"


def load_channel_qo(model, path: Path | str, *, device, rank: int = 0, backend: str = "lightop", chunk: int = 0):
    """Replace attention qkv/out projections with per-output-channel INT8 weights."""
    path = Path(path)
    count = 0
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
        if metadata.get("format") != QO_FORMAT:
            raise ValueError(f"expected {QO_FORMAT} checkpoint: {path}")
        for index, block in enumerate(model.blocks):
            for name in ("qkv_proj", "out_proj"):
                key = f"blocks.{index}.attn.{name}"
                old = getattr(block.attn, name)
                weight = reader.get_tensor(key + ".weight")
                scale = reader.get_tensor(key + ".weight_scale")
                out_features, in_features = old.int8_weight.shape
                if weight.shape != (out_features, in_features) or scale.shape != (out_features, 1):
                    raise ValueError(f"incompatible channel QKV/O shape for {key}")
                layer = ChannelInt8Linear(
                    weight.to(device=device), scale.to(device=device),
                    backend=backend, chunk=chunk,
                ).eval()
                layer.in_features = in_features
                layer.out_features = out_features
                layer.bias = None
                setattr(block.attn, name, layer)
                count += 1
    if rank == 0:
        print(f"[dit] loaded channel INT8 QKV/O projections={count} backend={backend}", flush=True)
    return count
