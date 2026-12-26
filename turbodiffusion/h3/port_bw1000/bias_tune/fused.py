"""Packed W8A8 VAE GEMM with a double-rounded bias. For gfx936 only."""
import ctypes as C
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
P, I = C.c_void_p, C.c_int
_launch = C.CDLL(str(ROOT / 'vae_bias.so')).humming_h3_vae_bias
_launch.argtypes = [P]*6 + [I]*5 + [P]
_launch.restype = I


def gemm(a, packed, sa, sb, bias, sid, group):
    """packed is Humming N32 with the original (N,K) metadata. Adds bias exactly once."""
    m, k = a.shape
    n, bk = packed.shape
    if (k != bk or not a.is_cuda or torch.cuda.current_device() != a.device.index
            or a.dtype != torch.int8 or packed.dtype != torch.int8
            or sa.dtype != torch.float32 or sa.numel() != m
            or sb.dtype != torch.float32 or sb.numel() != n
            or bias.dtype != torch.bfloat16 or bias.numel() != n
            or not a.is_contiguous() or any(t.device != a.device or not t.is_contiguous()
                                           for t in (packed, sa, sb, bias))):
        raise ValueError(f'Invalid VAE bias-fusion inputs: {m,n,k}')
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    rc = _launch(a.data_ptr(), packed.data_ptr(), sa.data_ptr(), sb.data_ptr(), bias.data_ptr(),
                 out.data_ptr(), m, n, k, sid, group, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f'HIP failure {rc} for VAE bias-fusion {m,n,k,sid,group}')
    return out


def install(ab, stack, enabled=lambda: True, table=None, stats=None):
    """Install after n32.ProjectionAB() in a private inference process; use its A/B controls."""
    import channel_vae
    from n32 import unpack

    if table is None:
        table = json.loads((ROOT / 'table.json').read_text())
    cls = channel_vae.VideoChannelLinear
    old = cls.from_codes

    def from_codes(layer, codes, scale, batch_shape):
        b, sb, bias = layer.weight, layer.weight_scale, layer.bias
        m = codes.shape[0]
        n, k = b.shape
        shape = f'{m}x{n}x{k}'
        plan = table.get(shape)
        if (not plan or not ab.packed or not enabled() or b.data_ptr() not in ab.weights
                or bias is None or n == 16384):
            return old(layer, codes, scale, batch_shape)
        y = gemm(codes, b, scale, sb, bias, *plan)
        ab.hist[shape] += 1
        if stats is not None:
            stats.counts[shape] += 1
        key = b.data_ptr(), m
        if ab.verify and key not in ab.comparisons:
            ref = ab.orig(codes, unpack(b), scale, sb) + bias
            ab.comparisons[key] = (y.view(torch.int16) != ref.view(torch.int16)).sum()
            if stats is not None:
                stats.checked += 1
        return y.reshape(*batch_shape, layer.out_features)

    stack.enter_context(patch.object(cls, 'from_codes', from_codes))
    return table


class BiasAB:
    """For tune.tuned.Resident. Instantiate as self.bias = BiasAB(self, stack)."""

    def __init__(self, ab, stack, table=None):
        self.ab = ab
        self.select(False)
        self.table = install(ab, stack, lambda: self.enabled, table=table, stats=self)

    def select(self, enabled, verify=False):
        self.enabled = enabled
        self.counts = Counter()
        self.checked = 0

    def report(self):
        expected = {key: self.ab.hist[key] for key in self.table} if self.enabled else {}
        if self.counts != Counter(expected):
            raise RuntimeError(f'Unexpected fused VAE bias call counts {self.counts} vs {expected}')
        return dict(calls=sum(self.counts.values()), counts=dict(self.counts), checked=self.checked)
