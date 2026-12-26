"""Fused BF16 layer-scale plus residual for H3 ViT video decoder tiles.

No model state is captured in the Triton specialization. Keep the BF16
rounding between the two operations. Never update a residual in place.
"""
from contextlib import ExitStack, contextmanager
from types import MethodType
from unittest.mock import patch
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def _scale_residual(X, Y, S, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # All accepted row counts times 2048 are divisible by BLOCK.
    x = tl.load(X + i).to(tl.float32)
    y = tl.load(Y + i).to(tl.float32)
    s = tl.load(S + (i % 2048)).to(tl.float32)
    scaled = (y * s).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + i, (x + scaled).to(tl.bfloat16))


def _eligible(x, y, s):
    return (x.ndim == 3 and x.shape[0] in (1, 2) and x.shape[1:] == (2805, 2048)
            and x.is_cuda and y.shape == x.shape and s.shape == (2048,)
            and x.device == y.device == s.device
            and x.dtype == y.dtype == s.dtype == torch.bfloat16
            and x.is_contiguous() and y.is_contiguous() and s.is_contiguous())


def _launch(x, y, s, block, warps):
    out = torch.empty_like(x)
    _scale_residual[(x.numel() // block,)](
        x, y, s, out, x.numel(), block, num_warps=warps, enable_fp_fusion=False)
    return out


class Residual:
    def __init__(self, verify, block, warps):
        if block not in (512, 1024, 2048) or warps not in (2, 4, 8):
            raise ValueError("Expected BLOCK in 512/1024/2048 and num_warps in 2/4/8")
        self.verify, self.block, self.warps = verify, block, warps
        self.calls = self.fallback = 0
        self.errors = []

    def __call__(self, x, y, s):
        if not _eligible(x, y, s):
            self.fallback += 1
            return x + y * s
        out = _launch(x, y, s, self.block, self.warps)
        self.calls += 1
        if self.verify:
            ref = x + y * s
            self.errors.append((out.view(torch.int16) != ref.view(torch.int16)).sum())
        return out

    def report(self):
        errors = int(torch.stack(self.errors).sum().item()) if self.errors else 0
        return dict(calls=self.calls, checked=len(self.errors), mismatches=errors,
                    fallback=self.fallback, block=self.block, warps=self.warps)


@contextmanager
def residuals(video, *, verify=False, block=2048, warps=4):
    """Scope to a single inference worker/request. Install before optimized_request."""
    model = getattr(video, 'model', video)
    stats = Residual(verify, block, warps)

    def make(layer):
        norm_input = sys.modules[type(layer).__module__]._vit_norm_input
        orig = layer.forward

        def forward(self, hidden_states, rotary_pos_emb=None, pack_info=None):
            if (self.training or torch.is_grad_enabled() or not self.use_scale
                    or hidden_states.ndim != 3 or hidden_states.shape[0] not in (1, 2)
                    or hidden_states.shape[1:] != (2805, 2048)
                    or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda):
                stats.fallback += 2
                return orig(hidden_states, rotary_pos_emb, {} if pack_info is None else pack_info)
            x = hidden_states
            a = self.norm1(norm_input(self.norm1, x)).to(x.dtype)
            u = self.attn(a, rotary_pos_emb, {} if pack_info is None else pack_info)
            x = stats(x, u, self.scale1)
            del a, u
            b = self.norm2(norm_input(self.norm2, x)).to(x.dtype)
            return stats(x, self.ff(b), self.scale2)
        return MethodType(forward, layer)

    with ExitStack() as stack:
        for layer in model.decoder.transformer_blocks:
            stack.enter_context(patch.object(layer, 'forward', make(layer)))
        yield stats


@torch.inference_mode()
def _bench(rounds):
    import json
    import statistics
    from functools import partial

    torch.manual_seed(2281)
    for b in (1, 2):
        x, y = (torch.randn((b, 2805, 2048), device='cuda', dtype=torch.bfloat16)
                for _ in range(2))
        s = torch.randn(2048, device='cuda', dtype=x.dtype)
        assert _eligible(x, y, s)
        arms = {'torch': lambda: x + y * s}
        for block, warps in ((512, 2), (1024, 2), (1024, 4), (2048, 4), (2048, 8)):
            arms[f'b{block}w{warps}'] = partial(_launch, x, y, s, block, warps)
        for sigma in (0.125, 1.0, 17.0):
            x.normal_(std=sigma)
            y.normal_(std=sigma)
            s.uniform_(-1.0, 1.0)
            s[:2] = torch.tensor([-0., 0.], device=s.device, dtype=s.dtype)
            ref = arms['torch']()
            for name, f in arms.items():
                out = f()
                if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                    raise RuntimeError(f"Non-identical BF16 residual at {b=} {sigma=} {name=}")
        pairs = {k: [] for k in arms}
        for r in range(rounds + 6):
            names = list(arms)
            names = names[r % len(names):] + names[:r % len(names)]
            for name in names:
                lo, hi = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                lo.record()
                out = arms[name]()
                hi.record()
                if r >= 6:
                    pairs[name].append((lo, hi))
        torch.cuda.synchronize()
        us = {k:round(statistics.median(a.elapsed_time(z)*1000 for a,z in p), 3)
              for k,p in pairs.items()}
        print(json.dumps(dict(batch=b, us=us, mismatch=0, rounds=rounds)), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--rounds', type=int, default=18)
    _bench(p.parse_args().rounds)
