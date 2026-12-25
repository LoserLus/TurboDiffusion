"""BW1000 paired INT8 V packing with a short transpose and guarded channel max."""
from functools import partial

import torch
import triton
import triton.language as tl

from turbodiffusion.h3.sparse.pv_int8 import prepare_int8
from .pv_stationary import _channel_max_partials, _channel_max_reduce


@triton.jit
def _pack_groups(V, Maximum, Codes, Flags, n: tl.constexpr, blocks: tl.constexpr,
                 st: tl.constexpr, sh: tl.constexpr, groups: tl.constexpr):
    # Each group consumes 16 interleaved tokens per channel. This is exactly
    # the two 64-bit operands loaded in one 128-bit LDS read by INT8 PV.
    head, block = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, 16 * groups)
    group_start = tl.program_id(2) * groups
    token = block * 64 + group_start + r % groups + (r // groups) * 4
    c = tl.arange(0, 128)
    v = tl.load(V + head * sh + token[:, None] * st + c[None, :], token[:, None] < n, other=0)
    bad = (v.to(tl.uint16, bitcast=True) & 0x7FFF) > 0x4700
    tile = head * blocks + block
    if groups == 4:
        tl.store(Flags + tile, tl.max(tl.max(bad.to(tl.int32), 1), 0))
    elif tl.max(tl.max(bad.to(tl.int32), 1), 0) != 0:
        tl.atomic_or(Flags + tile, 1)
    vmax = tl.load(Maximum + head * 128 + c)
    gain = 127.0 / tl.maximum(vmax, 2.0 ** -112)
    x = tl.where(bad, 0, v.to(tl.float32)) * gain[None, :]
    bits = tl.inline_asm_elementwise(
        "v_add_f32 $0, 0x4b400000, $1", constraints="=v,v", args=[x],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    out = tl.permute(tl.reshape(bits, (16, groups, 128)), (1, 2, 0))
    col = tl.arange(0, 16)
    row = tl.arange(0, groups * 128)
    tl.store(Codes + tile * 8192 + group_start * 2048 + row[:, None] * 16 + col[None, :],
             tl.reshape(out, (groups * 128, 16)))


def pack(v, *, rows=128, cols=128, groups=4, warps=4, reduce_warps=4):
    _, n, h, width = v.shape
    if width != 128 or v.dtype != torch.bfloat16 or groups not in (1, 2, 4):
        raise ValueError("Expected BF16 [1, N, H, 128] with 1, 2 or 4 groups")
    blocks = triton.cdiv(n, 64)
    tiles = triton.cdiv(n, rows)
    partials = torch.empty((h, tiles, width), device=v.device, dtype=torch.float32)
    maximum = torch.empty((h, width), device=v.device, dtype=torch.float32)
    scales = torch.empty_like(maximum)
    codes = torch.empty((h, blocks * 64, width), device=v.device, dtype=torch.uint8)
    flags = torch.empty((h, blocks), device=v.device, dtype=torch.int32)
    if groups < 4:
        flags.zero_()
    _channel_max_partials[(h, tiles, width // cols)](
        v, partials, n, tiles, *v.stride()[1:3], rows, cols, num_warps=reduce_warps)
    _channel_max_reduce[(h, width // 8)](
        partials, maximum, scales, tiles, triton.next_power_of_2(tiles), num_warps=4)
    _pack_groups[(h, blocks, 4 // groups)](
        v, maximum, codes, flags, n, blocks, *v.stride()[1:3], groups, num_warps=warps)
    return codes, scales, flags


def prepare(q, k, v, mask):
    return prepare_int8(q, k, v, mask, value_packer=pack)


@torch.no_grad()
def benchmark(paths):
    from .pv_stationary import pack_paired_values
    from bench_live_int8 import measure
    import json
    for path in paths:
        v = torch.load(path, map_location="cpu", weights_only=True)[2].cuda().transpose(1, 2)
        fns = {"original": partial(pack_paired_values, v)}
        for rows, cols, rw in [(256, 32, 8), (128, 128, 4), (64, 128, 4), (128, 64, 4)]:
            for groups, warps in [(1, 2), (2, 4), (4, 4), (4, 8)]:
                key = f"{rows}-{cols}-{rw}-{groups}-{warps}"
                fns[key] = partial(pack, v, rows=rows, cols=cols, reduce_warps=rw, groups=groups, warps=warps)
        expected = pack_paired_values(v)
        for name, fn in fns.items():
            if not all(torch.equal(x, y) for x, y in zip(expected, fn())):
                raise ValueError(f"Code, scale or guard mismatch for {name}")
        report = measure(fns, None, 21)
        v[0, 5, 0, 30] = float("nan")
        v[0, -1, 1, 1] = -40000
        v[:, :, 2, 12] = 0
        expected = pack_paired_values(v)
        for name, fn in fns.items():
            if not all(torch.equal(x, y) for x, y in zip(expected, fn())):
                raise ValueError(f"Edge-case mismatch for {name}")
        print(json.dumps({"input": path, "median_ms": {n: x['ms'] for n, x in report.items()}}), flush=True)


if __name__ == "__main__":
    import sys
    benchmark(sys.argv[1:])
