# BW1000 gfx936 humming-das SP8 port

This branch integrates the humming-das based BW1000 SP8 operator package from
`TurboH3-BW1000-SP8-Port` into the resident TurboDiffusion H3 request path.

## Layout

`turbodiffusion/h3/port_bw1000/` is a self-contained overlay of the reference
port:

- `humming-das/`, `tune/`, `silu_tune/`, `bias_tune/`, `overlap/`, `extra/` —
  HiP/DTK kernels and their reference adapters.
- `n32.py` — packed Horner/N32 W8A8 GEMM dispatch, replaces `lightop_gemm` for
  the 344 DiT + video VAE channel projections.
- `bw1000_port.py` — per-process `Session` that installs the port for one serial
  SP8 request.
- `__init__.py` — registers the repository modules under the top-level names the
  reference adapters import (`channel_int8`, `channel_vae`, `swiglu_fusion`,
  `optimized`, `qb_bind`, `qb_mod`, `x3_*`, ...).

`run_sp8.py` creates the session when `H3_PORT_ENABLE` is not `0` and
`optimized.py` routes the streaming writer/encoder checks through the port
(`early` video + independent AAC for 10/15 s).

## Build

Build inside the DTK container with the target features matching the runtime
GPU (on this node `gfx936:sramecc+:xnack-`). The aicc compiler needs
`-mcode-object-version=5`; otherwise its ELF ABI version is rejected with
`hipErrorNoBinaryForGpu` (`no kernel image is available`).

```bash
cd /workspace/TurboDiffusion/turbodiffusion/h3/port_bw1000
bash build_all.sh
```

The build outputs 11 `.so` libraries next to their sources. They are ignored by
the repository's `*.so` rule and must be rebuilt in each container image.

## Environment flags

| Variable | Default | Meaning |
|---|---:|---|
| `H3_PORT_ENABLE` | 1 | Enable the humming-das port. Set 0 to keep the legacy path. |
| `H3_PORT_EARLY` | 1 | 10/15 s use the early video encoder path. |
| `H3_PORT_PACK` | 1 | QKV packet packing fusion. |
| `H3_PORT_GATE` | 1 | Fused gate + norm2 + FC1 input quantization. |
| `H3_PORT_RESIDUAL` | 1 | Fused VAE residual. |
| `H3_PORT_DENSE` | 0 | Dense VAE attention plan; requires exact qualification. |
| `H3_PORT_VERIFY` | 0 | Warm-up bitwise verification. |
| `H3_PORT_VERIFY_SILU` | 0 | Include SwiGLU bitwise comparison in verification. |
| `H3_PORT_MASK` | 0 | Optional top-k mask experiment. |

With `H3_PORT_VERIFY=1` (and default `H3_PORT_VERIFY_SILU=0`), warm-up checks
394 projection keys, 200 gate calls, 600 input-fusion calls, 400 packets and
504 VAE residuals per rank with zero mismatches; SwiGLU still verifies its 200
calls. Enabling `H3_PORT_VERIFY_SILU=1` currently reports differences against
this image's newer LightOp `fuse_silu_mul_quant`.

Defaults `H3_PORT_DENSE` and `H3_PORT_VERIFY` are off in this environment:
the dense VAE kernel does not bitwise-match the SHIPPED torch SDPA version, and
the fused SwiGLU kernel differs by low-order rounding from the shipped LightOp
`fuse_silu_mul_quant` version (placement/coverage checks still run).

## E2E

For a fresh checkout use the [SP8 setup scripts](bw1000_sp8.md). The command below records the original environment.

```bash
docker exec lyl_turbodiffusion_verify_1224 bash -lc '
  cd /workspace/TurboDiffusion
  PYTHONPATH=/workspace/TurboDiffusion:/workspace/test-runtime \
  RESIDENT_EXPORT_MODE=stream H3_PORT_ENABLE=1 \
  torchrun --standalone --nproc_per_node=8 \
    -m turbodiffusion.h3.request.run_sp8 \
    /workspace/test-output/full_stack.yaml \
    /workspace/test-output/humming-port-all-1226 --durations 5 10 15 --repeats 3
'
```

Measured medians (5/10/15 s, 3 formal requests after one warmup each,
1344x768, 24 fps, 4 denoise updates, online top-k 0.5):

| Duration | Wall median | DiT median | Legacy adapted | Reference port enabled |
|---:|---:|---:|---:|---:|
| 5 s | 5.765 s | 3.685 s | 6.121 s | 5.502 s |
| 10 s | 12.492 s | 9.626 s | 13.769 s | 12.306 s |
| 15 s | 21.973 s | 18.167 s | 23.886 s | 21.693 s |

### Comparison against the reference port package

Reference values are the "enabled whole package" medians from
`TurboH3-BW1000-SP8-Port/perf/VALIDATION.md` (3 formal requests after one
warmup per duration).

| Duration | Metric | This branch | Reference enabled | Delta | Reference disabled |
|---:|---|---:|---:|---:|---:|
| 5 s | DiT | 3.685 s | 3.6698 s | +0.015 s (+0.4%) | 4.1261 s |
| 5 s | E2E wall | 5.765 s | 5.5018 s | +0.263 s (+4.8%) | 6.1027 s |
| 10 s | DiT | 9.626 s | 9.5690 s | +0.057 s (+0.6%) | 10.5099 s |
| 10 s | E2E wall | 12.492 s | 12.3060 s | +0.186 s (+1.5%) | 13.6200 s |
| 15 s | DiT | 18.167 s | 18.1718 s | -0.005 s (-0.03%) | 19.5543 s |
| 15 s | E2E wall | 21.973 s | 21.6935 s | +0.280 s (+1.3%) | 23.6783 s |

Stage breakdown (medians):

| Duration | Stage | This branch | Reference enabled |
|---:|---|---:|---:|
| 5 s | video decode | 0.932 s | 0.899 s |
| 5 s | encode tail | 0.828 s | 0.619 s |
| 10 s | video decode | 1.839 s | 1.892 s |
| 10 s | encode tail | 0.704 s | 0.525 s |
| 15 s | video decode | 2.756 s | 2.675 s |
| 15 s | encode tail | 0.711 s | 0.519 s |

DiT is aligned with the enabled reference package. The remaining E2E gap is
mostly the encode tail (~0.19-0.21 s), plus small video-decode differences
(5 s +0.033 s, 10 s -0.053 s, 15 s +0.081 s). `optimized.py` asserts
`ffmpeg_processes == 3` for 10/15 s, so the early-encode path is active; the
residual difference is likely FFmpeg/CPU environment or export bookkeeping and
needs profiling before changing code.

Strict verification command and result (5 s):

```bash
H3_PORT_ENABLE=1 H3_PORT_VERIFY=1 ... run_sp8 ... --durations 5 --repeats 1
```

Per-rank warm-up checks passed with zero mismatches: 394 projection keys,
200 gate calls, 600 input-fusion calls, 400 packets, 504 VAE residuals; SwiGLU
dispatch count verified (bitwise check off by default; see
`H3_PORT_VERIFY_SILU`).

## Open issues

- The 10 s ghosting/quality issue from the baseline branch remains open.
- SwiGLU fused kernel is not bitwise identical to the LightOp version shipped in
  this image; exact warm-up verification fails only at that check.
- Dense VAE attention plan qualification fails against this image's stock SDPA.
