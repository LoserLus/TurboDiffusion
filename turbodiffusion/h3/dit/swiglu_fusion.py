"""Bit-compatible DiT SwiGLU and per-token INT8 activation quantization."""
import torch
import torch.nn.functional as F

from .channel_int8 import lightop_gemm, quantize, triton_gemm


def baseline_quant_swiglu(gate_up):
    """Reference with the DiT's BF16 SiLU and multiply round points."""
    gate, up = gate_up.chunk(2, dim=-1)
    activations = F.silu(gate) * up
    return quantize(activations.reshape(-1, activations.shape[-1]))


def quant_swiglu(gate_up, *, backend="lightop"):
    """Keep the produced INT8 rows and FP32 row scales in FC2's layout."""
    if backend == "baseline":
        return baseline_quant_swiglu(gate_up)
    matrix = gate_up.reshape(-1, gate_up.shape[-1]).contiguous()
    if matrix.dtype != torch.bfloat16 or matrix.shape[1] % 2:
        raise ValueError("Expected BF16 gate/up projection with two equal halves")
    if backend != "lightop":
        raise ValueError(f"Unsupported SwiGLU quant backend: {backend}")
    import lightop

    codes, scales = lightop.fuse_silu_mul_quant(matrix)
    if (codes.dtype != torch.int8 or codes.shape != (len(matrix), matrix.shape[1] // 2)
            or scales.dtype != torch.float32 or scales.numel() != len(matrix)):
        raise RuntimeError("Unexpected LightOp SwiGLU quant output")
    return codes, scales.view(-1, 1)


def project_quantized(linear, codes, scale, batch_shape):
    """Call the same W8A8 FC2 implementation after quantization."""
    if linear.backend == "lightop":
        projected = lightop_gemm(codes, linear.weight, scale, linear.weight_scale, linear.chunk)
    elif linear.backend == "triton":
        projected = triton_gemm(codes, linear.weight, scale, linear.weight_scale)
    else:
        raise ValueError(f"Unsupported FC2 backend: {linear.backend}")
    return projected.reshape(*batch_shape, linear.weight.shape[0])


def fused_mlp(mlp, x):
    codes, scales = quant_swiglu(mlp.fc1(x))
    return project_quantized(mlp.fc2, codes, scales, x.shape[:-1])
