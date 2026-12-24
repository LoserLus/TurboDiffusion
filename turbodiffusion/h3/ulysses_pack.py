"""Fused QKV staging for the H3 sequence-to-head all-to-all."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _amax_combine(left, right):
    return tl.where((left > right) | (left != left), left, right)


@triton.jit
def _ulysses_pack_qkv(
    Q, K, V, Codes, Scales,
    N_ROWS: tl.constexpr, HEADS_PER_PEER: tl.constexpr, HEAD_DIM: tl.constexpr,
    Q_T: tl.constexpr, Q_H: tl.constexpr, K_T: tl.constexpr, K_H: tl.constexpr,
    V_T: tl.constexpr, V_H: tl.constexpr, CODE_PEER: tl.constexpr, SCALE_PEER: tl.constexpr,
    ROW_TILE: tl.constexpr, COL_TILE: tl.constexpr,
):
    peer = tl.program_id(1)
    kind = tl.program_id(2)
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, COL_TILE)
    valid_row = row < N_ROWS
    valid = valid_row[:, None] & (col[None, :] < HEAD_DIM)
    token = row // HEADS_PER_PEER
    head = peer * HEADS_PER_PEER + row % HEADS_PER_PEER
    if kind == 0:
        data = _load_rows(Q, token, head, col, valid, Q_T, Q_H)
    elif kind == 1:
        data = _load_rows(K, token, head, col, valid, K_T, K_H)
    else:
        data = _load_rows(V, token, head, col, valid, V_T, V_H)
    magnitude = tl.where(valid, tl.abs(data), float("-inf"))
    peak = tl.reduce(magnitude, 1, _amax_combine)

    # This is the operation sequence from the resident Inductor quantizer.
    # 127 / peak has different FP32 rounding from (1 / peak) * 127.
    inverse = tl.where(peak > 0.0, (1.0 / peak) * 127.0, 0.0)
    rounded = libdevice.nearbyint(data * inverse[:, None])
    code = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    scale = peak * (1.0 / 127.0)
    packet_row = kind * N_ROWS + row
    code_base = peer * CODE_PEER + packet_row * HEAD_DIM
    tl.store(Codes + code_base[:, None] + col[None, :], code, valid)
    tl.store(Scales + peer * SCALE_PEER + packet_row, scale, valid_row)


@triton.jit
def _load_rows(pointer, token, head, col, valid, TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr):
    offset = token * TOKEN_STRIDE + head * HEAD_STRIDE
    return tl.load(pointer + offset[:, None] + col[None, :], valid, 0).to(tl.float32)


@triton.jit
def _ulysses_unpack_qkv(
    Codes, Scales, Out,
    N_ROWS: tl.constexpr, N_PEERS: tl.constexpr, HEAD_DIM: tl.constexpr,
    CODE_PEER: tl.constexpr, SCALE_PEER: tl.constexpr, ROW_TILE: tl.constexpr, COL_TILE: tl.constexpr,
):
    sender = tl.program_id(1)
    kind = tl.program_id(2)
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, COL_TILE)
    valid_row = row < N_ROWS
    valid = valid_row[:, None] & (col[None, :] < HEAD_DIM)
    packet_row = kind * N_ROWS + row
    code_base = sender * CODE_PEER + packet_row * HEAD_DIM
    code = tl.load(Codes + code_base[:, None] + col[None, :], valid, 0).to(tl.float32)
    scale = tl.load(Scales + sender * SCALE_PEER + packet_row, valid_row, 0)
    out_base = ((kind * N_PEERS + sender) * N_ROWS + row) * HEAD_DIM
    tl.store(Out + out_base[:, None] + col[None, :], code * scale[:, None], valid)


def _check_packet(codes, scales, sp, peer_rows, head_dim):
    if (
        codes.dtype != torch.int8 or scales.dtype != torch.float32
        or codes.device != scales.device or not codes.is_cuda
        or codes.shape != (sp, 3 * peer_rows * head_dim)
        or scales.shape != (sp, 3 * peer_rows)
        or codes.stride(-1) != 1 or scales.stride(-1) != 1
    ):
        raise ValueError("Expected rank-major INT8 codes and FP32 scale regions")


def pack_qkv(q, k, v, send_code, send_scale, sp):
    """Quantize THD inputs directly into destination-rank-major packet regions."""
    tokens, heads, head_dim = q.shape
    if (
        sp <= 0 or tokens <= 0 or heads <= 0 or heads % sp or head_dim <= 0
        or any(
            x.shape != q.shape or x.dtype != torch.bfloat16 or x.device != send_code.device
            or x.stride(-1) != 1 for x in (q, k, v)
        )
    ):
        raise ValueError("Expected same-shape BF16 THD inputs on the packet device")

    local_heads = heads // sp
    peer_rows = tokens * local_heads
    _check_packet(send_code, send_scale, sp, peer_rows, head_dim)
    row_tile = 32
    _ulysses_pack_qkv[(triton.cdiv(peer_rows, row_tile), sp, 3)](
        q, k, v, send_code, send_scale, peer_rows, local_heads, head_dim,
        *q.stride()[:2], *k.stride()[:2], *v.stride()[:2],
        send_code.stride(0), send_scale.stride(0), row_tile, triton.next_power_of_2(head_dim),
        num_warps=4, enable_fp_fusion=False,
    )


def unpack_qkv(recv_code, recv_scale, t_local, h_local, d):
    """Dequantize source-rank-major regions to three contiguous BF16 THD tensors."""
    sp = recv_code.shape[0]
    peer_rows = t_local * h_local
    _check_packet(recv_code, recv_scale, sp, peer_rows, d)
    out = torch.empty((3, sp * t_local, h_local, d), device=recv_code.device, dtype=torch.bfloat16)
    row_tile = 32
    _ulysses_unpack_qkv[(triton.cdiv(peer_rows, row_tile), sp, 3)](
        recv_code, recv_scale, out, peer_rows, sp, d, recv_code.stride(0), recv_scale.stride(0),
        row_tile, triton.next_power_of_2(d), num_warps=4, enable_fp_fusion=False,
    )
    return tuple(out.unbind(0))
