"""Pack the H3 SP8 Q/K/V exchange directly into a peer-major RCCL payload."""

from dataclasses import dataclass
from functools import wraps
import os
from unittest.mock import patch

import torch
import torch.distributed as dist

from turbodiffusion.h3.ulysses_pack import pack_qkv, unpack_qkv


def _typed_views(payload, code_columns):
    if len(payload) == 2:
        return payload
    (packet,) = payload
    codes = packet[:, :code_columns].view(torch.int8)
    scales = packet[:, code_columns:].view(torch.float32)
    return codes, scales


def _exchange_qkv(sends, receives, group):
    return tuple(
        dist.all_to_all_single(recv, send, group=group, async_op=True)
        for send, recv in zip(sends, receives, strict=True)
    )


@dataclass(slots=True)
class _PendingPackedQKV:
    sends: tuple[torch.Tensor, ...]
    receives: tuple[torch.Tensor, torch.Tensor]
    works: tuple[dist.Work, ...]
    shape: tuple[int, int, int]
    done: bool = False

    def wait(self):
        if self.done:
            raise RuntimeError("Packed Ulysses Q/K/V already awaited")
        for work in self.works:
            work.wait()
        self.done = True
        # Keep the send tensors alive until RCCL has ordered completion on
        # the consumer stream, and retain the receive views through dequant.
        self.sends = ()
        return unpack_qkv(*self.receives, *self.shape)


def _launch_packed(q, k, v, group, sp, *, split, audit_pack):
    tokens, heads, width = q.shape
    local_heads = heads // sp
    scale_columns = 3 * tokens * local_heads
    code_columns = scale_columns * width
    if split:
        sends = (
            torch.empty((sp, code_columns), dtype=torch.int8, device=q.device),
            torch.empty((sp, scale_columns), dtype=torch.float32, device=q.device),
        )
    else:
        # 128 INT8 codes per row followed by the FP32 scale section. Both
        # sections stay aligned and RCCL sees one contiguous uint8 tensor.
        sends = (torch.empty((sp, code_columns + 4 * scale_columns),
                             dtype=torch.uint8, device=q.device),)
    receives = tuple(torch.empty_like(tensor) for tensor in sends)
    codes, scales = _typed_views(sends, code_columns)
    pack_qkv(q, k, v, codes, scales, sp)
    if audit_pack is not None:
        audit_pack(q, k, v, codes, scales)
    works = _exchange_qkv(sends, receives, group)
    return _PendingPackedQKV(
        sends, _typed_views(receives, code_columns), works, (tokens, local_heads, width),
    )


def _supported(q, k, v, state):
    return (
        state.group is not None
        and state.ulysses_degree == 8
        and state.use_quant_comm
        and state.use_async_comm
        and os.environ.get("H3_USE_NCCL_A2A", "1") != "0"
        and q.is_cuda
        and q.ndim == 3
        and q.shape[-1] == 128
        and q.shape[1] % state.ulysses_degree == 0
        and q.numel() > 0
        and all(
            x.shape == q.shape and x.device == q.device and x.dtype == torch.bfloat16
            and x.stride(-1) == 1 and not x.requires_grad for x in (q, k, v)
        )
    )


def install_ulysses_comm(stack, dispatch=None, *, split=False, audit_pack=None):
    """Enable packed SP8 pre-attention communication for this resident run.

    The optional dispatch can choose between baseline and packed launches on
    the same inputs. The optional audit inspects INT8 and FP32 send views
    before they are submitted to RCCL.
    """
    from turbodiffusion.h3 import parallel
    from turbodiffusion.h3.dit import model

    def wrap(original):
        @wraps(original)
        def launch(q, k, v):
            state = parallel.get_parallel_state()
            if not _supported(q, k, v, state):
                return original(q, k, v)
            if dispatch is None:
                return _launch_packed(q, k, v, state.group, state.ulysses_degree,
                                      split=split, audit_pack=audit_pack)
            return dispatch(
                "ulysses_pre_attn",
                lambda: original(q, k, v),
                lambda: _launch_packed(q, k, v, state.group, state.ulysses_degree,
                                       split=split, audit_pack=audit_pack),
            )

        return launch

    for target in (parallel, model):
        original = target.ulysses_pre_attn_launch
        stack.enter_context(patch.object(target, "ulysses_pre_attn_launch", wrap(original)))
