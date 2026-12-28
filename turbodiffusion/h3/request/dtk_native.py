"""Opt-in DTK internal Top-K for the resident gfx936 SP8 DiT."""
from functools import lru_cache
import os
from pathlib import Path
import sys

import torch


ENTRY = "spas_sage2_attn_meansim_topk_cuda"


def enabled():
    flag = os.environ.get("H3_SP8_DTK_NATIVE", "0")
    if flag not in ("0", "1"):
        raise ValueError("H3_SP8_DTK_NATIVE must be 0 or 1")
    if flag == "1" and os.environ.get("H3_PORT_MASK", "0") != "0":
        raise ValueError("DTK native Top-K bypasses H3_PORT_MASK. Set H3_PORT_MASK=0.")
    return flag == "1"


@lru_cache(maxsize=1)
def load():
    # The repository ships a different Python package with the same API name.
    root = Path(os.environ.get("H3_DTK_ROOT", "/workspace/spargeattn")).resolve()
    package = root / "spas_sage_attn"
    if not (package / "__init__.py").is_file():
        raise ImportError(f"Missing DTK SpargeAttn at {package}. Set H3_DTK_ROOT.")
    sys.path.insert(0, str(root))
    try:
        import spas_sage_attn as dtk
        if Path(dtk.__file__).resolve().parent != package:
            raise ImportError(f"Expected {package}, already imported {dtk.__file__}")
        from spas_sage_attn import _qattn
    finally:
        sys.path.remove(str(root))
    if not callable(getattr(_qattn, "spas_sage2_int8_meansim_gfx936", None)):
        raise ImportError("DTK SpargeAttn lacks the gfx936 INT8 meansim kernel")
    return getattr(dtk, ENTRY), _qattn.__file__


def attention(op, q, k, v, topk):
    """Convert the SP8 NHD views to HND and return contiguous NHD for Ulysses."""
    if (float(topk) != 0.5 or q.ndim != 3 or q.shape[1:] != (7, 128)
            or q.shape[0] < 128 or not all(x.shape == q.shape and x.device == q.device
                                          and x.dtype == torch.bfloat16 for x in (q, k, v))):
        raise ValueError("Expected SP8 BF16 [tokens, 7, 128] Q/K/V and Top-K 0.5")
    q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v))
    out = op(q, k, v, topk=0.5, is_causal=False, tensor_layout="HND",
             output_dtype=torch.bfloat16, precision="int8")
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise RuntimeError("Unexpected DTK SpargeAttn output")
    return out.squeeze(0).transpose(0, 1).contiguous()
