"""Optional TurboH3 resident-process adapter. Select the measured IDs explicitly."""
import os
from unittest.mock import patch
import torch
import swiglu_fusion
from .h3_swiglu import Fused


class SwigluAB:
    def __init__(self, device, stack, plans):
        if not plans or any(m not in (4848, 9312, 13768) or sid not in range(9)
                            for m, sid in plans.items()):
            raise ValueError("Pass measured row counts and validated variants")
        self.orig = swiglu_fusion.quant_swiglu
        self.fused = Fused(device)
        self.plans = dict(plans)
        self.select(False)
        stack.enter_context(patch.object(swiglu_fusion, "quant_swiglu", self.call))

    def select(self, enabled, verify=False):
        self.enabled = enabled
        self.verify = verify and os.environ.get("H3_PORT_VERIFY_SILU", "0") != "0"
        self.calls = 0
        self.checks = []

    def call(self, gate_up, *, backend="lightop"):
        if not self.enabled or backend != "lightop" or gate_up.shape[-1] != 28672:
            return self.orig(gate_up, backend=backend)
        m = gate_up.numel() // 28672
        if m not in self.plans:
            return self.orig(gate_up, backend=backend)
        q, s = self.fused(gate_up, self.plans[m])
        self.calls += 1
        if self.verify:
            ref, scale = self.orig(gate_up, backend=backend)
            self.checks.append(torch.stack(((ref != q).sum(), (scale.view(torch.int32) != s.view(torch.int32)).sum())))
        return q, s

    def report(self, expected):
        if self.calls != expected or (self.verify and len(self.checks) != expected):
            raise RuntimeError(f"Expected {expected} SwiGLU calls, got {self.calls}")
        count = len(self.checks)
        mismatch = torch.stack(self.checks).sum(dim=0).tolist() if count else [0, 0]
        if any(mismatch):
            raise RuntimeError(f"INT8 / scale differences {mismatch}")
        return dict(calls=self.calls, checked=count, mismatch=mismatch)
