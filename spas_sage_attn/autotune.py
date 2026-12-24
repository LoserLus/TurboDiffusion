"""One-device calibration using the BW1000 attention backend."""

import itertools
import os

import torch
from torch import nn
from torch.nn import functional as F

from .core import block_sparse_sage2_attn_cuda, spas_sage2_attn_meansim_cuda


_STATE = ("is_sparse", "cdfthreshd", "simthreshd1", "simthreshd2", "pvthreshd")
_DENSE = (1.0, 1.0, 50.0)


def extract_sparse_attention_state_dict(model, verbose=False):
    """Extract calibration parameters using the upstream checkpoint keys."""
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, SparseAttentionMeansim):
            prefix = name + "." if name else ""
            result.update({prefix + key: value.detach().clone() for key, value in module.state_dict().items()
                           if key in _STATE})
            if verbose:
                print(f"Extracted {prefix or '<root>'} sparse attention calibration")
    return result


def load_sparse_attention_state_dict(model, saved_state_dict, multigpu=False, verbose=False):
    """Restore sparse attention parameters on the destination module's device."""
    if multigpu:
        raise NotImplementedError("BW1000 calibration has been adapted for single-device models")
    anchor = next(model.parameters(), None)
    if anchor is None:
        anchor = next(model.buffers(), None)
    for name, module in model.named_modules():
        if not isinstance(module, SparseAttentionMeansim):
            continue
        prefix = name + "." if name else ""
        values = {key: saved_state_dict[prefix + key] for key in _STATE if prefix + key in saved_state_dict}
        if not values:
            continue
        if values.keys() != set(_STATE) or not all(isinstance(t, torch.Tensor) for t in values.values()):
            raise ValueError(f"incomplete SparseAttentionMeansim checkpoint at {name or '<root>'}")
        heads = values["is_sparse"].numel()
        if heads < 1 or any(t.shape != (heads,) for t in values.values()):
            raise ValueError(f"inconsistent calibration vector sizes at {name or '<root>'}")
        dest = module.cdfthreshd if module.cdfthreshd is not None else anchor
        device = dest.device if dest is not None else values["cdfthreshd"].device
        module.init_hyperparams(heads, device)
        module.load_state_dict(values, strict=True)
        if verbose:
            print(f"Restored {prefix or '<root>'} sparse attention calibration")
    return model


class SparseAttentionMeansim(nn.Module):
    """Tune QK and PV thresholds on representative Q/K/V samples, then run inference."""

    def __init__(self, sim_rule="l1", l1=0.07, pv_l1=0.08, cos_sim=0.98, rmse=0.07,
                 rearrange_kwargs=None, tune_pv=True):
        super().__init__()
        if sim_rule not in ("l1", "rmse", "cosine"):
            raise ValueError("sim_rule must be l1, rmse or cosine")
        if not (0 <= l1 < pv_l1 and -1 <= cos_sim <= 1 and rmse >= 0):
            raise ValueError("invalid calibration thresholds")
        self.sim_rule = sim_rule
        self.l1, self.pv_l1, self.cos_sim, self.rmse = l1, pv_l1, cos_sim, rmse
        self.tune_pv = tune_pv
        self.rearrange_kwargs = {} if rearrange_kwargs is None else dict(rearrange_kwargs)
        self.head_num = None
        self.num_data_passed = 0
        self._candidates = {}
        for key in _STATE:
            self.register_parameter(key, None)
        self.register_buffer("tuning_sparsity", None, persistent=False)

    def init_hyperparams(self, head_num, device):
        self.head_num = head_num
        self.num_data_passed = 0
        self._candidates = {}
        initial = (True, 1.0, 1.0, 0.0, 50.0)
        for key, value in zip(_STATE, initial):
            tensor = torch.full((head_num,), value, device=device,
                                dtype=torch.bool if isinstance(value, bool) else torch.float32)
            setattr(self, key, nn.Parameter(tensor, requires_grad=False))
        self.tuning_sparsity = torch.zeros(head_num, dtype=torch.float32, device=device)

    @staticmethod
    def kernel_selection():
        return spas_sage2_attn_meansim_cuda

    @staticmethod
    def _l1(ref, output):
        return (ref - output).abs().sum() / ref.abs().sum().clamp_min(1e-12)

    def is_sim(self, o_gt, o_sparse):
        ref, output = o_gt.float(), o_sparse.float()
        if self.sim_rule == "l1":
            return self._l1(ref, output).item() <= self.l1
        if self.sim_rule == "rmse":
            return (ref - output).square().mean().sqrt().item() <= self.rmse
        if torch.equal(ref, output):
            return True
        return F.cosine_similarity(ref.flatten(), output.flatten(), dim=0).item() >= self.cos_sim

    def _calibrate(self, q, k, v, ref, is_causal, scale, smooth_k):
        kernel = self.kernel_selection()
        configs = tuple(itertools.product((-0.1, 0.2, 0.6), (0.5, 0.75, 0.9, 0.98)))
        group = q.shape[1] // k.shape[1]
        for head in range(self.head_num):
            kv_head = head // group
            qh, expected = (t[:, head:head + 1] for t in (q, ref))
            kh, vh = (t[:, kv_head:kv_head + 1] for t in (k, v))
            previous = self._candidates.get(head)
            candidates = {}
            for sim, cdf in configs:
                limits = (6.0, 12.0, 24.0, 50.0) if self.tune_pv else (50.0,)
                if previous is not None:
                    limits = tuple(pv for pv in limits if (sim, cdf, pv) in previous)
                if not limits:
                    continue
                opts = dict(is_causal=is_causal, scale=scale, smooth_k=smooth_k,
                            simthreshd1=sim, cdfthreshd=cdf, attention_sink=True)
                unpruned, sparsity = kernel(qh, kh, vh, return_sparsity=True, **opts)
                if sparsity == 0 or not self.is_sim(expected, unpruned):
                    continue
                for pv in limits:
                    config = (sim, cdf, pv)
                    if pv < 50:
                        approx = kernel(qh, kh, vh, pvthreshd=pv, **opts).float()
                        if self._l1(expected.float(), approx).item() > self.pv_l1:
                            continue
                    candidates[config] = sparsity + (previous[config] if previous is not None else 0)
            self._candidates[head] = candidates
            if candidates:
                pick = max(candidates, key=lambda config: (candidates[config], -config[2]))
                value = candidates[pick] / (self.num_data_passed + 1)
            else:
                pick, value = _DENSE, 0.0
            self.simthreshd1[head], self.cdfthreshd[head], self.pvthreshd[head] = pick
            self.is_sparse[head] = value > 0
            self.tuning_sparsity[head] = value
        self.num_data_passed += 1

    @torch.no_grad()
    def forward(self, q, k, v, mask=None, is_causal=False, scale=None, tensor_layout="HND",
                tune_mode=False, smooth_k=True, return_sparsity=False):
        if mask is not None:
            raise NotImplementedError("token masks are unavailable in BW1000 calibration")
        if tensor_layout not in ("HND", "NHD"):
            raise ValueError("tensor_layout must be HND or NHD")
        if tune_mode or os.getenv("TUNE_MODE"):
            if os.getenv("PARALLEL_TUNE"):
                raise NotImplementedError("use serial BW1000 calibration with PARALLEL_TUNE unset")
            dense = block_sparse_sage2_attn_cuda(q, k, v, scale=scale, tensor_layout=tensor_layout,
                                                 is_causal=is_causal)
            tensors = (q, k, v, dense)
            if tensor_layout == "NHD":
                tensors = tuple(t.transpose(1, 2) for t in tensors)
            if self.is_sparse is None:
                self.init_hyperparams(tensors[0].shape[1], q.device)
            if tensors[0].shape[1] != self.head_num or self.cdfthreshd.device != q.device:
                raise ValueError("calibration must use a consistent head count and device")
            self._calibrate(*tensors, is_causal, scale, smooth_k)
            return (dense, 0.0) if return_sparsity else dense

        if self.is_sparse is None:
            raise RuntimeError("calibrate first or load a sparse attention checkpoint")
        cdf = torch.where(self.is_sparse, self.cdfthreshd, 1.0)
        pv = torch.where(self.is_sparse, self.pvthreshd, 50.0) if self.tune_pv else 50
        return self.kernel_selection()(
            q, k, v, is_causal=is_causal, scale=scale, smooth_k=smooth_k, tensor_layout=tensor_layout,
            cdfthreshd=cdf, simthreshd1=self.simthreshd1, pvthreshd=pv,
            return_sparsity=return_sparsity, attention_sink=True,
        )
