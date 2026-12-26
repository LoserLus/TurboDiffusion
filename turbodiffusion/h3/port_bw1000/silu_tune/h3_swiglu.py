"""Single-device, inference-only benchmark adapter for TurboH3 MLP."""
import ctypes as C
from pathlib import Path
import torch

lib = C.CDLL(str(Path(__file__).with_name("swiglu.so")))
kernel = lib.h3_swiglu
kernel.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_int, C.c_void_p]
kernel.restype = C.c_int


class Fused:
    def __init__(self, device):
        keys = torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16)
        lut = torch.nn.functional.silu(keys.view(torch.bfloat16))
        self.tables = (None, lut.float(), lut)
        self.device = lut.device

    def __call__(self, gate_up, version):
        if gate_up.shape[-1] != 28672 or gate_up.device != self.device or gate_up.dtype != torch.bfloat16:
            raise ValueError("Expected resident BF16 [*, 28672] input")
        if not gate_up.is_contiguous() or gate_up.data_ptr()%16 or version not in range(9):
            raise ValueError("Expected aligned contiguous input and known variant")
        x = gate_up.view(-1,28672)
        q = torch.empty((x.size(0),14336), device=x.device,dtype=torch.int8)
        scale = torch.empty((x.size(0),1), device=x.device,dtype=torch.float32)
        lut = self.tables[version//3]
        status = kernel(x.data_ptr(),q.data_ptr(),scale.data_ptr(),
                        None if lut is None else lut.data_ptr(),x.size(0),
                        version,torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"SiLU quant HIP error {status}")
        return q,scale
