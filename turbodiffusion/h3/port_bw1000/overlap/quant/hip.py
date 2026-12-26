"""Input fusion for a normalized BF16 tensor and a BF16 per-modality parameter table."""
import ctypes as C
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
P,I=C.c_void_p,C.c_int
fn=C.CDLL(str(root/'inputs.so')).h3_inputs
fn.argtypes=[P]*6+[I]*10+[P]
fn.restype=I

def apply(mod, align, version, exact):
    x,a,b,i=mod.x,mod.a,mod.b,mod.i
    m,k=x.shape
    if (k!=5376 or not x.is_cuda or x.dtype!=torch.bfloat16 or m<1 or
        a.dtype!=x.dtype or b.dtype!=x.dtype or a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=k or
        x.stride(1)!=1 or a.stride(1)!=1 or b.stride(1)!=1 or i.shape!=(m,) or
        i.dtype not in (torch.int32,torch.int64) or
        x.device!=a.device or x.device!=b.device or x.device!=i.device or
        ((x.data_ptr()|a.data_ptr()|b.data_ptr())&15)):
        raise ValueError('Expected aligned normalized and modulation tensors of width 5376')
    out=(m+align-1)//align*align
    q=torch.empty((out,k),device=x.device,dtype=torch.int8)
    scale=torch.empty((out,1),device=x.device,dtype=torch.float32)
    rc=fn(x.data_ptr(),a.data_ptr(),b.data_ptr(),i.data_ptr(),q.data_ptr(),scale.data_ptr(),
          m,out,a.shape[0],x.stride(0),a.stride(0),b.stride(0),i.element_size(),i.stride(0),
          version,exact,torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(f'Input fusion failed with HIP status {rc}')
    return q,scale
