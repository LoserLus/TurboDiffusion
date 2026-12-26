"""Local gfx936 launcher. No framework registration or replacement of the system FA."""
from functools import lru_cache
from pathlib import Path
import ctypes as c
import torch

@lru_cache(None)
def lib():
    fn=c.CDLL(str(Path(__file__).with_name("h3_dense2805.so"))).h3_dense2805
    fn.argtypes=[c.c_void_p]*5+[c.c_int]
    fn.restype=c.c_int
    return fn

@lru_cache(None)
def supported(idx):
    return getattr(torch.cuda.get_device_properties(idx),'gcnArchName','').split(':')[0]=='gfx936'

def matches(q,k,v,pack=None):
    if pack and any(val is not None for val in pack.values()):return False
    if q.shape!=(2,2805,32,64) or q.device.type!='cuda' or q.device.index!=torch.cuda.current_device():return False
    if k.shape!=q.shape or v.shape!=q.shape or k.device!=q.device or v.device!=q.device:return False
    if q.dtype!=torch.bfloat16 or k.dtype!=q.dtype or v.dtype!=q.dtype:return False
    if q.is_neg() or k.is_neg() or v.is_neg():return False
    if torch.is_grad_enabled() or q.requires_grad or k.requires_grad or v.requires_grad:return False
    if q.stride()!=(5744640,2048,64,1) or k.stride()!=q.stride() or v.stride()!=(17233920,6144,192,1):return False
    if (q.data_ptr()|k.data_ptr()|v.data_ptr())&15:return False
    return supported(q.device.index)

def _launch(q,k,v,ver):
    out=torch.empty_like(q)
    err=lib()(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream,ver)
    if err: raise RuntimeError(f'Dense FA 2805 launch failed with HIP status {err}')
    return out

def call(q,k,v,ver=0):
    if not matches(q,k,v) or ver not in (0,1,2,3):
        raise ValueError('Unsupported H3 VAE Q/K/V, device, autograd mode or plan')
    return _launch(q,k,v,ver)
