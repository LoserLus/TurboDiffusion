"""Fold the attention residual into the norm2/AdaLN input to FC1."""
import ctypes as C
from pathlib import Path
import torch

P,I,F=C.c_void_p,C.c_int,C.c_float
fn=C.CDLL(str(Path(__file__).with_name('gate.so'))).h3_gate
fn.argtypes=[P]*10+[I]*7+[F,I,P]
fn.restype=I

def call(x,h,g,w,a,b,i,eps,ver=1):
    m,k=x.shape
    if not (k==5376 and 0<m<=16384 and x.is_cuda and h.shape==x.shape and w.shape==(k,)
            and x.is_contiguous() and h.is_contiguous() and w.is_contiguous()):
        raise ValueError('Expected contiguous H3 BF16 residual, update and norm2 weight')
    if not (a.ndim==2 and g.shape==a.shape==b.shape and a.shape[1]==k and i.shape==(m,)
            and i.dtype in (torch.int32,torch.int64) and i.device==x.device and 0<i.stride(0)*m<2**31
            and 0<=eps<1 and ver in (0,1,2)):
        raise ValueError('Invalid AdaLN table or index layout')
    if not all(t.dtype==torch.bfloat16 and t.device==x.device and t.data_ptr()%8==0 and t.stride(-1)==1
               for t in (x,h,g,w,a,b)):
        raise ValueError('Expected 8-byte aligned BF16 values on a common device')
    strides=[t.stride(0) for t in (g,a,b)]
    if any(v<k or v%4 or v*len(a)>=2**31 for v in strides):
        raise ValueError('Invalid AdaLN row strides')
    y=torch.empty_like(x)
    q=torch.empty_like(x,dtype=torch.int8)
    s=torch.empty((m,1),device=x.device,dtype=torch.float32)
    e=fn(*(t.data_ptr() for t in (x,h,g,w,a,b,i,y,q,s)),m,len(a),*strides,i.element_size(),i.stride(0),
         eps,ver,torch.cuda.current_stream(x.device).cuda_stream)
    if e:raise RuntimeError('h3_gate launch failed: '+str(e))
    return y,q,s
