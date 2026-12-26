"""Row RMSNorm → BF16 AdaLN → per-token symmetric INT8 for SP8.""" 
import torch,ctypes as C
from pathlib import Path
P,I,F=C.c_void_p,C.c_int,C.c_float
root=Path(__file__).resolve().parent
fn=C.CDLL(str(root/'rms.so')).h3_rms
fn.argtypes=[P]*8+[I]*7+[F,I,I,P]
fn.restype=I
def call(x,w,a,b,i,eps,align=1,algo=0,ver=0,r=None):
    m,k=x.shape
    if align not in (1,128) or not (0 < m <= 16384) or not x.is_cuda: raise ValueError("Expected valid row count, align and HIP device")
    if not (k==5376 and x.is_contiguous() and w.shape==(5376,) and w.is_contiguous()): raise ValueError("Expected contiguous [M,5376] and [5376]")
    if not (a.shape==b.shape and a.ndim==2 and a.shape[1]==k and i.shape==(m,)): raise ValueError("Invalid modulation table or index shape")
    if not all(t.dtype==torch.bfloat16 and t.stride(-1)==1 and t.device==x.device and t.data_ptr()%8==0 for t in (x,w,a,b)): raise ValueError("Expected aligned BF16 tensors on same card")
    if not (i.dtype in (torch.int64,torch.int32) and i.device==x.device and i.stride(0)*m<2**31 and max(a.stride(0),b.stride(0))*len(a)<2**31):raise ValueError("Invalid index dtype, device, or stride")
    n=(m+align-1)//align*align
    q=torch.empty((n,k),device=x.device,dtype=torch.int8)
    s=torch.empty((n,1),device=x.device,dtype=torch.float32)
    if (not x.is_cuda or not (0<m<=16384) or align not in (1,128) or not 0<=eps<1 or (r is not None and (r.numel()!=m or r.device!=x.device or r.dtype!=torch.float32 or not r.is_contiguous()))):raise ValueError("invalid H3 inputs")
    e=fn(*[t.data_ptr() for t in (x,w,a,b,i,q,s)],r.data_ptr() if r is not None else None,
       m,n,len(a),a.stride(0),b.stride(0),i.element_size(),i.stride(0),eps,algo,ver,torch.cuda.current_stream().cuda_stream)
    if e:raise RuntimeError(e)
    return q,s
