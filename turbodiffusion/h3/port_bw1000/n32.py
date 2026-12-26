"""Private BW1000 inference process, installed once after QOBank.set('both').
Does not change checkpoint files. Use only on an idle, eval-only pipeline.
"""
import ctypes as C
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import channel_int8
import channel_vae
import op_vae_bias
import swiglu_fusion
import qb_bind

P,I,L = C.c_void_p,C.c_int,C.c_int64
lib=C.CDLL(str(Path(__file__).with_name('gemm.so')))
packfn=lib.humming_pack_w8a8_n32
packfn.argtypes=[P,P,I,I,I,I,P]
gemmfn=lib.humming_gemm_w8a8_n32_ex
gemmfn.argtypes=[P]*9+[I]*12+[P,L,I,P]

# (N,K) -> {M: schedule}, selected on gfx936 with 80 CUs.
plans={
    (21504,5376):{3840:35,1024:35,7424:33,1888:14,10880:35,2888:35},
    (5376,7168):{4848:22,9312:22,13768:22},
    (28672,5376):{4848:14,9312:33,13768:35},
    (5376,14336):{4848:22,9312:22,13768:22},
    (2048,2048):{2805:10,5610:10},
    (6144,2048):{2805:35,5610:34},
    (16384,2048):{2805:11,5610:24},
    (2048,8192):{2805:24,5610:35},
}

def pack(w):
    n,k=w.shape
    dst=torch.empty_like(w)
    code=packfn(w.data_ptr(),dst.data_ptr(),1,n,k,0,torch.cuda.current_stream().cuda_stream)
    if code:
        lib.hipGetErrorString.argtypes = [I]
        lib.hipGetErrorString.restype = C.c_char_p
        lib.humming_w8a8_n32_build_info.restype = C.c_char_p
        raise RuntimeError(
            f'Humming N32 pack code {code}: {lib.hipGetErrorString(code)} '
            f'arch={torch.cuda.get_device_properties(w.device).gcnArchName} '
            f'info={lib.humming_w8a8_n32_build_info()}'
        )
    return dst

def unpack(w):
    n,k=w.shape
    return w.view(k//64,n//32,2,4,4,4,2,8).permute(1,5,4,6,0,3,2,7).contiguous().view(n,k)

class ProjectionAB:
    def __init__(self,pipeline,stack):
        props=torch.cuda.get_device_properties(pipeline.device)
        assert props.gcnArchName.startswith('gfx936') and props.multi_processor_count==80
        weights=[]
        for b in pipeline.dit.model.blocks:
            weights.extend([b.attn.qkv_proj.weight,b.attn.out_proj.weight,b.mlp.fc1.weight,b.mlp.fc2.weight])
        for b in pipeline.video.model.decoder.transformer_blocks:
            weights.extend([b.attn.to_qkv.weight,b.attn.to_out.weight,b.ff.w1.weight,b.ff.w2.weight])
        self.weights={w.data_ptr():w for w in weights}
        assert len(self.weights)==344
        self.packed=False
        self.orig=channel_int8.lightop_gemm
        for module in (channel_int8,channel_vae,op_vae_bias,swiglu_fusion,qb_bind):
            assert module.lightop_gemm is self.orig
            stack.enter_context(patch.object(module,'lightop_gemm',self.call))
        for w in weights:
            assert w.is_contiguous() and w.is_cuda and w.dtype==torch.int8 and tuple(w.shape) in plans
        self.checked=False
        stack.callback(self.restore)

    @torch.inference_mode()
    def convert(self,packed):
        if self.packed==packed:
            return
        torch.cuda.synchronize()
        errors=[]
        for w in self.weights.values():
            target=pack(w) if packed else unpack(w)
            if not self.checked and packed:
                errors.append((unpack(target)!=w).any())
            w.copy_(target)
        self.packed=packed
        torch.cuda.synchronize()
        if errors:
            assert not torch.stack(errors).any().item(), 'Weight round trip failed'
            self.checked=True

    def restore(self):
        self.convert(False)

    def select(self,packed,verify=False):
        self.convert(packed)
        self.verify=verify
        self.hist=Counter()
        self.comparisons={}

    def call(self,a,b,sa,sb,chunk=0):
        if not self.packed or b.data_ptr() not in self.weights:
            return self.orig(a,b,sa,sb,chunk)
        n,k=b.shape
        m=a.shape[0]
        sid=plans[(n,k)].get(m)
        if not sid or chunk or a.shape!=(m,k) or not a.is_contiguous() or a.dtype!=torch.int8 or                 sa.dtype!=torch.float32 or sb.dtype!=torch.float32 or sa.numel()!=m or sb.numel()!=n or                 not sa.is_contiguous() or not sb.is_contiguous():
            raise ValueError(f'Unsupported packed projection {m,n,k,chunk}')
        y=torch.empty((m,n),device=a.device,dtype=torch.bfloat16)
        ret=gemmfn(a.data_ptr(),b.data_ptr(),sa.data_ptr(),sb.data_ptr(),y.data_ptr(),
                   None,None,None,None,m,1,n,k,sid<<4,0,1,0,0,0,0,0,None,0,80,
                   torch.cuda.current_stream().cuda_stream)
        if ret:
            raise RuntimeError(f'Humming GEMM failed {m,n,k,sid,ret}')
        self.hist[f'{m}x{n}x{k}']+=1
        key=(b.data_ptr(),m)
        if self.verify and key not in self.comparisons:
            ref=self.orig(a,unpack(b),sa,sb)
            self.comparisons[key]=(ref.view(torch.int16)!=y.view(torch.int16)).sum()
        return y

    def report(self,d):
        mismatch=sum(self.comparisons.values()).item() if self.comparisons else 0
        expected=1000+7*(d//5)*144
        if self.packed and (sum(self.hist.values())!=expected or (self.verify and len(self.comparisons)!=394)):
            raise RuntimeError(f'Check coverage {self.hist} {len(self.comparisons)}')
        if mismatch:
            raise RuntimeError(f'Projection mismatch count {mismatch}')
        return dict(counts=dict(self.hist),checked=len(self.comparisons),mismatch=mismatch)
