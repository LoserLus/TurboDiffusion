"""After compiling, run in the target inference container on one idle card."""
from types import SimpleNamespace as NS
import torch
from extra.direct import rms_adaln_int8,pack_qkv,vae_add_scaled
from extra.qpack.adapter import LENGTHS

@torch.no_grad()
def test():
    torch.cuda.set_device(0)
    torch.manual_seed(1223)
    def t(*shape):
        return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    for m in (1008,1888,2888,3840,4848,7424,9312,10880,13768):
        x,w,sc,sh=t(m,5376),t(5376),t(4,5376),t(4,5376)
        idx=torch.randint(4,(m,),device='cuda')
        align=128 if m in (1008,3840) else 1
        eps=1e-6
        q,s=rms_adaln_int8(x,w,sc,sh,idx,eps,align)
        y=torch.nn.functional.rms_norm(x,(5376,),w,eps)*(1+sc[idx])+sh[idx]
        peak=y.float().abs().amax(-1,keepdim=True).clamp_min(1.e-8)
        # Use double for the mathematical divisions, then round the factors to FP32.
        gold=(y.float()*(127./peak.double()).float()).round().clamp(-127,127).to(torch.int8)
        assert torch.equal(q[:m],gold) and torch.equal(s[:m],(peak.double()/127.).float())
        assert not q[m:].count_nonzero()
        print('RMS',m,'OK',flush=True)
    for n in LENGTHS:
        norm=lambda:NS(weight=t(128),eps=1e-6)
        attn=NS(q_norm=norm(),k_norm=norm())
        q,k,v=[a.reshape(n,56,128) for a in t(n,21504).split(7168,dim=-1)]
        c,s=t(n,96),t(n,96)
        packet=pack_qkv(attn,q,k,v,c,s)
        assert packet.shape==(8,n*21*132)
        try:
            from x3_fuse_pack import fused
        except ImportError:
            print('QKV',n,'shape only, compare bytes against the target packer before deployment',flush=True)
        else:
            assert torch.equal(packet,fused(attn,q,k,v,c,s,'all32'))
            print('QKV',n,'byte comparison OK',flush=True)
    for b in (1,2):
        x,u,g=t(b,2805,2048),t(b,2805,2048),t(2048)
        out=vae_add_scaled(x,u,g)
        assert torch.equal(out.view(torch.int16),(x+u*g).view(torch.int16))
        print('VAE',b,'OK',flush=True)
if __name__=='__main__':test()
