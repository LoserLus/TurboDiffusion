"""HIP variants and timing harness for H3 VAE channel-scale + residual."""
import ctypes as C
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import torch
if __package__:
    from . import residual as tr
else:
    import residual as tr

_p, _i = C.c_void_p, C.c_int
_add = C.CDLL(str(Path(__file__).resolve().with_name('libresidual.so'))).h3_vae_add_scaled
_add.argtypes = [_p]*4 + [_i, _i, _p]
_add.restype = _i


def _hip(x, y, s, version):
    out = torch.empty_like(x)
    rc = _add(x.data_ptr(), y.data_ptr(), s.data_ptr(), out.data_ptr(), x.numel()//2048,
              version, torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f'VAE residual HIP status {rc}, version {version}')
    return out


@contextmanager
def hip_residuals(video, *, verify=False, plans=(0,0)):
    """plans=(single-tile, paired-tile) version IDs, selected separately."""
    if len(plans)!=2 or any(v not in range(9) for v in plans):
        raise ValueError(plans)
    def launch(x, y, s, block, warps):
        if (x.data_ptr() | y.data_ptr() | s.data_ptr()) & 15:
            raise ValueError('Unaligned H3 tensor')
        return _hip(x,y,s,plans[x.shape[0]-1])
    with tr.residuals(video, verify=verify) as stats, patch.object(tr,'_launch',launch):
        stats.block = stats.warps = None
        yield stats


@torch.inference_mode()
def bench(rounds, batch):
    import json, time, statistics
    from functools import partial

    def timings(arms, repeated, count):
        events={key:[] for key in arms}
        host={key:[] for key in arms}
        for r in range(count+3):
            names = list(arms)
            names = names[r%len(names):]+names[:r%len(names)]
            if r%2: names.reverse()
            for key in names:
                f=arms[key]
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                start=time.perf_counter_ns()
                for _ in range(repeated):
                    v=f()
                delta=time.perf_counter_ns()-start
                b.record()
                if r>=3:
                    events[key].append((a,b))
                    host[key].append(delta / 1000 / repeated)
        torch.cuda.synchronize()
        us={k:round(statistics.median(a.elapsed_time(b)*1000/repeated for a,b in p),3)
            for k,p in events.items()}
        cpu={k:round(statistics.median(p),3) for k,p in host.items()}
        return us,cpu

    torch.manual_seed(2281)
    for b in (2,1):
        x,y=(torch.randn((b,2805,2048),device='cuda',dtype=torch.bfloat16) for _ in range(2))
        s=torch.empty(2048,device='cuda',dtype=x.dtype)
        assert tr._eligible(x,y,s)
        arms={'torch': lambda: x+y*s, 'tr1024w2':partial(tr._launch,x,y,s,1024,2)}
        arms.update({f'hip{j}':partial(_hip,x,y,s,j) for j in range(9)})
        for std in (0.125,1.0,17.0):
            x.normal_(std=std)
            y.normal_(std=std)
            s.uniform_(-1.0,1.0)
            s[:2]=torch.tensor([-0.,0.],device=s.device,dtype=s.dtype)
            ref=arms['torch']()
            for key,f in arms.items():
                if not torch.equal(ref.view(torch.int16),f().view(torch.int16)):
                    raise RuntimeError(f'BF16 mismatch {key=} {b=} {std=}')
        one,host1=timings(arms,1,rounds)
        many,host=timings(arms,batch,rounds)
        print(json.dumps(dict(batch=b,repetitions=batch,rounds=rounds,single_us=one,
                              steady_us=many,host_submit_us=host,host_single_us=host1,mismatch=0)),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,default=12)
    p.add_argument('--batch',type=int,default=16)
    a=p.parse_args()
    bench(a.rounds,a.batch)
