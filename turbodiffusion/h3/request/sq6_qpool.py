"""Opt-in H3 SP8 selector experiments, for use in place of x3_qk_pool.Combine.

Choose Combine('both', 4, variant='...') for one request. Leave x3_select.Select
and the sink inserts alone. All work joins the caller stream by the first
pending read (also on sq5_sp8.Audit.pair), before packed codes can be consumed.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice
from turbodiffusion.h3.sparse.bw_sparse_attn import _pool_for_topk, _pool_quantize, _prepare_q_kv
from . import x3_qk_pool as base


VARIANTS = ('base', 'full', 'swizzle', 'fork', 'forkfull', 'laterq', 'laterk',
            'later', 'later2', 'early', 'early2')


@triton.jit
def _full(X, Center, Pool, Packed, Scales, block, head,
          B: tl.constexpr, NB: tl.constexpr, N: tl.constexpr,
          KEY: tl.constexpr, HINT: tl.constexpr):
    # Only complete blocks. Keep four warps and the same [B, 128] row-major
    # reductions, BF16 key centering, and FP32 rint as _pool_quantize.
    tok = block * B + tl.arange(0, B)
    dim = tl.arange(0, 128)
    row = head * N + tok
    data = tl.load(X + row[:, None] * 128 + dim[None, :])
    x = data.to(tl.float32)
    if KEY:
        c = tl.load(Center + head * 128 + dim).to(tl.float32)
        p = (x - c[None, :]).to(tl.bfloat16).to(tl.float32)
    else:
        p = x
    avg = tl.sum(p, axis=0) / B
    tl.store(Pool + (head * NB + block) * 128 + dim, avg)
    high = tl.max(tl.abs(x), 1)
    if KEY:
        peak = tl.max(high, 0)
        tl.store(Scales + head * NB + block, peak * (1.0 / 127.0))
        inv = tl.where(peak > 0, 127.0 / peak, 0.0)
        code = libdevice.rint(x * inv).to(tl.int32) & 255
        padded = head * NB * B + tok
        dst = padded[:, None] * 128 + (dim[None, :] ^ ((tok[:, None] % 16) * 8))
        if HINT:
            # Low three bits of the XOR mask are zero. Each group of eight
            # consecutive bytes starts aligned even after the permutation.
            dst = tl.max_contiguous(tl.multiple_of(dst, (1, 8)), (1, 8))
        tl.store(Packed + dst, code)
    else:
        tl.store(Scales + row, high * (1.0 / 127.0))
        inv = tl.where(high > 0, 127.0 / high, 0.0)
        code = libdevice.rint(x * inv[:, None]).to(tl.int32) & 255
        tl.store(Packed + row[:, None] * 128 + dim[None, :], code)


@triton.jit
def _tiles(Q, K, C, QP, KP, QC, KC, QS, KS, N: tl.constexpr,
           NQ: tl.constexpr, NK: tl.constexpr, HINT: tl.constexpr,
           WHICH: tl.constexpr):
    # Dispatch complete tiles without masking, keep the exact original tail.
    h, b = tl.program_id(0), tl.program_id(1)
    if WHICH != 2:
        if b < NQ:
            if b < NQ - 1:
                _full(Q, C, QP, QC, QS, b, h, 128, NQ, N, False, HINT)
            else:
                _pool_quantize(Q, C, QP, QC, QS, 128, NQ, N, 128, N*128, False,
                               8, True, 0, 1, False, 1.)
    if WHICH != 1:
        offset: tl.constexpr = 0 if WHICH == 2 else NQ
        if b >= offset:
            if b < offset + NK - 1:
                _full(K, C, KP, KC, KS, b-offset, h, 64, NK, N, True, HINT)
            else:
                _pool_quantize(K, C, KP, KC, KS, 64, NK, N, 128, N*128, True,
                               8, True, offset, 1, True, 1., True, True)


def _buffers(q):
    _, h, n, d = q.shape
    nq, nk = triton.cdiv(n, 128), triton.cdiv(n, 64)
    pools = (q.new_empty((1,h,nq,d)), q.new_empty((1,h,nk,d)))
    codes = (q.new_empty((h,n,d), dtype=torch.uint8),
             q.new_empty((h,nk*64,d), dtype=torch.uint8),
             q.new_empty((h,n), dtype=torch.float32),
             q.new_empty((h,nk), dtype=torch.float32))
    return pools, codes


def _both(q, k, c, pools, codes, w=4):
    _, h, n, _ = q.shape
    nq, nk = triton.cdiv(n, 128), triton.cdiv(n, 64)
    _prepare_q_kv[(h,nq+nk)](q,k,None,c,None,*pools,*codes,None,
        n,h,nq,nk,128,n*128,128,n*128,0,0,8,1,True,1.,False,True,True,num_warps=w)


def _one(x, c, pool, codes, key, *, only_pool=False):
    _, h, n, _ = x.shape
    b = 64 if key else 128
    nb = triton.cdiv(n,b)
    if only_pool:
        _pool_for_topk[(nb,h)](x,c,pool,b,nb,n,128,n*128,key,num_warps=4)
    else:
        _pool_quantize[(h,nb)](x,c,pool,codes[int(key)],codes[2+int(key)],
            b,nb,n,128,n*128,key,8,True,0,1,key,1.,key,key,False,False,num_warps=4)


def _special(q,k,c,pools,codes,hint=True,which=0):
    _, h, n, _ = q.shape
    nq, nk = triton.cdiv(n,128), triton.cdiv(n,64)
    _tiles[(h,(nq+nk,nq,nk)[which])](q,k,c,*pools,*codes,n,nq,nk,hint,which,num_warps=4)


class Combine(base.Combine):
    def __init__(self, mode='both', warps=4, audit=False, *, variant='base'):
        if variant not in VARIANTS or (mode,warps) != ('both',4):
            raise ValueError((mode,warps,variant))
        self._pending = self._join = self.side = None
        super().__init__(mode,warps,audit)
        self.variant = variant

    @property
    def pending(self):
        if self._join is not None:
            torch.cuda.current_stream(self._join.device).wait_stream(self._join)
            self._join = None
        return self._pending

    @pending.setter
    def pending(self, value):
        if self._join is not None:
            raise RuntimeError('Cannot overwrite unconsumed asynchronous QK')
        self._pending = value

    def pools(self, q, k):
        if self.variant == 'base':
            return super().pools(q,k)
        if self.pending is not None:
            raise RuntimeError('Two selections without attention')
        if not (q.is_cuda and q.device == k.device and q.shape == k.shape
                and q.ndim == 4 and q.shape[:2] == (1,7) and q.shape[-1] == 128
                and q.dtype == k.dtype == torch.bfloat16 and q.is_contiguous()
                and k.is_contiguous() and 128 <= q.shape[2] <= 131072):
            raise ValueError('Expected contiguous H3 SP8 HND QK')
        pools, codes = _buffers(q)
        v = self.variant
        async_work = v not in ('full','swizzle')
        if async_work:
            if self.side is None:
                self.side = torch.cuda.Stream(device=q.device)
            side = self.side
            if side.device != q.device:
                raise RuntimeError('Combine cannot migrate across devices')
            # The side stream uses q,k and final outputs only. All outputs
            # were allocated on the caller stream. Register the use even if
            # an interrupted request never consumes pending.
            for t in (q,k,*codes,*pools):
                t.record_stream(side)
            side.wait_stream(torch.cuda.current_stream(q.device))
        if v in ('fork','forkfull'):
            # No data dependency from the key mean to Q projection packing.
            # No side-stream read of k, its mean, or the K output buffers.
            with torch.cuda.stream(side):
                if v == 'fork':
                    _one(q,None,pools[0],codes,False)
                else:
                    _special(q,k,None,pools,codes,which=1)
            c = k.mean(dim=-2,keepdim=True).contiguous()
            if v == 'fork':
                _one(k,c,pools[1],codes,True)
            else:
                _special(q,k,c,pools,codes,which=2)
            torch.cuda.current_stream(q.device).wait_stream(side)
        elif v in ('full','swizzle'):
            c = k.mean(dim=-2,keepdim=True).contiguous()
            _special(q,k,c,pools,codes,hint=v=='swizzle')
        else:
            # On the side stream no pool is requested, so raw K is quantized
            # without a mean and without any floating-point sums. The caller
            # runs the exact centered pool and normal ATen selector in parallel.
            def launch():
                with torch.cuda.stream(side):
                    if v == 'laterq':
                        _one(q,None,None,codes,False)
                    elif v == 'laterk':
                        _one(k,None,None,codes,True)
                    else:
                        _both(q,k,None,(None,None),codes,w=2 if v.endswith('2') else 4)
            c = k.mean(dim=-2,keepdim=True).contiguous()
            if v.startswith('early'):
                launch()
            _one(q,None,pools[0],codes,False,only_pool=v!='laterk')
            _one(k,c,pools[1],codes,True,only_pool=v!='laterq')
            if v.startswith('later'):
                # Allow the pool to start first on the device. No sync to
                # the selector is necessary until attention needs the codes.
                side.wait_stream(torch.cuda.current_stream(q.device))
                launch()
            self._join = side
        self._pending = (q,k,codes)
        if self.audit:
            self.check.append(base.equal((base.mean_pool(q,128),base.centered_pool(k)),pools))
        return pools
