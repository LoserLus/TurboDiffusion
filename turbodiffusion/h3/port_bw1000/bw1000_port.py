"""Scoped integration for the H3 SP8 reference worker. The host owns attention."""
from contextlib import ExitStack
import json
import os

_active = False


def active():
    return _active


def flag(key, default=False):
    value=os.environ.get("H3_PORT_"+key, "1" if default else "0")
    if value not in ("0","1"):
        raise ValueError("H3_PORT_"+key+" accepts only 0 or 1")
    return value=="1"

def early(d):
    return flag("ENABLE") and flag("EARLY",True) and d in (10,15)

def writer(p,d,original):
    if not early(d):
        return original(p,mode='pipe')
    from extra.pipe.early import pipeline_output
    return pipeline_output(p,mode='early')

def encoder_count(d):
    return 3 if early(d) else 1

class Session:
    """One per process. Create after QOBank, inside the worker lifetime ExitStack."""
    def __init__(self,pipeline,stack):
        import torch
        import torch.distributed as dist
        self.p=pipeline
        self.busy=False
        self.enabled=os.environ.get("H3_PORT_ENABLE","1")!="0"
        defaults={'MASK':False,'DENSE':False,'VERIFY':False}
        self.options={k:flag(k,defaults.get(k,True)) for k in
                      ('GATE','MASK','DENSE','EARLY','VERIFY','PACK','RESIDUAL')}
        if not dist.is_initialized() or dist.get_world_size()!=8:
            raise RuntimeError("SP8 worker required")
        self.rank=dist.get_rank()
        current=(self.enabled,self.options)
        all_options=[None]*8
        dist.all_gather_object(all_options,current)
        if any(x!=current for x in all_options):
            raise RuntimeError("Use the same H3_PORT flags on every rank")
        if not self.enabled:
            return
        if not __debug__:
            raise RuntimeError("Disable python -O to retain layout checks")
        if self.rank!=pipeline.rank or torch.cuda.current_device()!=pipeline.device.index:
            raise RuntimeError("Select this worker's device before Session")
        if (pipeline.width,pipeline.height,pipeline.vae.cfg['tile_size'],int(pipeline.dit_params['steps']))!=(1344,768,320,5):
            raise RuntimeError("Expected 1344x768, tile 320, four updates")
        if os.getenv('H3_USE_NCCL_A2A','1')!='1' or os.getenv('RESIDENT_EXPORT_MODE')!='stream':
            raise RuntimeError("Keep RCCL and streaming enabled")
        if self.options['DENSE']:
            from extra.dense.smoke import qualify
            # All decoder ranks use the same wheel and device model. Test plan 1,
            # not the fastest measured variant, to retain the reference settings.
            status=[None]
            if self.rank==1:
                try:
                    qual=qualify(pipeline.device)
                    status[0]='ok' if not any(qual['differences'][1]) else 'plan 1 mismatch'
                except Exception as exc:
                    status[0]=str(exc)
            dist.broadcast_object_list(status,src=1)
            if status[0]!='ok':
                raise RuntimeError(f"Disable H3_PORT_DENSE on every rank and restart: {status[0]}")
        from tune.tuned import Resident
        self.engine=Resident(pipeline,stack)
        if not self.rank:
            print('[h3-port] enabled',json.dumps(self.options),flush=True)

    def invoke(self,host_request,d,out,*,warm=False):
        """Do not add profiling to the steady state. The worker owns params and output."""
        if not self.enabled:
            return host_request(self.p,d,out)
        if self.busy or d not in (5,10,15) or self.p.params['duration_seconds']!=d:
            raise RuntimeError('Expected one serial 5/10/15s SP8 request')
        self.busy=True
        try:
            return self._run(host_request,d,out,warm)
        finally:
            self.busy=False

    def _run(self,host_request,d,out,warm):
        import torch
        import torch.distributed as dist
        from extra.integration import operators
        from extra.hot.port import optimize
        from extra.dense.patch import dense_vae
        from extra.dense.meter import Pairs
        if torch.is_grad_enabled():
            raise RuntimeError("Inference only, use torch.no_grad()")
        opt=self.options
        verify=warm and opt['VERIFY']
        self.engine.select(True,verify=verify)
        meter=Pairs() if verify else None
        global _active
        with ExitStack() as local:
            dispatch=local.enter_context(operators(self.p,d,rms=True,pack=opt['PACK'],
                                                   residual=opt['RESIDUAL'],verify=verify))
            fa=local.enter_context(dense_vae(self.p.video,version=1,meter=meter)) if self.rank and opt['DENSE'] else {}
            hot=local.enter_context(optimize(self.p,d,gate=opt['GATE'],mask=opt['MASK'],verify=verify))
            _active = True
            try:
                info=host_request(self.p,d,out)
            finally:
                _active = False
        diag=dict(projections=self.engine.report(d),dense=fa,**hot,**dispatch)
        if opt['RESIDUAL'] and (dispatch['vae']['calls']!=504*(d//5) or dispatch['vae']['fallback']):
            raise RuntimeError("VAE residual coverage mismatch")
        if self.rank and opt['DENSE']:
            if fa['calls']!=252*(d//5) or fa['fallback']:
                raise RuntimeError(f"Check Dense FA dispatch or disable H3_PORT_DENSE: {fa}")
            if meter:
                m=meter.report()
                if m['differences'] or m['checked']!=fa['calls']:
                    raise RuntimeError('VAE attention mismatch, disable H3_PORT_DENSE')
                diag['dense_checked']=m['checked']
        if warm:
            checks=[None]*8
            dist.all_gather_object(checks,diag)
            if self.rank==0:
                print('[h3-port warm]',json.dumps(dict(seconds=d,verified=verify,checks=checks)),flush=True)
        return info
