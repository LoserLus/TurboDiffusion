"""SP8 individual and simultaneous channel projections, scoped to one H3 request."""
from unittest.mock import patch
from functools import partial
from types import MethodType
import os
import torch
from turbodiffusion.h3.dit.channel_int8 import ChannelInt8Linear, lightop_gemm
from . import x3_ops
from . import x3_proj_pipe as pipe
from . import oc_post
from turbodiffusion.h3.dit import model as dm
from turbodiffusion.ops.core import Int8Linear


def _direct_channel(linear, x):
    if not isinstance(linear,ChannelInt8Linear) or linear.backend!='lightop':
        raise RuntimeError('Expected LightOp per-channel QKV')
    return linear(x)


def _channel_pre(attn,x,cos,sin,use_rope,valid,group,dispatch,*,splits):
    first=splits[x.shape[0]]
    if not use_rope or not first or cos.shape!=sin.shape or cos.shape!=(x.shape[0],96):
        raise ValueError('Unexpected rotary embedding or QKV split')
    return dispatch('pipe_qkv',lambda:pipe.baseline(attn,x,cos,sin,valid,group),
                    lambda:pipe.pipeline(attn,x,cos,sin,valid,group,first))


def _install_out(stack,dispatch,*,first5,first15,fuse_post,by_head,warps,model,token_wire,native_attention=None):
    if token_wire:by_head=False
    if not fuse_post:raise ValueError('Channel O requires the fused output path')
    stats={'calls':0,'pipe_calls':0,'post_calls':0}
    from collections import defaultdict
    splits=defaultdict(lambda: first5 or first15)
    def forward(self,x,*,cos,sin,use_rope=True,offload_handle=None,sequence_length=None):
        state=dm.get_parallel_state()
        t=x.shape[0]
        linear=self.out_proj
        if not (self.sequence_parallel and self.head_dim==128 and self.num_heads==56
                and self.attn_backend=='sparge_attn_int8_fp16' and offload_handle is None
                and isinstance(sequence_length,int) and 0<sequence_length<=8*t
                and state.ulysses_degree==8 and state.group is not None and state.use_async_comm
                and state.use_quant_comm and os.environ.get('H3_USE_NCCL_A2A','1')!='0'
                and x.dtype==torch.bfloat16 and x.is_cuda and 0 < splits[t] < t
                and isinstance(linear,ChannelInt8Linear) and linear.backend=='lightop'
                and linear.bias is None and linear.weight.shape==(5376,7168) and linear.weight_scale.shape==(5376,1)):
            raise RuntimeError('Expected SP8 TurboH3 channel output projection')
        q,k,v=pipe._pre(self,x,cos,sin,use_rope,sequence_length,state.group,dispatch,splits=splits)
        stats['calls']+=1
        stats['pipe_calls']+=1
        if native_attention is not None:
            out = native_attention(q, k, v, self.sparge_attn_topk)
        else:
            out=dm.attention_fn(q.unsqueeze(0),k.unsqueeze(0),v.unsqueeze(0),backend=self.attn_backend,
                                sparge_attn_topk=self.sparge_attn_topk,
                                sparge_attn_pre_sink_length=self.sparge_attn_pre_sink_length,
                                sparge_attn_post_sink_length=self.sparge_attn_post_sink_length).squeeze(0)
        codes,scales=dispatch('post_block_quant',lambda:oc_post.control(out,t,state.group),
                              lambda:oc_post.exchange(out,t,state.group,by_head,warps))
        stats['post_calls']+=1
        return dispatch('gemm_5376',lambda:None,
                        lambda:lightop_gemm(codes,linear.weight,scales,linear.weight_scale,linear.chunk))
    # The text token refiner shares the attention class but is not a DiT projection.
    for layer in model.blocks:
        stack.enter_context(patch.object(layer.attn,'forward',MethodType(forward,layer.attn)))
    return stats


def configure(stack,model,mode,cfg):
    """Change dispatch only. QOBank already selected the weights before this call."""
    if mode not in ('block','out','qkv','both','tuned','row'):raise ValueError(mode)
    if len(model.blocks)!=50:raise ValueError('Expected 50 blocks')
    for layer in model.blocks:
        for field,shape,flag in [('qkv_proj',(21504,5376),'qkv'),('out_proj',(5376,7168),'out')]:
            obj=getattr(layer.attn,field)
            n,k=shape
            if mode==flag or mode in ('both','tuned','row'):
                if not (isinstance(obj,ChannelInt8Linear) and obj.weight.shape==shape and
                        obj.weight_scale.shape==(n,1) and obj.backend=='lightop'):
                    raise RuntimeError('Channel projection not installed: '+field)
            elif not (isinstance(obj,Int8Linear) and obj.int8_weight.shape==shape and obj.scale.shape==(n//128,k//128)):
                raise RuntimeError('Blockwise projection not installed: '+field)
    settings=dict(cfg)
    if mode in ('out','both','tuned','row'):
        settings['share_o']=False
        install = partial(_install_out, model=model, token_wire=(mode == "row"),
                          native_attention=settings.pop('native_attention', None))
        stack.enter_context(patch.object(x3_ops, 'install_hnd_pipe', install))
    if mode in ('qkv','both','tuned','row'):
        settings['plans']={}
        stack.enter_context(patch.object(pipe,'_pre',_channel_pre))
        stack.enter_context(patch.object(pipe,'_project',_direct_channel))
    if mode=="row":settings["o_wire"]="token"
    return settings
