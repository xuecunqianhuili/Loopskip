"""R06 direct action FM, with official embeddings and a physical block per cache slot."""
import contextlib, copy, math
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from loopedwam.models.mot import MoT
from loopedwam.models.elastic import StepCondition, cache_text_kv
from loopedwam.models.donors import expert_configs
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.wan_video_dit import (WanVideoDiT,precompute_freqs_cis,precompute_freqs_cis_3d,
    flash_attention,sinusoidal_embedding_1d,modulate)
from loopedwam.models.loopedwam import masked_action_loss
from loopedwam.models.scheduler import WanContinuousFlowMatchScheduler

FM=WanContinuousFlowMatchScheduler(1000,shift=1.)
D=512
def text_kv(blocks,ctx):
    return [(b.cross_attn.norm_k(b.cross_attn.k(ctx)),b.cross_attn.v(ctx)) for b in blocks]

class R06(nn.Module):
    def __init__(self,source=None,second=False):
        super().__init__()
        assert source is None and not second
        if source is None:  # shape-only reconstruction, followed by strict load
            v,a=expert_configs(7,30)
            v,a=WanVideoDiT(**v),ActionDiT(**a)
            self.step_condition=StepCondition()
            self.proprio_encoder=nn.Linear(8,4096)
        self.mot=MoT({'video':v,'action':a})
        self.recompute=False
        self.loop=None
        self.blocks_16_21_r2=None

        self.requires_grad_(False)

    @property
    def video(self): return self.mot.mixtures['video']
    @property
    def action(self): return self.mot.mixtures['action']
    def _vision(self,b,x,rot,tmod,ctx,cm,vis):
        io=self.mot._build_expert_attention_io(self.video,b,x,rot,tmod)
        mixed=flash_attention(*io[:3],b.num_heads,ctx_mask=vis)
        x=self.mot._apply_expert_post_block_tensor(b,io[3],mixed,*io[4:8],ctx,cm)
        return x,io[1],io[2]

    def prefill(self,b,k=1):
        with torch.no_grad() if self.loop is not None else contextlib.nullcontext():
            p=self.proprio_encoder(b['proprio'][:,None]).to(b['context'].dtype)
            ctx=torch.cat((b['context'],p),1)
            mask=torch.cat((b['mask'],torch.ones_like(b['mask'][:,:1])),1)
            lat=b['latents'].float()
            assert tuple(lat.shape[1:])==(16,1,28,56)
            v=self.video.prepare(x=lat,timestep=lat.new_zeros(len(lat)),context=ctx,context_mask=mask,
                                 action=None,fuse_vae_embedding_in_latents=True)
            x=v[0]
            n=x.shape[1]
            assert n==v[9]==392
            # Only the clean frame is present. The stock 2D masks are identically true.
            am=None if self.training else torch.ones((n+32,n+32),device=x.device,dtype=torch.bool)
            vis=am[:n,:n] if am is not None else None
            act=am[n:] if am is not None else None
            kv=[]
            for block in self.video.blocks:
                if self.recompute and self.training and self.loop is None:
                    x,key,value=checkpoint(partial(self._vision,block),x,v[5],v[2],v[3],v[4],vis,use_reentrant=False)
                else:
                    x,key,value=self._vision(block,x,v[5],v[2],v[3],v[4],vis)
                kv.append((key,value))
            # Complete DDP hooks on the visual tail beyond the final K/V.
            link=x[:,0,0].float()*0 if self.training and self.loop is None else None
            embedded=self.action.text_embedding(ctx)
            text=cache_text_kv(self.action,embedded)
            cm=mask[:,None,:].expand(-1,32,-1).unsqueeze(1)
        extra=text_kv(self.blocks_16_21_r2,embedded) if k==2 else None
        return kv,act,cm,text,extra,link

    def _action(self,block,x,rot,c,cache,mask,text,cm):
        io=self.mot._build_expert_attention_io(self.action,block,x,rot,c)
        joined_k=torch.cat((cache[0],io[1]),1)
        joined_v=torch.cat((cache[1],io[2]),1)
        mixed=flash_attention(io[0],joined_k,joined_v,block.num_heads,ctx_mask=mask)
        x=block.gate(io[3],io[4],block.self_attn.o(mixed))
        ca=block.cross_attn
        q=ca.norm_q(ca.q(block.norm3(x)))
        x=x+ca.o(flash_attention(q,*text,ca.num_heads,ctx_mask=cm))
        return block.gate(x,io[7],block.ffn(modulate(block.norm2(x),io[5],io[6])))

    def velocity(self,z,t,cond,k=1,d=0.,skip=None,diag=None):
        kv,mask,cm,text,extra,_=cond
        a=self.action
        assert k in (1,2) and (k==1 or self.loop is not None)
        if skip is not None: assert not self.training and k==2 and skip in range(16,22)
        with torch.no_grad() if self.loop is not None else contextlib.nullcontext():
            emb=a.time_embedding(sinusoidal_embedding_1d(a.freq_dim,t))
            c=a.time_projection(emb).unflatten(1,(6,D))+self.step_condition(t.new_full(t.shape,d))
            x=a.action_encoder(z)
            rot=a.get_freqs(z.shape[1])
            for i in range(21):
                x=self._action(a.blocks[i],x,rot,c,kv[i],mask,text[i],cm)
                if i==14: anchor=x
            first=x
        if k==2:
            u,c2=self.loop(anchor,first,c)
            for j,block in enumerate(self.blocks_16_21_r2):
                i=j+15
                if skip!=i+1: u=self._action(block,u,rot,c2,kv[i],mask,extra[j],cm)
            x=first+torch.sigmoid(self.loop.b2).to(first.dtype)*(u-first)
            if diag is not None:
                diff=(x.detach().float()-first.detach().float()).flatten(1)
                diag['delta']=diff.norm(dim=1)/(first.detach().float().flatten(1).norm(dim=1)+1e-8)
        for i in range(21,30):
            x=self._action(a.blocks[i],x,rot,c,kv[i],mask,text[i],cm)
        return a.post(x)

    def rollout(self,z,cond,k,n):
        times,dt=FM.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
        for j in range(n):
            z=z+self.velocity(z,times[j].expand(len(z)),cond,k,1/n)*dt[j]
        return z



def load_p1(raw):
    assert raw['name']=='ep6'
    with torch.device('meta'):
        net=R06()
    result=net.load_state_dict(raw['params'],strict=True,assign=True)
    assert not result.missing_keys and not result.unexpected_keys
    net.video.freqs=precompute_freqs_cis_3d(128)
    net.action.freqs=precompute_freqs_cis(128)
    assert all(p.dtype==torch.float32 for p in net.parameters())
    assert len({p.data_ptr() for p in net.parameters()})==len(list(net.parameters()))
    return net.eval().requires_grad_(False)
