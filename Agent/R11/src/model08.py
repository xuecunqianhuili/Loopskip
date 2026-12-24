"""One shared LoopMoT. Native SDPA, time embedding, step conditioning and Euler grid."""
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from common import OFFICIAL_MODEL, OFFICIAL_SHA, OFFICIAL_STATS_SHA, STATS, read
from loopedwam.models.loop_mot import LoopMoT
from loopedwam.models.elastic import StepCondition, cache_text_kv, action_core, LOSS_WEIGHTS
from loopedwam.models.donors import expert_configs
from loopedwam.models.action_dit import ActionDiT
from loopedwam.models.wan_video_dit import (WanVideoDiT, precompute_freqs_cis, precompute_freqs_cis_3d,
    flash_attention, sinusoidal_embedding_1d)
from loopedwam.models.loopedwam import masked_action_loss
from loopedwam.models.scheduler import WanContinuousFlowMatchScheduler

FM = WanContinuousFlowMatchScheduler(1000,shift=1.)
H = 8

def original():
    return torch.load(OFFICIAL_MODEL, weights_only=False, mmap=True, map_location='cpu')

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        v,a = expert_configs(7)
        self.mot = LoopMoT(dict(video=WanVideoDiT(**v),action=ActionDiT(**a)))
        self.step_condition = StepCondition()
        self.proprio_encoder = nn.Linear(8,4096)
        self.video.use_gradient_checkpointing = True
        self.checkpoint_stride = 3
        self.schedule = [j for _,j in self.mot.virtual_schedule()]
        assert self.schedule == list(range(3)) + list(range(3,9))*4 + [9,10,11]

    @property
    def video(self):
        return self.mot.mixtures['video']

    @property
    def action(self):
        return self.mot.mixtures['action']

    def vision(self, block, x, rot, mod, ctx, cm, mask):
        io = self.mot._build_expert_attention_io(self.video,block,x,rot,mod)
        y = flash_attention(*io[:3],block.num_heads,ctx_mask=mask)
        return self.mot._post(block,io,y,ctx,cm),io[1],io[2]

    def prefill(self,b):
        p = self.proprio_encoder(b['proprio'][:,None]).to(b['context'].dtype)
        ctx = torch.cat((b['context'],p),1)
        mask = torch.cat((b['mask'],torch.ones_like(b['mask'][:,:1])),1)
        lat = b['latents'].float()
        assert tuple(lat.shape[1:]) == (16,1,28,56)
        v = self.video.prepare(x=lat,timestep=lat.new_zeros(len(lat)),context=ctx,context_mask=mask,
                               action=None,fuse_vae_embedding_in_latents=True)
        x = v[0]
        n = x.shape[1]
        assert n == v[9] == 392
        # For one clean frame both admissible slices are all true.
        attn = torch.ones((n+H,n+H),device=x.device,dtype=torch.bool)
        vis = None if self.training else attn[:n,:n]
        keys,values = [],[]
        for slot,j in enumerate(self.schedule):
            fn = partial(self.vision,self.video.blocks[j])
            args = (x,v[5],v[2],v[3],v[4],vis)
            if (self.training and self.video.use_gradient_checkpointing
                    and (slot+1)%self.checkpoint_stride == 0):
                x,k,w = checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False)
            else:
                x,k,w = fn(*args)
            keys.append(k)
            values.append(w)
        # The visual readout and post-KV tail have no action-only target.
        link = x[0,0,0].float()*0
        if self.training:
            for p in self.video.head.parameters():
                link = link + p.flatten()[0]*0
        text = cache_text_kv(self.action,self.action.text_embedding(ctx))
        cm = mask[:,None,:].expand(-1,H,-1)
        return (keys,values,attn[n:],cm,text),link

    def velocity(self,z,t,d,cond):
        assert z.shape[1:] == (H,7)
        keys,values,attention,mask,text = cond
        a = self.action
        emb = a.time_embedding(sinusoidal_embedding_1d(a.freq_dim,t))
        mod = a.time_projection(emb).unflatten(1,(6,a.hidden_dim)) + self.step_condition(d)
        x = action_core(self.mot,a.action_encoder(z),a.get_freqs(H),mod,mask,keys,values,attention,
                        loops=4,text_kv=text)
        return a.post(x)

    @torch.no_grad()
    def rollout(self,b,n):
        assert not self.training
        cond,_ = self.prefill(b)
        z = b['noise']
        times,dt = FM.build_inference_schedule(n,z.device,z.dtype)
        d = z.new_full((len(z),),1/n)
        for t,delta in zip(times,dt):
            z = z + delta*self.velocity(z,t.expand(len(z)),d,cond)
        return z

    def forward(self,b):
        cond,link = self.prefill(b)
        clean,noise,pad = b['action'],b['noise'],b['pad']
        m = len(clean)//4
        assert m*4 == len(clean) and m >= 1
        # Random permutation in the epoch sampler. First quarter uses on-grid macrosteps.
        denom = torch.tensor([8,5,4,2],device=clean.device)[torch.randint(4,(m,),device=clean.device)]
        grid = (b['u'][:m]*denom).floor()+1
        d = denom.float().reciprocal()
        tau = torch.cat((grid/denom,b['u'][m:]))
        z = torch.lerp(clean,noise,tau[:,None,None])
        v = self.velocity(z,tau*1000,F.pad(d,(0,len(clean)-m)),cond).float()
        with torch.no_grad():
            k,w,att,mask,text = cond
            small = ([x[:m] for x in k],[x[:m] for x in w],att,mask[:m],[(x[:m],y[:m]) for x,y in text])
            half = d/2
            v1 = self.velocity(z[:m],tau[:m]*1000,half,small).float()
            mid = z[:m]-half[:,None,None]*v1
            v2 = self.velocity(mid,(tau[:m]-half)*1000,half,small).float()
            target = (v1+v2)*.5
        valid = b['valid'].float()
        fm = masked_action_loss(v[m:],noise[m:]-clean[m:],pad[m:])*FM.training_weight(tau[m:]*1000)
        local = masked_action_loss(v[:m],target,pad[:m])
        # End and grip are supervised by real data only on steps reaching t=0.
        endpoint = z[:m]-d[:,None,None]*v[:m]
        end = masked_action_loss(endpoint,clean[:m],pad[:m])
        # Min-Max [0,1] -> [-1,1] gives 1-2g = -a_normalized.
        grip = F.softplus(-5*clean[:m,:,6].sign()*endpoint[:,:,6])
        grip = (grip*(~pad[:m])).sum(1)/(~pad[:m]).sum(1).clamp_min(1)
        last = (grid==1).float()
        sc = local*LOSS_WEIGHTS['local']+last*(.5*end+.1*grip)
        a = (fm*valid[m:]).sum()
        s = (sc*valid[:m]).sum()
        loss = LOSS_WEIGHTS['anchor']*a + s + link
        return loss, torch.stack([loss.detach(),a.detach(),s.detach(),valid[m:].sum(),valid[:m].sum()])

def load(device):
    src = original()
    assert src['action_loops']==src['video_loops']==4
    with torch.device('meta'):
        net = Policy()
    net.mot.load_state_dict(src['mot'],strict=True,assign=True)
    net.action.load_state_dict(src['student_action'],strict=True,assign=True)
    net.proprio_encoder.load_state_dict(src['proprio_encoder'],strict=True,assign=True)
    net.step_condition.load_state_dict(src['step_condition'],strict=True,assign=True)
    net.video.freqs = precompute_freqs_cis_3d(128)
    net.action.freqs = precompute_freqs_cis(128)
    assert all(p.dtype==torch.float32 and p.requires_grad for p in net.parameters())
    assert len(net.state_dict()) == len(list(net.parameters()))
    return net.to(device)

def evaluation_payload(ema,step):
    def sub(prefix):
        return {k[len(prefix):]:v for k,v in ema.items() if k.startswith(prefix)}
    src = original()
    meta = {k:v for k,v in src.items() if k not in ['mot','student_action','proprio_encoder','step_condition',
                                                      'transport_config','training_state','step']}
    return dict(**meta,mot=sub('mot.'),student_action=sub('mot.mixtures.action.'),step_condition=sub('step_condition.'),
                proprio_encoder=sub('proprio_encoder.'),step=step,horizon=8,stats=read(STATS),
                stats_sha256=OFFICIAL_STATS_SHA,source_sha256=OFFICIAL_SHA,
                transport_config=dict(end_prefix=8,gripper_loss=True,step_cond=True,loops=4),
                training_state=dict(update=step,ema=True))
