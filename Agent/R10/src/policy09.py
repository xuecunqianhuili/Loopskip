"""H8 single policy and training-only observation of action block (slot 26)."""
from common import *
from model08 import (Policy,torch,nn,F,FM,precompute_freqs_cis,precompute_freqs_cis_3d,
                     sinusoidal_embedding_1d,masked_action_loss,LOSS_WEIGHTS)
from loopedwam.models.elastic import _block, flash_attention, modulate
import math,contextlib
from torch.utils.checkpoint import checkpoint
RANK=32
INIT=OUT/'plans/init.pt'
TARGETS=tuple(f'blocks.{i}.self_attn.{a}' for i in range(3,9) for a in 'qkvo')
def payload(path=BASE):
    p=torch.load(path,weights_only=False,mmap=True,map_location='cpu')
    assert p['format_version']=='loopwam-s-v1' and p['video_loops']==p['action_loops']==4
    assert p['stats']==read(STATS) and digest(STATS)==p['stats_sha256']==OFFICIAL_STATS_SHA
    assert p['horizon']==p['transport_config']['end_prefix']==8
    if path==BASE:
        assert p['step']==65100 and p['training_state']=={'update':65100,'ema':True}
    act={k[16:]:v for k,v in p['mot'].items() if k.startswith('mixtures.action.')}
    assert act.keys()==p['student_action'].keys()
    for k,x in act.items():
        assert torch.equal(x,p['student_action'][k]),k
    return p

def load_policy(path=BASE):
    src=payload(path)
    with torch.device('meta'): net=TrainPolicy()
    for name in ('mot','proprio_encoder','step_condition','student_action'):
        module=net.action if name=='student_action' else getattr(net,name)
        module.load_state_dict(src[name],strict=True,assign=True)
    net.video.freqs=precompute_freqs_cis_3d(128)
    net.action.freqs=precompute_freqs_cis(128)
    net.video.use_gradient_checkpointing=False
    assert all(p.dtype==torch.float32 and not p.is_meta for p in net.parameters())
    assert len(net.state_dict())==len(list(net.parameters()))
    return net.requires_grad_(False)

class ScaleVJP(torch.autograd.Function):
    """Apply lambda at the FP32 leaves, not inside rounded BF16 activation gradients."""
    @staticmethod
    def forward(ctx,x,scale):
        ctx.scale=scale
        return x.view_as(x)
    @staticmethod
    def backward(ctx,g):
        assert g.dtype==torch.float32
        return g*ctx.scale,None

class Adapter(nn.Module):
    def __init__(self,linear):
        super().__init__()
        assert type(linear)==nn.Linear
        self.base=linear
        self.A=nn.Parameter(torch.empty(RANK,linear.in_features))
        self.B=nn.Parameter(torch.zeros(linear.out_features,RANK))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.aux_scale=None
        self.count=0
    def forward(self,x):
        self.count+=1
        a,b=self.A,self.B
        if self.aux_scale is not None:
            a,b=ScaleVJP.apply(a,self.aux_scale),ScaleVJP.apply(b,self.aux_scale)
        return self.base(x)+F.linear(F.linear(x,a),b)

def inject(action):
    for name in TARGETS:
        parent,field=name.rsplit('.',1)
        m=action.get_submodule(parent)
        setattr(m,field,Adapter(getattr(m,field)))
def adapters(action):
    return {k:action.get_submodule(k) for k in TARGETS}
def factors(action):
    return {k+'.'+name:getattr(m,name) for k,m in adapters(action).items() for name in ('A','B')}
def clone(state):
    return {k:v.detach().clone() for k,v in state.items()}
@torch.no_grad()
def assign(params,d):
    assert params.keys()==d.keys()
    for k,p in params.items():
        assert d[k].shape==p.shape and p.dtype==d[k].dtype==torch.float32
        p.copy_(d[k])

def _block_attn(mot, index, slot, x, freqs, tmod, context_mask, keys, values, mask, text_kv):
    """One action block: self-attention over [video cache slot, actions], cross-attention with cached text K/V."""
    block = mot.mixtures['action'].blocks[index]
    io = mot._build_expert_attention_io(mot.mixtures['action'], block, x, freqs, tmod)
    def mixed_attn(q, k, v, vk, vv):
        return mot._mixed_attention(q, torch.cat((vk, k), 1), torch.cat((vv, v), 1), mask)
    mixed = checkpoint(mixed_attn, io[0], io[1], io[2], keys[slot], values[slot],
                       use_reentrant=False, preserve_rng_state=False)
    x = block.gate(io[3], io[4], block.self_attn.o(mixed))
    ca = block.cross_attn
    q = ca.norm_q(ca.q(block.norm3(x)))
    k, v = text_kv[index]
    x = x + ca.o(flash_attention(q, k, v, ca.num_heads, ctx_mask=context_mask.unsqueeze(1)))
    return block.gate(x, io[7], block.ffn(modulate(block.norm2(x), io[5], io[6])))


class TrainPolicy(Policy):
    def _action_tokens(self, x, freqs, mod, cond, stop, scale=None):
        keys, values, att, mask, text = cond
        layers = tuple(adapters(self.action).values()) if scale is not None else ()
        assert stop in (27, 30)
        active = self.training and torch.is_grad_enabled() and self.action.use_gradient_checkpointing
        # Only attention recomputes. ScaleVJP stays on the original LoRA nodes, outside checkpoint replay.
        for layer in layers:
            layer.aux_scale = scale
        try:
            for slot in range(stop):
                fn = _block_attn if active and slot >= 3 else _block
                x = fn(self.mot, self.schedule[slot], slot, x, freqs, mod, mask, keys, values, att, text)
        finally:
            for layer in layers:
                layer.aux_scale = None
        return x


    def velocity(self,z,t,d,cond):
        a=self.action
        if not (self.training and torch.is_grad_enabled() and getattr(a,'use_gradient_checkpointing',False)):
            return super().velocity(z,t,d,cond)
        emb=a.time_embedding(sinusoidal_embedding_1d(a.freq_dim,t))
        mod=a.time_projection(emb).unflatten(1,(6,a.hidden_dim))+self.step_condition(d)
        return a.post(self._action_tokens(a.action_encoder(z),a.get_freqs(8),mod,cond,30))

    def h4(self,eps,cond,scale):
        a=self.action
        times,_=FM.build_inference_schedule(5,eps.device,eps.dtype)
        t=times[0].expand(len(eps))
        emb=a.time_embedding(sinusoidal_embedding_1d(a.freq_dim,t))
        mod=a.time_projection(emb).unflatten(1,(6,a.hidden_dim))+self.step_condition(eps.new_full((len(eps),),.2))
        x=self._action_tokens(a.action_encoder(eps),a.get_freqs(8),mod,cond,27,scale)
        assert self.schedule[26]==8 and x.shape==(len(eps),8,512)
        return x

    def main_loss(self,b,cond,link,trace=None):
        clean,noise,pad = b['action'],b['noise'],b['pad']
        m = len(clean)//4
        assert m*4 == len(clean) and m >= 1
        # Random permutation in the epoch sampler. First quarter uses on-grid macrosteps.
        denom = torch.tensor([8,5,4,2],device=clean.device)[b['choice']]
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
        if trace is not None:
            trace.update(sc=target,fm=noise[m:]-clean[m:],tau=tau,d=d,v=v,clean=clean,z=z)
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

class Experiment(nn.Module):
    def __init__(self,init=True):
        super().__init__()
        self.policy=load_policy()
        self.policy.action.use_gradient_checkpointing=True
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            inject(self.policy.action)
            self.head=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,512))
        if init:
            assert digest(INIT)==read(C/'initial.json')['init_sha256']
            self.restore(torch.load(INIT,weights_only=True,map_location='cpu'))
        self.check()
    @property
    def lora(self): return factors(self.policy.action)
    def check(self):
        ps=list(self.lora.values())+list(self.head.parameters())
        ids=set(map(id,ps))
        assert len(ids)==len(ps)==54 and ids=={id(p) for p in self.parameters() if p.requires_grad}
        assert sum(v.numel() for v in self.lora.values())==1572864
        assert self.head[-1].weight.detach().ne(0).any()
    def restore(self,state):
        assign(self.lora,state['lora'])
        self.head.load_state_dict(state['head'],strict=True)
    def forward(self,b,arm,lam=1.,trace=None):
        assert arm in ('F','C','only')
        with torch.no_grad(): cond,link=self.policy.prefill(b)
        main,stat=self.policy.main_loss(b,cond,link,trace)
        if arm=='only':return main,None,stat
        h=self.policy.h4(b['aux_noise'],cond,lam)
        inp=h.detach() if arm=='C' else h
        yhat=self.head(inp.mean(1)).float().reshape(-1,2,16,4,4)
        y=b['delta'].detach()
        err=(yhat-y).square().flatten(1).mean(1)
        future=(err*b['future_mask']).sum()
        if trace is not None: trace.update(h4=h,pred=yhat,err=err)
        return main,future,stat

def initialize():
    assert digest(BASE)==BASE_SHA
    model=Experiment(init=False)
    ms=adapters(model.policy.action)
    assert len(set(map(id,ms.values())))==24
    data=dict(lora=clone(model.lora),head=model.head.state_dict())
    if INIT.exists():
        other=torch.load(INIT,weights_only=True)
        assert all(torch.equal(v,other[k][l]) for k,m in data.items() for l,v in m.items())
    else:
        p=INIT.with_suffix('.tmp')
        torch.save(data,p)
        p.replace(INIT)
    for arm in ('C','F'):
        t=INIT.with_name('init_'+arm+'.pt')
        if not t.exists():os.link(INIT,t)
        assert t.samefile(INIT)
    INIT.chmod(0o400)
    aliases=payload()
    obj=dict(base=str(BASE),base_sha256=BASE_SHA,stats_sha256=OFFICIAL_STATS_SHA,format=aliases['format_version'],
        step=aliases['step'],ema=aliases['training_state'],aliases_equal=len(aliases['student_action']),
        aliases_same_storage=sum(aliases['mot']['mixtures.action.'+k].data_ptr()==v.data_ptr() for k,v in aliases['student_action'].items()),
        strict_load_order=['mot','proprio_encoder','step_condition','student_action'],
        schedule=model.policy.schedule,init_sha256=digest(INIT),init_groups=['C','F'],
        modules=[dict(name=k,shape=list(v.base.weight.shape),module_id=id(v),A_id=id(v.A),B_id=id(v.B),
                      parameters=v.A.numel()+v.B.numel(),slots=[j for j,i in enumerate(model.policy.schedule) if i==int(k.split('.')[1])])
            for k,v in ms.items()],lora=sum(v.numel() for v in model.lora.values()),
            head=sum(v.numel() for v in model.head.parameters()),frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad))
    assert all(v.B.count_nonzero()==0 for v in ms.values())
    if not (C/'initial.json').exists():save(C/'initial.json',obj)
    print({k:v for k,v in obj.items() if k!='modules'})
if __name__=='__main__':initialize()
