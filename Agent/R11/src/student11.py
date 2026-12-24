"""Optional one-epoch student. Instantiation and every training gate require the locked 42 trigger."""
import math
from pathlib import Path
import os
import sys

import torch
from torch import nn

from common import OUT, STATS, C, SEED, read, digest, save
from model08 import FM, sinusoidal_embedding_1d
from paths11 import PLANS
from policy09 import (RANK, TARGETS, inject, adapters, factors, assign, load_policy,
                      _block, _block_attn)
from state09 import hashstate
from loopedwam.data.normalizer import load_normalizers


C3 = OUT.parent / 'R09/weights/C_ep3_merged.pt'
C3_SHA = '97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
N_UPDATES = 2170
STAT_KEYS = ('main','fm','sc','nfm','nsc','gt','teacher','valid_steps',
             'physical_first6_sqsum','grip_cmd_errors')


def require_trigger():
    for name in ('decision_42','manifest'):
        p = OUT/f'plans/{name}.json'
        assert p.with_suffix('.sha256').read_text()==f'{digest(p)}  {p.name}\n'
    decision = read(OUT/'plans/decision_42.json')
    if decision.get('trigger') is not True:
        raise RuntimeError('M1 disabled by 42 decision')
    assert decision['model']=='C3' and decision['noise_seed']==42
    for route in 'AB':
        row=decision['scores'][route]
        assert not row['basic'] and (row['success']<1900 or row['long']<450)
    assert read(OUT/'plans/manifest.json')['training']['source'] == C3_SHA
    assert read(C/'gates_C3.json')['sha256'] == C3_SHA
    assert read(C/'gates_C3.json')['status'] == 'PASS'


def amp(dev):
    dev = torch.device(dev)
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type=='cuda',cache_enabled=False)


def distill_noise(step, positions):
    """Independent deterministic stream indexed by update and original global sample position."""
    assert 1 <= step <= N_UPDATES
    positions = list(map(int, positions))
    assert len(set(positions)) == len(positions) and all(0<=p<128 for p in positions)
    g = torch.Generator(device='cpu')
    rows = []
    for p in positions:
        g.manual_seed(0x31100000 + SEED + (step-1)*128 + p)
        rows.append(torch.randn((8,7), generator=g, dtype=torch.float32, device='cpu'))
    return torch.stack(rows)


def fast_path(step):
    assert 1 <= step <= N_UPDATES
    return 'A' if step%2 else 'B'


def insert_zero(action):
    assert len(TARGETS)==len(set(TARGETS))==24 and RANK==32 and SEED==42
    # Kaiming A, zero B, alpha/rank=1. Initialization is independent of DDP rank and sampler.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        inject(action)
    assert all(m.B.count_nonzero().item()==0 for m in adapters(action).values())


def _fast_velocity(policy, z, time, d, cond, route):
    """Same slot map and block implementation as deployment, non-reentrant SDPA recompute in training."""
    assert route in ('A','B')
    a = policy.action
    keys, values, attention, mask, text = cond
    t = a.time_embedding(sinusoidal_embedding_1d(a.freq_dim, time))
    tmod = a.time_projection(t).unflatten(1, (6, a.hidden_dim)) + policy.step_condition(d)
    freqs, x = a.get_freqs(8), a.action_encoder(z)
    checkpointed = policy.training and torch.is_grad_enabled() and a.use_gradient_checkpointing
    for slot in PLANS[route]['slots']:
        fn = _block_attn if checkpointed and slot>=3 else _block
        x = fn(policy.mot, policy.schedule[slot], slot, x, freqs, tmod, mask,
               keys, values, attention, text)
    return a.post(x)


def _rollout(policy, init, cond, route, trace=None):
    z = init
    n = PLANS[route]['N']
    times, deltas = FM.build_inference_schedule(n, z.device, z.dtype, shift_override=1.)
    d = z.new_full((len(z),), 1/n)
    for j in range(n):
        t = times[j].expand(len(z))
        v = (policy.velocity(z,t,d,cond) if route=='S'
             else _fast_velocity(policy,z,t,d,cond,route))
        # Both steps, including the final action coda, remain in the autograd graph.
        z = z + v*deltas[j]
        if trace is not None:
            trace[f'v{j}'] = v
            trace[f'z{j}'] = z
    return z


def _d_sum(x,y,valid):
    sq = (x.float()-y.float()).square()
    return ((sq[:,:,:6].mean(-1)+.1*sq[:,:,6])*valid).sum()


def normalized(main,gt,teacher,world,valid_windows,valid_steps):
    """For each microbatch use *global* counts over all ranks and all accumulation slices."""
    assert valid_windows>0 and valid_steps>0
    return main*(world/valid_windows)+.5*(gt+teacher)*(world/valid_steps)


class Experiment(nn.Module):
    def __init__(self,path=C3):
        super().__init__()
        require_trigger()
        assert digest(path)==C3_SHA
        self.policy = load_policy(path)
        self.teacher = load_policy(path)
        self.teacher.requires_grad_(False).eval()
        # Immutable visual tower shared. Action tensors are separate and the teacher has no adapters.
        self.teacher.mot.mixtures['video'] = self.policy.video
        self.policy.action.use_gradient_checkpointing = True
        self.teacher.action.use_gradient_checkpointing = False
        insert_zero(self.policy.action)
        norm = load_normalizers(STATS,'min/max')['action']
        self.register_buffer('scale',norm.scale,persistent=False)
        self.register_buffer('offset',norm.offset,persistent=False)
        self.check()

    @property
    def lora(self):
        return factors(self.policy.action)

    def restore(self,state):
        assign(self.lora,state['lora'])

    def train(self,mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def check(self):
        assert self.teacher.video is self.policy.video and self.teacher.action is not self.policy.action
        assert not self.teacher.training and not any(p.requires_grad for p in self.teacher.parameters())
        params = self.lora
        assert {id(p) for p in self.parameters() if p.requires_grad} == {id(p) for p in params.values()}
        assert len(set(map(id,params.values())))==len(params)==48
        assert sum(p.numel() for p in params.values())==1572864
        assert all(p.dtype==torch.float32 for p in self.parameters())
        assert not hasattr(self,'head')
        assert all(not m.base.weight.requires_grad for m in adapters(self.policy.action).values())

    def forward(self,b,step,trace=None):
        """Unreduced losses + detached sums. Use normalized() before backward."""
        route = fast_path(step)
        assert b['choice'].shape==(len(b['action'])//4,)
        noise = b['aux_noise']
        assert noise.dtype==torch.float32 and noise.shape==b['action'].shape and noise.shape[1:]==(8,7)
        assert not self.teacher.training
        with torch.no_grad():
            # Text embeddings and text K/V are frozen too. All paths see this exact observation.
            cond, link = self.policy.prefill(b)
            target = _rollout(self.teacher,noise,cond,'S')
        main,stats = self.policy.main_loss(b,cond,link,trace)
        pred = _rollout(self.policy,noise,cond,route,trace)
        valid = b['valid'][:,None].bool() & ~b['pad']
        gt = _d_sum(pred,b['action'],valid)
        teacher = _d_sum(pred,target.detach(),valid)
        if trace is not None:
            trace.update(fast=pred,teacher=target,route=route)
        with torch.no_grad():
            px,tx = [(v.float()-self.offset)/self.scale for v in (pred,b['action'])]
            first6 = ((px[:,:,:6]-tx[:,:,:6]).square()*valid[:,:,None]).sum()
            wrong = (((1-2*px[:,:,6]).sign()!=(1-2*tx[:,:,6]).sign()) & valid).sum()
            extra = torch.stack([gt.detach(),teacher.detach(),valid.sum(),first6,wrong])
            report = torch.cat([stats,extra])
        return main,gt,teacher,report


def _gradient_table(loss, named):
    grads = torch.autograd.grad(loss,tuple(named.values()),retain_graph=True,allow_unused=False)
    assert all(torch.isfinite(g).all() and g.dtype==torch.float32 for g in grads)
    values = {k:float(g.norm()) for k,g in zip(named,grads,strict=True)}
    # At B=0 the analytical derivative of A is zero, while B must receive a gradient.
    assert all(x==0 for k,x in values.items() if k.endswith('.A'))
    assert all(x>0 for k,x in values.items() if k.endswith('.B'))
    return values


def _graph_hash(objectives,leaves):
    """Compare the reachable autograd DAG, including the identity of all 48 named leaves."""
    names={id(p):name for name,p in leaves.items()}
    nodes=[]
    indices={}
    def index(node):
        if node is None:
            return -1
        if id(node) not in indices:
            indices[id(node)]=len(nodes)
            nodes.append(node)
        return indices[id(node)]
    roots=[index(x.grad_fn) for x in objectives]
    assert min(roots)>=0
    seen=set()
    records=[]
    # Keep the wrappers alive until the end so an id cannot be reused during traversal.
    for node in nodes:
        leaf=None
        if hasattr(node,'variable'):
            leaf=names[id(node.variable)]
            seen.add(leaf)
        edges=[(index(source),slot) for source,slot in node.next_functions]
        records.append((type(node).__name__,leaf,edges))
    assert seen==set(leaves)
    return hashstate((roots,records))


def _training_reference(net,b,step):
    """Independently construct differentiable zero-increment leaves, keeping all kernels active."""
    names={id(p):name for name,p in net.named_parameters() if p.requires_grad}
    shadow={}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        for name,p in net.lora.items():
            x=torch.zeros_like(p,device='cpu')
            if name.endswith('.A'):
                nn.init.kaiming_uniform_(x,a=math.sqrt(5))
            shadow[name]=nn.Parameter(x.to(p.device))
    assert hashstate(shadow)==hashstate(net.lora)
    state={names[id(p)]:shadow[name] for name,p in net.lora.items()}
    trace={}
    with amp(b['action'].device):
        main,gt,teacher,stats=torch.func.functional_call(
            net,state,(b,step),dict(trace=trace),tie_weights=False,strict=False)
    assert all(trace[k].requires_grad for k in ('v0','v1','z0','z1','fast'))
    return hashstate(stats),hashstate(trace),_graph_hash((main,gt,teacher),shadow)


def gradient_gate(net,b):
    """Run on an unwrapped, freshly initialized student on each rank before DDP."""
    require_trigger()
    net.train()
    net.check()
    assert all(torch.count_nonzero(m.B)==0 for m in adapters(net.policy.action).values())
    assert b['valid'].all() and torch.is_grad_enabled()
    device=b['action'].device
    frozen = hashstate({k:p for k,p in net.named_parameters() if not p.requires_grad})
    initial = hashstate(net.lora)
    clean = {}
    for step in (1,2):
        ref_stats,ref_trace,ref_graph = _training_reference(net,b,step)
        layers = adapters(net.policy.action)
        for m in layers.values():
            m.count=0
        tr = {}
        with amp(device):
            main,gt,teacher,stats = net(b,step,trace=tr)
        assert hashstate(stats)==ref_stats and hashstate(tr)==ref_trace
        assert _graph_hash((main,gt,teacher),net.lora)==ref_graph
        assert not tr['teacher'].requires_grad and not tr['sc'].requires_grad
        assert tr['route']==('A' if step==1 else 'B')
        assert all(tr[k].requires_grad for k in ('v0','v1','z0','z1','fast'))
        # The full main path calls every core projection 4 times in each of its 3 velocity calls.
        calls = {k:m.count for k,m in layers.items()}
        for k,v in calls.items():
            i = int(k.split('.')[1])
            assert v==12+2*sum(net.policy.schedule[s]==i for s in PLANS[tr['route']]['slots'])
        # Verify the second velocity actually depends on the first one, excluding the Euler bypass.
        chain = torch.autograd.grad(tr['v1'],tr['v0'],torch.ones_like(tr['v1']),retain_graph=True)[0]
        assert torch.isfinite(chain).all() and chain.count_nonzero()>0
        grads = {k:_gradient_table(v,net.lora) for k,v in [('main',main),('gt',gt),('teacher',teacher)]}
        assert all(p.grad is None for p in net.parameters())
        valid = (b['valid'][:,None] & ~b['pad']).sum().item()
        assert int(stats[7])==valid
        for val,target in ((gt,b['action']),(teacher,tr['teacher'])):
            err=(tr['fast'].detach()-target).double()[~b['pad']]
            expected=err[:,:6].square().sum()/6 + .1*err[:,6].square().sum()
            torch.testing.assert_close(val.double(),expected,rtol=1.e-5,atol=1.e-6)
        clean[tr['route']]=dict(identical=True,graph_sha256=ref_graph,trace_sha256=ref_trace,calls=calls,chain_norm=float(chain.float().norm()),
                                gradients=grads,stats=stats.tolist(),teacher_hash=hashstate(tr['teacher']))
        del main,gt,teacher,tr,val,target,err,expected
    assert clean['A']['teacher_hash']==clean['B']['teacher_hash']
    assert frozen==hashstate({k:p for k,p in net.named_parameters() if not p.requires_grad})
    assert initial==hashstate(net.lora)
    return dict(status='PASS',initial=initial,frozen=frozen,routes=clean,grads_present=48,
                zero_initial_A_grad=True,teacher_frozen=True)


@torch.inference_mode()
def trace_deployment(policy, native=False):
    from gates11 import deployment,reference,signature
    source = C/'four_suites.pt'
    assert digest(source)==read(C/'gates_C3.json')['obs_meta']['sha256']
    obs=torch.load(source,map_location='cpu',weights_only=True)
    result={}
    for seed in (42,43):
        policy.noise_seed=seed
        for active in (4,3,1):
            inputs={k:v.clone() if torch.is_tensor(v) else list(v) for k,v in obs.items()}
            for i in range(active,4):
                inputs['images'][i]=policy.pad_image
                inputs['states'][i]=torch.as_tensor(policy.pad_state)
                inputs['prompts'][i]=policy.pad_prompt
            args=policy.inputs(inputs['images'],inputs['states'],inputs['prompts'])
            for route in 'SCAB':
                values=(reference(policy,args,route) if native else deployment(policy,args,route)[0])
                result[f'{seed}/{active}/{route}']={k:signature(v) for k,v in values.items()}
    return result


def deployment_gate(net=None):
    from devices import require,MAP
    from paths11 import Resident
    require_trigger()
    idx=int(os.environ['R08_GPU'])
    require(idx)
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ and torch.cuda.device_count()==1
    assert digest(C3)==C3_SHA
    resident = Resident('zero',C3)
    ref = trace_deployment(resident,native=True)
    prior = read(C/'gates_C3.json')['traces']
    assert all(prior[k]['deployed']==row for k,row in ref.items())
    action=resident.net.student_action
    insert_zero(action)
    action.to(resident.device).eval()
    if net is not None:
        assert hashstate(factors(action))==hashstate(net.lora)
    deployed = trace_deployment(resident)
    assert ref==deployed
    return dict(status='PASS',base_sha256=C3_SHA,initial=hashstate(factors(action)),
                source=digest(__file__),uuid=MAP[idx]['visible'],pid=os.getpid(),
                traces=deployed,bitwise=True,rank=32,alpha=32,dropout=0.)


if __name__=='__main__':
    if sys.argv[1:]!=['deployment']:
        raise SystemExit('expected deployment')
    result=deployment_gate()
    save(C/'zero_deployment.json',result)
    print(result['status'],result['initial'])
