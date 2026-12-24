"""R10F continuation of the original F graph. No new tensors are sampled for the head or adapters."""
from state09 import *
import state09
from streamf import *
from policy09 import Adapter,Experiment,nn,adapters,TARGETS,load_policy
from gates09 import amp,frozen_hash
from devices import MAP,now
import subprocess
IDENT=read(P/'identity.json')
LAM=read(C/'calibration.json')['lambda']
RATES=tuple(v for v in lr(START))
def origin():
    assert digest(F3)==IDENT['F3']
    q=verified(F3)
    cc=q['contract']
    assert cc['config']==read(R9/'plans/manifest.json') and cc['arm']=='F' and q['epoch']==3
    assert cc['calibration_sha256']==digest(C/'calibration.json')==digest(R9/'checks/calibration.json')
    assert cc['lam']==LAM==read(R9/'checks/train_F.json')['lambda_value']
    assert cc['config']['train_topology']==[MAP[r] for r in range(8)]
    assert cc['base']==str(BASE) and cc['config']['base_sha256']==BASE_SHA
    assert cc['precision']==dict(amp='BF16',scaler=None,params='FP32',ema='FP32',optimizer='FP32')
    validate(q,cc,START)
    assert hashstate(q['lora'])!=hashstate(q['ema'])==read(R9/'checks/train_F.json')['ema_sha256']
    assert q['data_cursor']==START and len(q['rng_states'])==8
    return q
class LoRA(Adapter):
    def __init__(self,base,a,b):
        nn.Module.__init__(self)
        self.base=base;self.aux_scale=None;self.count=0
        assert a.shape==(32,base.in_features) and b.shape==(base.out_features,32)
        self.A=nn.Parameter(a.detach().clone());self.B=nn.Parameter(b.detach().clone())
class FullF(Experiment):
    def __init__(self,src):
        nn.Module.__init__(self)
        self.policy=load_policy()
        self.policy.action.use_gradient_checkpointing=True
        for path in TARGETS:
            module,k=path.rsplit('.',1)
            obj=self.policy.action.get_submodule(module)
            setattr(obj,k,LoRA(getattr(obj,k),src['lora'][path+'.A'],src['lora'][path+'.B']))
        with torch.device('meta'):
            self.head=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,512))
        self.head.load_state_dict(clone(src['head']),strict=True,assign=True)
        self.check()
        assert hashstate(self.head.state_dict())==hashstate(src['head'])
        assert all(p.dtype==torch.float32 and not p.is_meta for p in self.parameters())
        assert len(adapters(self.policy.action))==24 and len(self.lora)==48
    def forward(self,b,arm='F',lam=LAM,trace=None):
        assert arm=='F' and lam==LAM
        return super().forward(b,arm,lam,trace)
def fixed(t):
    assert START<=t<=END
    return [dict(step=t,lr=v,next_lr=v,start=START+1,end=END,policy='fixed_6510_actual') for v in RATES]
class State(Optim):
    def __init__(self,net,src):
        super().__init__(net)
        self.cursor=src['step']
        if self.cursor==START:super().restore(src)
        else:
            assert src['schedulers']==fixed(self.cursor)
            self.net.restore(src);assign(self.ema,src['ema'])
            for o,q in zip(self.opt,src['optimizers'],strict=True):o.load_state_dict(q)
        for k,v in [('head',net.head.state_dict()),('lora',net.lora),('ema',self.ema),('optimizers',[o.state_dict() for o in self.opt])]:
            assert hashstate(v)==hashstate(src[k]),k
        self.check()
    def check(self):
        assert [id(x) for x in self.groups[0]]==[id(x) for x in self.net.lora.values()]
        for i,o in enumerate(self.opt):
            assert len(o.state)==(48,6)[i]
            for j,g in enumerate(o.param_groups):
                assert g['betas']==(.9,.999) and g['eps']==1e-8 and g['weight_decay']==(.01 if j==0 else 0.)
                assert g['lr']==RATES[i] and g['fused']
                assert all(x.ndim>1 if j==0 else x.ndim==1 for x in g['params'])
        assert len(self.opt[0].param_groups)==1 and len(self.opt[1].param_groups)==2
    @torch.no_grad()
    def update(self,t):
        assert t==self.cursor+1 and t<=END
        torch._foreach_mul_([p.grad for p in self.groups[1]],LAM)
        norms=[torch.nn.utils.clip_grad_norm_(ps,1.,foreach=True,error_if_nonfinite=True).item() for ps in self.groups]
        for i,o in enumerate(self.opt):
            assert all(g['lr']==RATES[i] for g in o.param_groups)
            o.step();o.zero_grad(set_to_none=True)
        torch._foreach_lerp_(list(self.ema.values()),self.groups[0],.001)
        self.cursor=t
        return norms
    def dump(self):
        return dict(step=self.cursor,added=self.cursor-START,lora=self.net.lora,head=self.net.head.state_dict(),ema=self.ema,
                    optimizers=[o.state_dict() for o in self.opt],schedulers=fixed(self.cursor))
def proc(*cmd):
    return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()
def audit():
    assert not (C/'G0_assets.json').exists()
    x=origin()
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    assert read(C/'inputs.json')['size']==SIZE and read(C/'inputs.json')['episodes']==1712
    assert read(C/'future_reencode.json')['signature']==read(C/'future_cpu.json')['signature']
    for k in ('future_reencode','future_sources','sample_audit','windows','future_cpu'):assert read(C/f'{k}.json')['status']=='PASS'
    assert read(C/'future_sources.json')['sha256']==read(C/'future_cpu.json')['signed']['source']
    ds,f=data()
    bd=future.check_boundaries(ds,f)
    assert bd['episodes']==1712 and bd['probe80_valid']==80
    s=future.statistics(f.z,dict(target=f.target.numpy()))
    assert torch.equal(s,f.scale)
    for k,h in x['contract']['config']['sources'].items():assert digest(k)==h,k
    for k,h in x['contract']['config']['locked'].items():assert digest(R9/k)==h,k
    for src in ['model08','state09','policy09','gates09','data08','future09','sampling09']:
        path=f'src/{src}.py'
        assert digest(OUT/path)==digest(R9/path)
    with (R9/'logs/train_F.csv').open() as fp:rows=list(csv.DictReader(fp))
    last=rows[-1]
    actual=[float(last[k]) for k in ('lr_lora','lr_head')]
    assert len(rows)==6510 and actual==list(RATES)==[v['lr'] for v in x['schedulers']]
    assert x['schedulers']==scheduler(START)
    history={}
    for q in [R9,R10]:
        reports=read(q/'checks/final_validation.json')
        assert reports['report_sha256']==digest(q/'RETURN.md') and reports['status']=='PASS'
        assert read(q/'STATUS.json')['stage']=='COMPLETE'
        paths=[q/k for k in ['RETURN.md','weights.sha256','STATUS.json','plans/manifest.json','plans/waves.json','checks/final_validation.json','checks/engineering.json','reproduce_commands.sh','logs/commands.jsonl','logs/execution.jsonl']]
        paths+=list((q/'src').rglob('*.py'))+list((q/'review').glob('*.md'))+list((q/'logs').glob('train*.csv'))
        history[q.name]={str(p.relative_to(q)):digest(p) for p in sorted(paths)}
        assert reports['protocol_sha256']=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
        assert reports['topology_sha256']=='ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b'
    git={}
    for k,r in [('repo',ROOT),('upstream',UP),('harness',HARNESS)]:
        cmd=['git','--git-dir='+str(r/'.git'),'--work-tree='+str(r)] if k=='harness' else ['git','-C',str(r)]
        diff=subprocess.check_output([*cmd,'diff','--no-ext-diff','HEAD'])
        (OUT/f'review/{k}.diff').write_bytes(diff)
        git[k]=dict(head=proc(*cmd,'rev-parse','HEAD'),sha256=hashlib.sha256(diff).hexdigest(),diffstat=proc(*cmd,'diff','--stat','HEAD'))
    assert git['harness']['head']==COMMIT
    from devices import check_proc,egl_id
    for i in range(8):check_proc(i); assert egl_id(i)==MAP[i]['visible']
    env={k:json.loads(proc(os.environ[k],'-c','import json,sys,importlib.metadata as m;print(json.dumps(dict(executable=sys.executable,python=sys.version,packages={x.name:x.version for x in m.distributions() if x.name})))')) for k in ('TRAIN','EASY')}
    save(C/'environment.json',dict(utc=now(),git=git,history=history,dependencies=env,devices=MAP,nvidia=proc('nvidia-smi'),cpu=proc('lscpu'),
            memory=proc('free','-b'),storage=proc('df','-h',str(OUT)),uname=proc('uname','-a')))
    model=FullF(x)
    o=State(model,x)
    a=adapters(model.policy.action)
    frozen=frozen_hash(model);assert frozen==read(R9/'checks/train_F.json')['frozen_sha256']
    modules=[dict(name=k,id=id(m),A=id(m.A),B=id(m.B),shape=list(m.base.weight.shape),slots=[i for i,j in enumerate(model.policy.schedule) if j==int(k.split('.')[1])]) for k,m in a.items()]
    assert len({d['id'] for d in modules})==24 and all(len(d['slots'])==4 for d in modules)
    assert len(list(model.head.buffers()))==0
    n=[sum(y.numel() for y in g) for g in o.groups]
    assert n==[1572864,526336]
    rec=dict(status='PASS',utc=now(),frozen=frozen,devices=MAP,modules=modules,params=n,trainable=[k for k,v in model.named_parameters() if v.requires_grad],
             frozen_n=sum(v.numel() for v in model.parameters() if not v.requires_grad),param_ids=[[id(v) for v in g] for g in o.groups],
             alias_count=read(C/'initial.json')['aliases_equal'],load_map=x['contract']['load_map'],base=BASE_SHA,stats=OFFICIAL_STATS_SHA,
             F3=digest(F3),head_buffers=0,hashes={k:hashstate(x[k]) for k in ('lora','head','ema','optimizers','schedulers','rng_states')},
             last_applied=actual,schedulers=x['schedulers'],next_lr=RATES,first_6511=RATES,original_preset_next=None,lam=LAM,boundaries=bd,scale=s.tolist(),
             groups=[q['param_groups'] for q in x['optimizers']],rank_rng=[hashstate(v) for v in x['rng_states']],environment=digest(C/'environment.json'))
    save(C/'G0_assets.json',rec)
    print('G0 assets PASS',n,actual,LAM)
if __name__=='__main__':audit()
