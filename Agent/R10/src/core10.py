"""One headless continuation. The only trainable tensors come directly from C3's online state."""
from state09 import *
from stream10 import R9,P,START,END,INFO
from policy09 import (nn,Adapter,TARGETS,load_policy,adapters,factors,Experiment)
from gates09 import frozen_hash,amp
from devices import MAP,now
import csv,subprocess
C3=R9/'checkpoints/C/step_06510.pt'
ROOTID=read(P/'identity.json')
def origin():
    assert digest(C3)==ROOTID['checkpoint']
    x=verified(C3)
    assert x['step']==x['data_cursor']==START and x['epoch']==3 and x['contract']['arm']=='C'
    assert x['contract']['config']==read(R9/'plans/manifest.json')
    assert len(x['rng_states'])==8 and x['contract']['base']==str(BASE)
    assert hashstate(x['ema'])==read(R9/'checks/train_C.json')['ema_sha256']!=hashstate(x['lora'])
    assert x['contract']['config']['train_topology']==[MAP[i] for i in range(8)]
    g=x['optimizers'][0]['param_groups']
    assert len(g)==1 and g[0]['params']==list(range(48)) and g[0]['fused'] and g[0]['weight_decay']==.01
    assert g[0]['lr']==x['schedulers'][0]['lr']==read(R9/'logs/train_C_live.json')['lr_lora']
    assert g[0]['betas']==(.9,.999) and g[0]['eps']==1.e-8
    for s in x['optimizers'][0]['state'].values():
        assert s['step'].item()==START and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in s.values())
    return x
class RestoredAdapter(Adapter):
    def __init__(self,linear,a,b):
        nn.Module.__init__(self)
        self.base=linear
        assert tuple(a.shape)==(32,linear.in_features) and tuple(b.shape)==(linear.out_features,32)
        self.A=nn.Parameter(a.detach().clone());self.B=nn.Parameter(b.detach().clone())
        self.aux_scale=None;self.count=0
class Continuation(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.policy=load_policy()
        self.policy.action.use_gradient_checkpointing=True
        for k in TARGETS:
            parent,attr=k.rsplit('.',1)
            block=self.policy.action.get_submodule(parent)
            setattr(block,attr,RestoredAdapter(getattr(block,attr),source['lora'][k+'.A'],source['lora'][k+'.B']))
        self.check()
    @property
    def lora(self):return factors(self.policy.action)
    def check(self):
        act=self.policy.action
        a=adapters(act)
        assert len(set(map(id,a.values())))==len(a)==24
        train=[(k,p) for k,p in self.named_parameters() if p.requires_grad]
        assert [k for k,_ in train]==['policy.mot.mixtures.action.'+k for k in self.lora]
        assert len({id(q) for _,q in train})==48 and sum(p.numel() for _,p in train)==1572864
        assert [id(p) for p in self.lora.values()]==[id(p) for _,p in train]
        assert all(p.dtype==torch.float32 for p in self.parameters()) and not hasattr(self,'head')
    def forward(self,b):
        with torch.no_grad():cond,link=self.policy.prefill(b)
        return self.policy.main_loss(b,cond,link)
def schedule(t,rate):
    return dict(policy='fixed_C3_last_applied_lr',step=t,lr=rate,next_lr=rate,start=START+1,end=END)
class State:
    def __init__(self,net,src):
        self.net=net
        self.ps=list(net.lora.values())
        self.t=src['step']
        self.rate=src['optimizers'][0]['param_groups'][0]['lr']
        self.opt=torch.optim.AdamW(self.ps,lr=self.rate,betas=(.9,.999),eps=1.e-8,weight_decay=.01,fused=True)
        self.opt.load_state_dict(src['optimizers'][0])
        self.ema=clone(net.lora);assign(self.ema,src['ema'])
        assert self.net.lora.keys()==src['lora'].keys()==src['ema'].keys()
        assert self.rate==src['schedulers'][0]['lr'] and self.rate==read(R9/'logs/train_C_live.json')['lr_lora']
        assert hashstate(self.ema)==hashstate(src['ema']) and hashstate(self.net.lora)==hashstate(src['lora'])
        assert hashstate(self.opt.state_dict())==hashstate(src['optimizers'][0])
        assert len(self.opt.state)==len(self.ps)==48
        assert [id(p) for g in self.opt.param_groups for p in g['params']]==[id(p) for p in self.ps]
    @torch.no_grad()
    def update(self,t):
        assert t==self.t+1 and all(g['lr']==self.rate for g in self.opt.param_groups)
        gn=torch.nn.utils.clip_grad_norm_(self.ps,1.,foreach=True,error_if_nonfinite=True).item()
        self.opt.step();self.opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(list(self.ema.values()),self.ps,.001)
        self.t=t
        return gn
    def dump(self):
        return dict(lora=self.net.lora,ema=self.ema,optimizers=[self.opt.state_dict()],schedulers=[schedule(self.t,self.rate)],step=self.t)
def proc(*cmd):
    return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()
def g0():
    assert digest(BASE)==BASE_SHA==ROOTID['base_sha256']
    x=origin()
    m=x['contract']['config']
    for k,v in m['sources'].items():assert digest(k)==v,k
    for k,v in m['locked'].items():assert digest(R9/k)==v,k
    assert digest(STATS)==OFFICIAL_STATS_SHA==m['stats_sha256']
    assert digest(P/'waves.json')==digest(R9/'plans/waves.json')
    for k in ('inputs','windows','initial','four_suites','eval_tasks','r08_eval_audit'):
        name=k+('.pt' if k=='four_suites' else '.json')
        assert digest(C/name)==digest(R9/'checks'/name)
    assert read(C/'future_sources.json')['status']=='PASS'
    assert read(R9/'checks/final_validation.json')['status']=='PASS'
    assert read(R9/'STATUS.json')['stage']=='COMPLETE'
    assert read(R9/'checks/G2.json')['arms']['C']['future_gradient']==0
    assert read(R9/'checks/G2.json')['arms']['F']['future_gradient']>0
    assert read(R9/'checks/G3.json')['sequences']['only']==read(R9/'checks/G3.json')['sequences']['C']
    r9code={str(f.relative_to(R9)):digest(f) for f in sorted((R9/'src').rglob('*.py'))}
    for f in ('env.sh','RETURN.md','STATUS.json','plans/manifest.json','reproduce_commands.sh','logs/commands.jsonl','checks/final_validation.json','weights.sha256','logs/train_C.csv','checks/G2.json','checks/G3.json','checks/calibration.json','checks/train_C.json','checks/merge_C.json','plans/sampler.json','plans/sampler.pt'):
        r9code[f]=digest(R9/f)
    c3=read(R9/'checks/merge_C.json')['sha256']
    assert digest(R9/'weights/C_ep3_merged.pt')==c3!=read(R9/'checks/merge_F.json')['sha256']
    assert c3!=BASE_SHA
    assert digest(C3)==read(R9/'checks/engineering.json')['sha256']['checkpoints/C/step_06510.pt']
    assert read(R9/'checks/train_C.json')['checkpoint']==str(C3)
    assert digest(R9/'checks/calibration.json')==x['contract']['calibration_sha256']
    rows=list(csv.DictReader((R9/'logs/train_C.csv').open()))
    assert len(rows)==START and float(rows[-1]['lr_lora'])==x['schedulers'][0]['lr']
    assert rows[-1]['sample_sha256']==read(R9/'plans/sampler.json')['step_sha256'][-1]
    model=Continuation(x)
    opt=State(model,x)
    assert list(model.lora)==list(x['lora'])
    assert all(torch.equal(model.lora[k],v) and not torch.equal(v,opt.ema[k]) for k,v in x['lora'].items())
    frozen=frozen_hash(model)
    assert frozen==read(R9/'checks/train_C.json')['frozen_sha256']
    mods=[dict(path=k,id=id(v),a_id=id(v.A),b_id=id(v.B),slots=[i for i,j in enumerate(model.policy.schedule) if j==int(k.split('.')[1])],shape=list(v.base.weight.shape),A=list(v.A.shape),B=list(v.B.shape)) for k,v in adapters(model.policy.action).items()]
    assert all(len(y['slots'])==4 for y in mods)
    cfg={}
    for name,path in [('repo',ROOT),('upstream',UP),('harness',HARNESS)]:
        cmd=['git','--git-dir='+str(path/'.git'),'--work-tree='+str(path)] if name=='harness' else ['git','-C',str(path)]
        diff=proc(*cmd,'diff','--no-ext-diff','--stat','HEAD')
        (OUT/'review'/f'{name}.diffstat').write_text(diff+'\n')
        cfg[name]=dict(head=proc(*cmd,'rev-parse','HEAD'),diffstat=diff[:5000],sha256=hashlib.sha256(subprocess.check_output([*cmd,'diff','--no-ext-diff','HEAD'])).hexdigest())
    assert cfg['harness']['head']==COMMIT
    env={k:json.loads(proc(os.environ[k],'-c','import json,sys,importlib.metadata as m; print(json.dumps(dict(executable=sys.executable,python=sys.version,packages={x.name:x.version for x in m.distributions() if x.name})))')) for k in ('TRAIN','EASY')}
    save(C/'environment.json',dict(git=cfg,dependencies=env,r09_sha256=r9code,driver=proc('nvidia-smi','--query-gpu=index,uuid,pci.bus_id,driver_version,name,memory.free','--format=csv'),node=proc('uname','-a')))
    from devices import check_proc,egl_id
    for i in range(8):check_proc(i);assert egl_id(i)==MAP[i]['visible']
    rec=dict(status='PASS',utc=now(),base=BASE_SHA,checkpoint_sha256=digest(C3),c3_merged=c3,c3_path=str(C3),frozen=frozen,modules=mods,
        lora=hashstate(model.lora),ema=hashstate(opt.ema),opt=hashstate(opt.opt.state_dict()),optimizer_ids=[id(v) for v in opt.ps],online_ema_differ=True,
        aliases=read(C/'initial.json')['aliases_equal'],load_map=x['contract']['load_map'],rank_rng=[hashstate(v) for v in x['rng_states']],
        source_step=START,actual_lr=float(rows[-1]['lr_lora']),scheduler_preset=x['schedulers'][0],next_lr=opt.rate,
        trainer_groups=x['optimizers'][0]['param_groups'],devices=MAP,step_plan=digest(INFO),stats=OFFICIAL_STATS_SHA,
        environment=digest(C/'environment.json'),data_hashes=digest(C/'future_sources.json'),identity=ROOTID,trainable=1572864)
    save(C/'G0.json',rec)
    print('G0 PASS',rec['checkpoint_sha256'],rec['actual_lr'])
if __name__=='__main__':g0()
