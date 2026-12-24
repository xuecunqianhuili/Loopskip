"""Atomic, immutable per-step state. Final JSON is the publication marker."""
from common import *
from policy09 import clone,assign
import torch,random,time,math,numpy as np,torch.distributed as dist

def syncdir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def publish(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{time.time_ns()}.tmp')
    with tmp.open('xb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    test=torch.load(tmp,map_location='cpu',weights_only=False,mmap=True)
    assert test['step']==obj['step'] and test.keys()==obj.keys()
    del test
    entry=dict(path=str(path),step=obj['step'],bytes=tmp.stat().st_size,sha256=digest(tmp))
    marker=path.with_suffix('.json')
    if marker.exists():
        assert read(marker)==entry and digest(path)==entry['sha256']
        tmp.unlink()
        return entry
    if path.exists():path.rename(path.with_suffix(f'.orphan.{time.time_ns()}'))
    tmp.replace(path);syncdir(path.parent)
    save(marker,entry)
    with marker.open('rb') as f:os.fsync(f.fileno())
    syncdir(path.parent)
    return entry

def verified(path):
    f=read(path.with_suffix('.json'))
    assert str(path)==f['path'] and digest(path)==f['sha256'] and path.stat().st_size==f['bytes']
    state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert state['step']==f['step']
    return state
def rng():
    a,b,c,d,e=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=(a,b.tolist(),c,d,e))
def restore_rng(x):
    torch.set_rng_state(x['cpu']);torch.cuda.set_rng_state(x['cuda']);random.setstate(x['python'])
    a,b,c,d,e=x['numpy']
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))
def lr(step):
    scale=step/WARM if step<=WARM else .1+.45*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM)))
    return [scale*peak for peak in (5e-5,3e-4)]
def scheduler(step):
    return [dict(step=step,peak=p,warm=WARM,total=STEPS,end=.1,lr=v) for p,v in zip((5e-5,3e-4),lr(step))]
def hashstate(x):
    h=hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):
            v=v.detach().cpu().contiguous()
            h.update(str((list(v.shape),v.dtype)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v):add(k);add(v[k])
        elif isinstance(v,(tuple,list)):
            for y in v:add(y)
        else:h.update(repr(v).encode()+b'\0')
    add(x)
    return h.hexdigest()

class Optim:
    def __init__(self,net):
        self.net=net
        self.ema=clone(net.lora)
        l=list(net.lora.values())
        h=list(net.head.parameters())
        self.groups=l,h
        self.opt=[torch.optim.AdamW(params,lr=0.,betas=(.9,.999),eps=1e-8,weight_decay=.01,fused=True)
            for params in [l,[dict(params=[p for p in h if p.ndim>1]),dict(params=[p for p in h if p.ndim==1],weight_decay=0.)]]]
        ids=[id(p) for opt in self.opt for group in opt.param_groups for p in group['params']]
        assert len(set(ids))==len(ids)==54 and set(ids)=={id(p) for p in net.parameters() if p.requires_grad}
        self.cursor=0
    @torch.no_grad()
    def update(self,step,lam,has_future):
        assert step==self.cursor+1
        rates=lr(step)
        if has_future:
            # Head has one input loss. Weight its already-reduced FP32 gradient exactly once.
            torch._foreach_mul_([x.grad for x in self.groups[1]],lam)
        norms=[torch.nn.utils.clip_grad_norm_(ps,1.,foreach=True,error_if_nonfinite=True).item()
               for ps in self.groups]
        for i,(o,rate) in enumerate(zip(self.opt,rates)):
            for group in o.param_groups:group['lr']=rate
            if i==0 or has_future:o.step()
            o.zero_grad(set_to_none=True)
        torch._foreach_lerp_(list(self.ema.values()),self.groups[0],.001)
        self.cursor=step
        return rates,norms
    def dump(self):
        return dict(lora=self.net.lora,head=self.net.head.state_dict(),ema=self.ema,
                optimizers=[o.state_dict() for o in self.opt],schedulers=scheduler(self.cursor),step=self.cursor)
    def restore(self,state):
        self.net.restore(state)
        assign(self.ema,state['ema'])
        self.cursor=s=state['step']
        assert state['schedulers']==scheduler(s)
        for o,data,rate in zip(self.opt,state['optimizers'],lr(s),strict=True):
            o.load_state_dict(data)
            assert all(g['lr']==rate for g in o.param_groups)
            assert len(data['state'])==sum(len(g['params']) for g in o.param_groups)
            assert all(int(v['step'])==s and v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32 for v in data['state'].values())

def contract(arm):
    cfg=read(OUT/'plans/manifest.json')
    assert cfg['base_sha256']==BASE_SHA and cfg['stats_sha256']==OFFICIAL_STATS_SHA
    return dict(arm=arm,config=cfg,base=str(BASE),load_map=read(C/'initial.json')['strict_load_order'],
                calibration_sha256=digest(C/'calibration.json'),lam=read(C/'calibration.json')['lambda'],
                precision=dict(amp='BF16',scaler=None,params='FP32',ema='FP32',optimizer='FP32'))
def validate(state,contract_,step):
    assert state['step']==step==state['data_cursor'] and state['contract']==contract_ and state['epoch']==(step-1)//PER_EPOCH+1
    assert len(state['rng_states'])==len(contract_['config']['train_gpus'])
    assert state['schedulers']==scheduler(step) and set(state['lora'])==set(state['ema']) and len(state['lora'])==48
    assert len(state['head'])==6 and len(state['optimizers'])==2
    assert all(torch.isfinite(x).all() for k in ('lora','head','ema') for x in state[k].values())
