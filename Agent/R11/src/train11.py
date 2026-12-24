"""One conditional R11 trajectory: isolated gradient and restart gates, then clean formal training.

GPU modes use torchrun with exactly one process per fixed physical A800. The interrupt
and verify modes are CPU only. All modes check the immutable 42 decision first.
"""
import contextlib
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from common import OUT, C, LOG, DATA, UP, RAW, SEED, SIZE, OFFICIAL_STATS_SHA, STATS, canonical, digest, read, save
from devices import MAP, now, require
from data08 import Frames, transfer
from loopedwam.data.plans import elastic_batches
from policy09 import adapters, assign, clone, TARGETS
from state09 import rng, restore_rng, hashstate, verified, syncdir
from student11 import (C3_SHA, N_UPDATES, Experiment, amp, distill_noise, fast_path,
                       gradient_gate, normalized, require_trigger)

WORLD = 4
LANES = 8
ROWS_PER_RANK = 32
TRAIN_GPU_PLAN = OUT/'plans/train_gpus.json'
assert LANES*16 == WORLD*ROWS_PER_RANK == 128


def physical_ids():
    marker=TRAIN_GPU_PLAN.with_suffix('.sha256')
    if marker.exists():
        assert marker.read_text()==f'{digest(TRAIN_GPU_PLAN)}  {TRAIN_GPU_PLAN.name}\n'
    ids=read(TRAIN_GPU_PLAN)['ids']
    assert isinstance(ids,list) and len(set(ids))==len(ids)==WORLD
    assert all(type(i) is int and 0<=i<=6 for i in ids)
    return ids


def lane_ids(rank):
    # First accumulation pass traverses 0..3, second pass 4..7. These are data lanes only.
    assert 0<=rank<WORLD
    return [rank,rank+WORLD]

R09 = OUT.parent/'R09'
OLD_STREAM = R09/'plans/sampler.pt'
FORMAL = OUT/'checkpoints/M1'
ZERO = C/'zero_deployment.json'
REGRESSION = C/'regression11.json'
FINAL = C/'train_M1.json'
LIVE = LOG/'train_live.json'
CURVE = LOG/'train_M1.csv'
SAVE_AT = (500,1000,1500,2000,N_UPDATES)
GOAL = {'continuous':12,'half':6,'reload':12,'formal':N_UPDATES}
FILES = ('train11','student11','merge11','paths11','policy09','common','state09','data08','devices','model08','inference')


def config(micro,formal=False):
    z=read(ZERO)
    assert z['status']=='PASS' and z['base_sha256']==C3_SHA and z['source']==digest(OUT/'src/student11.py')
    assert digest(STATS)==OFFICIAL_STATS_SHA
    assert digest(C/'inputs.json')==digest(R09/'checks/inputs.json')
    schema=read(C/'inputs.json')
    assert schema['size']==SIZE==277713 and schema['episodes']==1712 and schema['tasks']==40
    assert digest(OLD_STREAM)==read(R09/'plans/sampler.json')['sha256']
    recipe=read(OUT/'plans/manifest.json')['training']
    assert recipe['updates']==N_UPDATES and [micro,ROWS_PER_RANK//micro] in recipe['micro_accum']
    return dict(type='formal' if formal else 'sandbox',base_sha256=C3_SHA,micro=micro,accum=ROWS_PER_RANK//micro,world=WORLD,
                initial=z['initial'],zero_sha256=digest(ZERO),seed=SEED,recipe=recipe,
                manifest=digest(OUT/'plans/manifest.json'),decision=digest(OUT/'plans/decision_42.json'),
                inputs=digest(C/'inputs.json'),window_sha256=schema['windows_sha256'],stats=OFFICIAL_STATS_SHA,
                backend=dict(torch=str(torch.__version__),cuda=torch.version.cuda,amp='bf16',tf32=True,
                             workspace=':4096:8',deterministic=True),
                physical_ids=physical_ids(),uuids=[MAP[i]['visible'] for i in physical_ids()],
                gpu_plan_sha256=digest(TRAIN_GPU_PLAN),lanes=[lane_ids(r) for r in range(WORLD)],
                logical_batch=LANES*16,stream=digest(OLD_STREAM),
                streams=dict(main='R09 epoch zero, keyed by window',choice='R09 first 2170 updates',
                             distill='cpu normal 0x31100000 + 42 + (step-1)*128 + position'),
                source={n:digest(OUT/f'src/{n}.py') for n in FILES})


def receipt_path(root,mode):
    return FINAL if mode=='formal' else root/f'{mode}.json'


def require_done(root,mode,micro):
    d=read(receipt_path(root,mode))
    assert d['status']=='PASS' and d['micro']==micro and d['mode']==mode and d['sandbox']==str(root)
    assert d['contract']==canonical(config(micro,mode=='formal'))
    return d


def atomic(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{time.time_ns()}.{os.getpid()}.tmp')
    raw=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False).encode()+b'\n'
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_bytes()==raw
    os.replace(tmp,path)
    syncdir(path.parent)


def commit(root,mode,micro,**extra):
    obj=dict(status='PASS',mode=mode,micro=micro,sandbox=str(root),
             ids=physical_ids(),logical_lanes=LANES,accum=ROWS_PER_RANK//micro,
             contract=canonical(config(micro,mode=='formal')),**extra)
    if mode=='verify':
        atomic(REGRESSION,obj)
    atomic(receipt_path(root,mode),obj)
    print(now(),mode,'PASS',receipt_path(root,mode),flush=True)


def prepare():
    rank=int(os.environ['LOCAL_RANK'])
    assert 0<=rank<WORLD and int(os.environ['RANK'])==rank and int(os.environ['WORLD_SIZE'])==WORLD
    ids=physical_ids()
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in ids]
    assert Path(sys.executable).resolve()==Path(os.environ['TRAIN']).resolve()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    require(ids[rank],rank)
    assert torch.cuda.device_count()==WORLD
    dev=torch.device('cuda',rank)
    free,total=torch.cuda.mem_get_info(dev)
    cap=min(free-1536*2**20,int(os.environ.get('R11_TRAIN_CAP_MIB',str(total//2**20)))*2**20)
    if cap<=0:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(cap/total,dev)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl',device_id=dev,timeout=dt.timedelta(minutes=45))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    return rank,dev


def gather(obj):
    data=[None]*WORLD
    dist.all_gather_object(data,obj)
    return data


def memory(dev):
    v=torch.tensor([torch.cuda.max_memory_allocated(dev),torch.cuda.max_memory_reserved(dev)],
                   dtype=torch.float64,device=dev)
    dist.all_reduce(v,op=dist.ReduceOp.MAX)
    a,r=v.tolist()
    return dict(peak_GiB=a/2**30,reserved_GiB=r/2**30)


class Stream:
    def __init__(self,rank,dev):
        self.rank,self.dev=rank,dev
        self.ds=Frames()
        self.text=self.ds.context(dev)
        plan=torch.load(OLD_STREAM,map_location='cpu',weights_only=True)
        self.ids=plan['ids'][:N_UPDATES].contiguous()
        self.choice=plan['choice'][:N_UPDATES].contiguous()
        assert self.ids.shape==(N_UPDATES,LANES,16)
        self.lanes=lane_ids(rank)
        self.physical=physical_ids()[rank]
        for lane in self.lanes:
            local=torch.tensor(list(elastic_batches(SIZE,16,LANES,lane,SEED,0)))
            assert torch.equal(self.ids[:,lane],local)
        assert torch.equal(self.choice,torch.randint(4,(N_UPDATES,LANES,4),generator=torch.Generator().manual_seed(SEED)))
        flat=self.ids.flatten()
        assert torch.equal(flat[:-47].sort().values,torch.arange(SIZE)) and (flat[-47:]==-1).all()
        real=flat.clamp_min(0)
        lengths=(self.ds.ends[real]-real).clamp(0,8)*(flat>=0)
        self.valid=lengths.reshape(N_UPDATES,128).sum(1)
        assert (self.valid>0).all()
        self.valid_cumulative=self.valid.cumsum(0)
        self.main_stream=digest(OLD_STREAM)

    def counts(self,t):
        n=int((self.ids[t-1]>=0).sum())
        assert n==(81 if t==N_UPDATES else 128)
        return n,int(self.valid[t-1])

    def batch(self,t):
        result=[]
        for lane in self.lanes:
            ids=self.ids[t-1,lane]
            pos=range(16*lane,16*lane+16)
            b=self.ds[0,ids.tolist()]
            b.update(choice=self.choice[t-1,lane],aux_noise=distill_noise(t,pos))
            result.append(transfer(b,self.text,self.dev))
        return result

    def cursor(self,t,rank):
        assert rank==self.rank
        lanes=[dict(lane=lane,consumed=t*16,valid=int((self.ids[:t,lane]>=0).sum()),
                    next_ids=self.ids[t,lane].tolist() if t<N_UPDATES else [],
                    aux_next_offset=t*128+lane*16) for lane in self.lanes]
        return dict(rank=rank,physical_gpu=self.physical,updates=t,next_update=t+1,epoch=0,consumed=t*ROWS_PER_RANK,
                    valid=sum(x['valid'] for x in lanes),lanes=lanes,
                    path_next=fast_path(t+1) if t<N_UPDATES else None,stream=self.main_stream)


def split(batches,micro):
    # Each of the two original 16-row lanes retains its own ordered SC quarter and FM complement.
    assert len(batches)==LANES//WORLD
    for batch in batches:
        if micro==16:
            yield batch
            continue
        k=micro//4
        for i in range(0,4,k):
            yield {key:(x[i:i+k] if key=='choice' else torch.cat([x[i:i+k],x[4+3*i:4+3*(i+k)]]))
                   for key,x in batch.items()}


def schedule(step):
    assert 0<=step<=N_UPDATES
    if step<=100:
        rate=5.e-5*step/100
    else:
        rate=5.e-6+(5.e-5-5.e-6)*.5*(1+math.cos(math.pi*(step-100)/(N_UPDATES-100)))
    return dict(step=step,warmup=100,peak=5.e-5,end=5.e-6,total=N_UPDATES,lr=rate)


class Optim:
    def __init__(self,net):
        self.net=net
        self.params=list(net.lora.values())
        assert len(self.params)==48 and len(set(map(id,self.params)))==48
        self.ema=clone(net.lora)
        self.opt=torch.optim.AdamW(self.params,lr=0.,betas=(.9,.999),eps=1.e-8,
                                  weight_decay=.01,fused=True)
        self.step=0

    def restore(self,x):
        self.net.restore(x)
        assign(self.ema,x['ema'])
        self.opt.load_state_dict(x['optimizers'][0])
        self.step=x['step']
        for name,v in self.dump().items():
            assert hashstate(v)==hashstate(x[name]),name

    def dump(self):
        return dict(lora=self.net.lora,ema=self.ema,optimizers=[self.opt.state_dict()],
                    schedulers=[schedule(self.step)],step=self.step)

    @torch.no_grad()
    def update(self,t):
        assert t==self.step+1
        self.opt.param_groups[0]['lr']=schedule(t)['lr']
        grad=torch.nn.utils.clip_grad_norm_(self.params,1.,foreach=True,error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(list(self.ema.values()),self.params,.001)
        self.step=t
        return float(grad)


def validate(x,cfg,t):
    assert x['contract']==cfg and x['step']==x['data_cursor']==t and x['epoch']==1
    assert x['next_sample']==t+1 and x['last_path']==fast_path(t)
    assert x['next_path']==(fast_path(t+1) if t<N_UPDATES else None)
    assert len(x['rng_states'])==len(x['cursors'])==len(x['pids'])==WORLD
    assert sum(r['valid'] for r in x['cursors'])==min(t*128,SIZE)
    for rank,r in enumerate(x['cursors']):
        assert r['rank']==rank and r['updates']==t and r['next_update']==t+1 and r['path_next']==x['next_path']
        assert r['physical_gpu']==cfg['physical_ids'][rank] and r['stream']==cfg['stream'] and r['consumed']==t*ROWS_PER_RANK
        assert [q['lane'] for q in r['lanes']]==cfg['lanes'][rank]==lane_ids(rank)
        assert sum(q['valid'] for q in r['lanes'])==r['valid']
        for q in r['lanes']:
            assert q['consumed']==t*16 and q['aux_next_offset']==t*128+16*q['lane']
            assert len(q['next_ids'])==(16 if t<N_UPDATES else 0)
            assert q['valid']==t*16-(max(0,min(16,16*(q['lane']+1)-81)) if t==N_UPDATES else 0)
        assert set(x['rng_states'][rank])=={'cpu','cuda','python','numpy'}
    assert x['schedulers']==[schedule(t)] and len(x['optimizers'])==1 and 'head' not in x
    assert x['lora'].keys()==x['ema'].keys()=={f'{k}.{j}' for k in TARGETS for j in ('A','B')}
    for name in x['lora']:
        p,e=x['lora'][name],x['ema'][name]
        assert p.data_ptr()!=e.data_ptr() and p.shape==e.shape and p.dtype==e.dtype==torch.float32
        assert torch.isfinite(p).all() and torch.isfinite(e).all()
    opt=x['optimizers'][0]
    assert len(opt['param_groups'])==1 and len(opt['state'])==48
    g=opt['param_groups'][0]
    assert g['params']==list(range(48)) and g['fused'] and g['lr']==schedule(t)['lr']
    assert g['betas']==(.9,.999) and g['eps']==1.e-8 and g['weight_decay']==.01
    for entry in opt['state'].values():
        assert int(entry['step'])==t
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in entry.values())


class InterruptedWrite:
    def __init__(self,f):
        self.f=f
    def write(self,data):
        n=self.f.write(data)
        if self.f.tell()>65536:
            self.f.flush()
            os.fsync(self.f.fileno())
            os._exit(79)
        return n
    def flush(self):
        self.f.flush()


def publish(path,state,crash=None):
    """Checkpoint and JSON commit marker, with fsync before each same-disk rename."""
    assert path.parent.is_dir()
    marker=path.with_suffix('.json')
    assert not marker.exists()
    tmp=crash or path.with_suffix(f'.{time.time_ns()}.tmp')
    with tmp.open('xb') as f:
        torch.save(state,InterruptedWrite(f) if crash else f)
        f.flush()
        os.fsync(f.fileno())
    assert crash is None
    check=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
    validate(check,state['contract'],state['step'])
    assert hashstate(check)==hashstate(state)
    entry=dict(path=str(path),step=state['step'],bytes=tmp.stat().st_size,sha256=digest(tmp))
    if path.exists():
        os.replace(path,path.with_suffix(f'.uncommitted.{time.time_ns()}.pt'))
    os.replace(tmp,path)
    syncdir(path.parent)
    atomic(marker,entry)
    assert hashstate(verified(path))==hashstate(state)


def resume(root,cfg,goal):
    choices=sorted(root.glob('step_[0-9][0-9][0-9][0-9][0-9].json'),reverse=True)
    for marker in choices:
        t=int(marker.stem.split('_')[-1])
        if t>goal:
            continue
        path=marker.with_suffix('.pt')
        try:
            data=verified(path)
        except (AssertionError,ValueError,FileNotFoundError,RuntimeError) as exc:
            # Preserve corrupt artifacts and restart from the preceding verified local checkpoint.
            stamp=time.time_ns()
            os.replace(marker,marker.with_suffix(f'.damaged.{stamp}.json'))
            if path.exists():
                os.replace(path,path.with_suffix(f'.damaged.{stamp}.pt'))
            atomic(root/f'failure_{stamp}.json',dict(checkpoint=str(path),error=repr(exc)))
            continue
        # A valid checkpoint from another signature is never eligible for replacement.
        validate(data,cfg,t)
        return str(path)
    return None


def frozen_hash(net):
    return hashstate({k:p for k,p in net.named_parameters() if not p.requires_grad})


class ReductionAudit:
    def __init__(self,net):
        self.names={id(p):name for name,p in net.lora.items()}
        self.reset()
    def reset(self):
        self.visited=[]
    def check(self,last):
        expected=sorted(self.names.values()) if last else []
        assert sorted(self.visited)==expected,('DDP missing or repeated gradient',self.visited)


def reduce_once(audit,bucket):
    # The registered hook replaces DDP's default reduction. Count each participating FP32 factor.
    audit.visited.extend(audit.names[id(p)] for p in bucket.parameters())
    t=bucket.buffer()
    assert t.dtype==torch.float32
    t.div_(WORLD)
    return dist.all_reduce(t,async_op=True).get_future().then(lambda fut:fut.value()[0])


def wrap(net,rank):
    wrapper=DDP(net,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True,
                gradient_as_bucket_view=True,bucket_cap_mb=32)
    audit=ReductionAudit(net)
    wrapper.register_comm_hook(audit,reduce_once)
    return wrapper,audit


def backward(net,wrapper,audit,batch,t,micro,n,nsteps,dev):
    net.zero_grad(set_to_none=True)
    for a in adapters(net.policy.action).values():
        a.count=0
    local=torch.zeros(10,device=dev)
    if wrapper is not None:
        audit.reset()
    for j,b in enumerate(split(batch,micro)):
        last=(j+1==ROWS_PER_RANK//micro)
        guard=wrapper.no_sync() if wrapper is not None and not last else contextlib.nullcontext()
        with guard:
            with amp(dev):
                main,gt,teacher,stats=(net if wrapper is None else wrapper)(b,t)
            normalized(main,gt,teacher,WORLD,n,nsteps).backward()
        local+=stats
        if wrapper is not None:
            audit.check(last)
        del main,gt,teacher,b,stats
    assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
    for k,m in adapters(net.policy.action).items():
        # K4 main + two no-grad halves, then two post-aligned fast Euler steps.
        i=int(k.split('.')[1])
        assert m.count==(12+(4 if t%2 or i in (4,6,8) else 2))*(ROWS_PER_RANK//micro)
    return local


def check_demonstrations():
    # Only run inside the triggered gradient gate. Rebuild the R09 order from the read-only v3.0 tables.
    sys.path.insert(0,str(UP/'scripts'))
    try:
        from prepare_data import prepare_libero
    finally:
        sys.path.pop(0)
    audit=read(C/'inputs.json')
    assert str(RAW)==read(OUT/'plans/manifest.json')['training']['data']
    for suite,meta in audit['meta'].items():
        assert digest(RAW/f'{suite}_no_noops_lerobot/meta/info.json')==meta['sha256']
    a,s,labels,prompts,lengths,episodes,_,extra=prepare_libero(RAW)
    assert len(a)==len(s)==sum(lengths)==SIZE and len(episodes)==len(lengths)==1712
    assert len(prompts)==40 and read(DATA/'prompts.json')==prompts
    assert digest(DATA/'windows.npz')==audit['windows_sha256']
    with np.load(DATA/'windows.npz') as cache:
        for k,value in dict(actions=a,states=s,prompt_id=labels,episode_lengths=lengths,
                            episode_starts=np.cumsum([0]+lengths[:-1]),timestamps=extra['timestamps']).items():
            assert np.array_equal(cache[k],value),k
    return dict(source=str(RAW),tasks=len(prompts),episodes=len(episodes),windows=len(a),
                verified_windows_sha256=audit['windows_sha256'],epoch=0,updates=2170,tail=[81,47])


def gradients(rank,dev,micro,sandbox):
    if rank==0:
        demonstrations=check_demonstrations()
    dist.barrier()
    net=Experiment().to(dev).train()
    stream=Stream(rank,dev)
    b=stream.batch(1)
    check=gradient_gate(net,next(split(b,micro)))
    assert check['initial']==read(ZERO)['initial']
    del b
    # On the last update some ranks end with a fully masked logical lane.
    test_steps=(1,2,N_UPDATES)
    manual={}
    for t in test_steps:
        batch=stream.batch(t)
        n,nt=stream.counts(t)
        # Compute reference local gradients before installing any DDP hooks.
        stats=backward(net,None,None,batch,t,micro,n,nt,dev)
        local=torch.cat([p.grad.flatten() for p in net.lora.values()])
        reference=local/WORLD
        dist.all_reduce(reference)
        manual[t]=(stats,local,reference)
        net.zero_grad(set_to_none=True)
    wrapper,audit=wrap(net,rank)
    comparisons=[]
    for t in test_steps:
        batch=stream.batch(t)
        n,nt=stream.counts(t)
        stats,local,reference=manual[t]
        observed=backward(net,wrapper,audit,batch,t,micro,n,nt,dev)
        assert hashstate(observed)==hashstate(stats)
        pooled=observed.clone()
        dist.all_reduce(pooled)
        assert int(pooled[3]+pooled[4])==n and int(pooled[7])==nt
        actual=torch.cat([p.grad.flatten() for p in net.lora.values()])
        err=float((actual-reference).norm()/reference.norm())
        assert math.isfinite(err) and err<1.e-5
        names=sorted(audit.visited)
        assert len(names)==len(set(names))==48
        comparisons.append(dict(step=t,route=fast_path(t),global_valid=n,valid_timesteps=nt,manual_relative_l2=err,local_sha256=hashstate(local),
                                ddp_sha256=hashstate(actual),reduced_once=names))
        net.zero_grad(set_to_none=True)
    assert hashstate(net.lora)==check['initial'] and frozen_hash(net)==check['frozen']
    records=gather(dict(rank=rank,physical_gpu=stream.physical,lanes=stream.lanes,gradient=check,comparison=comparisons))
    for i in range(len(test_steps)):
        assert len({x['comparison'][i]['ddp_sha256'] for x in records})==1
    peaks=memory(dev)
    if rank==0:
        commit(sandbox,'gradient',micro,ranks=records,demonstrations=demonstrations,**peaks)


def prefix(root,mode):
    if mode=='formal':
        return FORMAL
    return root/('continuous' if mode=='continuous' else 'split')


def tracefile(directory,rank,t):
    return directory/f'trace_{rank}_{t:05d}.json'


def record_trace(directory,rank,t,entry):
    file=tracefile(directory,rank,t)
    if file.exists():
        assert read(file)==entry,(file,'divergence from previous attempt')
    else:
        atomic(file,entry)


def curve_resume(path,start):
    if not path.exists():
        assert not start
        return
    lines=path.read_text().splitlines(keepends=True)
    assert not start or len(lines)>=start+1
    if len(lines)>start+1 or (not start and lines):
        shutil.copyfile(path,path.with_suffix(f'.interrupted.{time.time_ns()}.csv'))
        tmp=path.with_suffix(f'.{time.time_ns()}.tmp')
        with tmp.open('x') as f:
            f.writelines(lines[:start+1] if start else [])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
        syncdir(path.parent)
    if start:
        with path.open() as f:
            rows=list(csv.DictReader(f))
        assert [int(r['step']) for r in rows]==list(range(1,start+1))


def history(root,mode,micro):
    require_done(root,'gradient',micro)
    if mode=='half':
        require_done(root,'continuous',micro)
    if mode=='reload':
        require_done(root,'half',micro)
        require_done(root,'interrupt',micro)
    if mode=='formal':
        assert require_done(root,'verify',micro)==read(REGRESSION)


def train(rank,dev,mode,micro,sandbox):
    history(sandbox,mode,micro)
    formal=mode=='formal'
    cfg=config(micro,formal)
    root=prefix(sandbox,mode)
    root.mkdir(exist_ok=True,parents=True)
    goal=GOAL[mode]
    path=[resume(root,cfg,goal) if rank==0 else None]
    dist.broadcast_object_list(path,src=0)
    last=path[0]
    start,prior=0,0.
    net=Experiment().to(dev).train()
    net.check()
    assert hashstate(net.lora)==cfg['initial']
    frozen=frozen_hash(net)
    assert frozen==read(sandbox/'gradient.json')['ranks'][rank]['gradient']['frozen']
    wrapper,audit=wrap(net,rank)
    opt=Optim(net)
    stream=Stream(rank,dev)
    random.seed(SEED+rank)
    np.random.seed(SEED+rank)
    torch.manual_seed(SEED+rank)
    if last:
        x=verified(Path(last))
        start=x['step']
        prior=x['elapsed']
        validate(x,cfg,start)
        assert x['frozen_sha256']==frozen
        assert stream.cursor(start,rank)==x['cursors'][rank]
        opt.restore(x)
        restore_rng(x['rng_states'][rank])
        assert hashstate(rng())==hashstate(x['rng_states'][rank])
        del x
    if mode=='reload':
        assert start in (6,12)
        if start==6:
            assert read(sandbox/'half.json')['pids'][rank]!=os.getpid()
    initial=gather(dict(rank=rank,step=start,rng=hashstate(rng()),state=hashstate(opt.dump()),
                        next=stream.cursor(start,rank),frozen=frozen))
    pids=gather(os.getpid())
    curve=CURVE if formal else root/'curve.csv'
    if rank==0:
        if start==0 and mode in ('half','formal'):
            assert read(sandbox/'continuous/initial.json')==initial
        if start==0:
            atomic(root/'initial.json',initial)
        else:
            atomic(root/f'resume_{start}_{time.time_ns()}.json',initial)
        curve_resume(curve,start)
        save(LIVE,dict(mode=mode,micro=micro,step=start,valid_steps=start,steps_s=None,
                       eta_s=None,checkpoint=last,utc=now()))
    dist.barrier()
    begin=time.monotonic()
    times=[]
    peaks=memory(dev)
    for t in range(start+1,goal+1):
        tic=time.monotonic()
        batch=stream.batch(t)
        n,nt=stream.counts(t)
        stats=backward(net,wrapper,audit,batch,t,micro,n,nt,dev)
        if t<=12:
            lane_rows=[dict(lane=lane,ids=stream.ids[t-1,lane].tolist(),choices=b['choice'].tolist(),
                            main_sha256=hashstate({k:b[k] for k in ('u','noise','choice','pad','valid')}),
                            aux_sha256=hashstate(b['aux_noise']))
                       for lane,b in zip(stream.lanes,batch,strict=True)]
            trace=dict(rank=rank,step=t,path=fast_path(t),local_sums=stats.tolist(),
                       lanes=lane_rows,cursor=stream.cursor(t,rank),
                       grad_sha256=hashstate([p.grad for p in opt.params]),reduced=sorted(audit.visited))
        del batch
        norm=opt.update(t)
        dist.all_reduce(stats)
        main,fm,sc,nfm,nsc,gt,teacher,valid,sq,errors=stats.tolist()
        assert int(nfm+nsc)==n and nfm*nsc>0 and valid==nt
        assert all(math.isfinite(v) for v in (main,fm,sc,gt,teacher,sq,norm)) and norm>0
        row=dict(step=t,epoch=1,route=fast_path(t),valid_windows=n,n_fm=int(nfm),n_sc=int(nsc),
                 valid_timesteps=nt,loss_main=main/n,loss_fm=fm/nfm,loss_sc=sc/nsc,
                 loss_gt=gt/nt,loss_teacher=teacher/nt,loss_total=main/n+.5*(gt+teacher)/nt,
                 physical_first6_mse=sq/(6*nt),physical_first6_rmse=math.sqrt(sq/(6*nt)),
                 grip_cmd_errors=int(errors),grip_cmd_error_rate=errors/nt,
                 grad_lora=norm,clip_factor=min(1.,1/(norm+1.e-6)),lr=schedule(t)['lr'],
                 sample_sha256=hashstate(stream.ids[t-1]))
        if t<=12:
            trace.update(row=row,rng=hashstate(rng()),state={k:hashstate(v) for k,v in opt.dump().items()})
            if formal:
                expected=read(tracefile(sandbox/'continuous',rank,t))
                assert canonical(trace)==read(REGRESSION)['trace_sha256'][str(rank)][t-1]
                assert trace==expected,(rank,t,'formal and gate prefix differ')
            record_trace(root,rank,t,trace)
        peaks=memory(dev)
        torch.cuda.synchronize(dev)
        sec=time.monotonic()-tic
        times.append(sec)
        saving=(formal and t in SAVE_AT) or (not formal and t==goal)
        if rank==0:
            metrics=dict(**row,sec=sec,**peaks)
            with curve.open('a') as f:
                writer=csv.DictWriter(f,fieldnames=list(metrics))
                if not f.tell():
                    writer.writeheader()
                writer.writerow(metrics)
                if saving:
                    f.flush()
                    os.fsync(f.fileno())
        if saving:
            rng_states=gather(rng())
            cursors=gather(stream.cursor(t,rank))
            identical=gather(hashstate(opt.dump()))
            assert len(set(identical))==1
            path=root/f'step_{t:05d}.pt'
            if rank==0:
                obj=dict(**opt.dump(),contract=cfg,epoch=1,next_sample=t+1,data_cursor=t,
                         last_path=fast_path(t),next_path=fast_path(t+1) if t<N_UPDATES else None,
                         frozen_sha256=frozen,rng_states=rng_states,cursors=cursors,
                         elapsed=prior+time.monotonic()-begin,pids=pids)
                validate(obj,cfg,t)
                publish(path,obj)
                del obj
                print(now(),'published',path,flush=True)
            dist.barrier()
            last=str(path)
        if rank==0 and (t<=start+5 or t%10==0 or saving):
            speed=1./float(np.mean(times[-200:]))
            live=dict(**metrics,mode=mode,micro=micro,utc=now(),valid_steps=t,steps_s=speed,
                      valid_windows_total=min(t*128,SIZE),valid_timesteps_total=int(stream.valid_cumulative[t-1]),
                      eta_s=(goal-t)/speed,checkpoint=last,elapsed=prior+time.monotonic()-begin)
            save(LIVE,live)
            print(now(),mode,t,speed,'updates/s',row['loss_total'],flush=True)
    assert opt.step==goal and frozen_hash(net)==frozen
    assert last and Path(last)==root/f'step_{goal:05d}.pt'
    dist.barrier()
    if rank==0:
        terminal=verified(Path(last))
        validate(terminal,cfg,goal)
        assert all(hashstate(terminal[k])==hashstate(v) for k,v in opt.dump().items())
        elapsed=prior+time.monotonic()-begin
        with curve.open() as f:
            logged=list(csv.DictReader(f))
        assert len(logged)==goal
        assert sum(int(x['valid_windows']) for x in logged)==min(goal*128,SIZE)
        assert sum(int(x['valid_timesteps']) for x in logged)==int(stream.valid_cumulative[goal-1])
        for k in peaks:
            peaks[k]=max([peaks[k]]+[float(r[k]) for r in logged])
        result=dict(start=start,step=goal,valid_steps=goal,valid_windows=min(goal*128,SIZE),
                    valid_timesteps=int(stream.valid_cumulative[goal-1]),checkpoint=last,sha256=digest(last),
                    ema_sha256=hashstate(terminal['ema']),lora_sha256=hashstate(terminal['lora']),
                    frozen_sha256=frozen,world=WORLD,pids=terminal['pids'],elapsed=elapsed,
                    steps_s=goal/max(elapsed,1.e-9),eta_s=0,curve=str(curve),**peaks)
        if formal:
            assert all(verified(root/f'step_{t:05d}.pt')['step']==t for t in SAVE_AT)
            result.update(goal_3600s=elapsed<=3600,first12_exact=True,regression_sha256=digest(REGRESSION))
        save(LIVE,dict(mode=mode,micro=micro,utc=now(),**result))
        commit(sandbox,mode,micro,**result)


def interrupt(root,micro):
    base=require_done(root,'half',micro)
    path=Path(base['checkpoint'])
    prev=digest(path)
    assert prev==base['sha256'] and path==root/'split/step_00006.pt'
    tmp=path.with_suffix(f'.partial.{time.time_ns()}.tmp')
    cmd=[sys.executable,str(Path(__file__).resolve()),'_crash',str(micro),str(root),str(tmp)]
    child=subprocess.run(cmd)
    assert child.returncode==79 and tmp.is_file() and 65536<tmp.stat().st_size<path.stat().st_size
    assert digest(path)==prev
    validate(verified(path),config(micro),6)
    commit(root,'interrupt',micro,step=6,exitcode=child.returncode,partial=str(tmp),
           partial_bytes=tmp.stat().st_size,sha256=prev,checkpoint=str(path))


def verify(root,micro):
    stages={m:require_done(root,m,micro) for m in ('gradient','continuous','half','interrupt','reload')}
    a,b=root/'continuous',root/'split'
    assert read(a/'initial.json')==read(b/'initial.json')
    assert stages['interrupt']['exitcode']==79
    assert digest(b/'step_00006.pt')==stages['interrupt']['sha256']==stages['half']['sha256']
    assert all(x!=y for x,y in zip(stages['half']['pids'],stages['reload']['pids'],strict=True))
    half=verified(b/'step_00006.pt')
    validate(half,config(micro),6)
    trace_hashes={}
    for rank in range(WORLD):
        hashes=[]
        for t in range(1,13):
            x=read(tracefile(a,rank,t))
            y=read(tracefile(b,rank,t))
            assert x==y and x['rank']==rank and x['step']==t and x['path']==fast_path(t),(rank,t)
            assert len(x['reduced'])==len(set(x['reduced']))==48
            if t==6:
                assert x['rng']==hashstate(half['rng_states'][rank]) and x['cursor']==half['cursors'][rank]
                assert all(hashstate(half[k])==v for k,v in x['state'].items())
            hashes.append(canonical(x))
        trace_hashes[str(rank)]=hashes
    for t in range(1,13):
        rows=[read(tracefile(a,rank,t)) for rank in range(WORLD)]
        assert len({x['grad_sha256'] for x in rows})==1
        assert len({canonical(x['state']) for x in rows})==1
        assert len({canonical(x['row']) for x in rows})==1
        assert all([q['lane'] for q in row['lanes']]==lane_ids(row['rank']) for row in rows)
        lanes=[row['lanes'][i] for i in range(LANES//WORLD) for row in rows]
        assert [q['lane'] for q in lanes]==list(range(LANES))
        assert len({q['aux_sha256'] for q in lanes})==LANES
        ids=torch.tensor([q['ids'] for q in lanes],dtype=torch.long)
        assert hashstate(ids)==rows[0]['row']['sample_sha256']
        for lane,q in enumerate(lanes):
            assert q['aux_sha256']==hashstate(distill_noise(t,range(16*lane,16*lane+16)))
    end1,end2=[verified(directory/'step_00012.pt') for directory in (a,b)]
    for obj in (end1,end2):
        validate(obj,config(micro),12)
    assert end1.keys()==end2.keys()
    matched={}
    for k in end1:
        if k in ('pids','elapsed'):
            continue
        matched[k]=hashstate(end1[k])
        assert matched[k]==hashstate(end2[k]),k
    commit(root,'verify',micro,world=WORLD,trace_sha256=trace_hashes,terminal=matched,
           interrupt=stages['interrupt'],complete=stages['continuous'],reload=stages['reload'])


def main():
    require_trigger()
    assert len(sys.argv) in (4,5)
    mode=sys.argv[1]
    micro=int(sys.argv[2])
    sandbox=Path(sys.argv[3]).resolve()
    assert micro in (4,8,16) and (C in sandbox.parents or (OUT/'checkpoints') in sandbox.parents)
    assert sandbox!=FORMAL and FORMAL not in sandbox.parents
    sandbox.mkdir(exist_ok=True,parents=True)
    if mode in ('interrupt','verify','_crash'):
        assert not torch.cuda.is_initialized()
        if mode=='interrupt':
            interrupt(sandbox,micro)
        elif mode=='verify':
            verify(sandbox,micro)
        else:
            tmp=Path(sys.argv[4]).resolve()
            assert tmp.parent==sandbox/'split' and tmp.name.endswith('.tmp') and not tmp.exists()
            state=verified(sandbox/'split/step_00006.pt')
            publish(sandbox/'split/step_00007.pt',state,crash=tmp)
        assert not torch.cuda.is_initialized()
        return
    assert mode in ('gradient',*GOAL)
    rank,dev=prepare()
    try:
        if rank==0:
            save(LIVE,dict(mode=mode,micro=micro,step=0,valid_steps=0,steps_s=None,
                           eta_s=None,checkpoint=None,utc=now()))
        if mode=='gradient':
            gradients(rank,dev,micro,sandbox)
        else:
            train(rank,dev,mode,micro,sandbox)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
