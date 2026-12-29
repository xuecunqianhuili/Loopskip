"""Single global schedule. All counters in checkpoint names count effective updates."""
from data19 import *
import torch
import engine13 as e
from storage13 import hashstate,checked,publish,tensor_hash
from functools import lru_cache
LR=read(C/'lr.json')
assert SW['lr']==LR and LR['final']==END and LR['origin']==SWITCH and LR['warmup_updates']==500
legacy_rates=e.rates
def rates(n):
    if n<=SWITCH:return legacy_rates(n)
    assert n<=END
    age=n-SWITCH
    if age<=500:
        return [lo+(hi-lo)*age/500 if age<500 else hi for lo,hi in zip(LR['origin_lr'],LR['warm_lr'])]
    factor=(1+math.cos(math.pi*(age-500)/(END-SWITCH-500)))/2
    return [lo+(hi-lo)*factor for lo,hi in zip(LR['final_lr'],LR['warm_lr'])]
e.rates=rates
class Continuation(e.Optim):
    def snap(self):
        s=super().snap()
        if self.step>SWITCH:
            s['schedulers']=[dict(step=self.step,origin=SWITCH,warmup=500,peak=hi,decay_end=END,min_lr=lo,
                next_lr=v,phase='linear' if self.step<SWITCH+500 else 'cosine')
                for hi,lo,v in zip(LR['warm_lr'],LR['final_lr'],rates(min(END,self.step+1)))]
        return s
    def update(self,grad,nf):
        assert nf>0
        old=e.vec(self.rt.head).detach()
        row=super().update(grad,nf)
        delta=float((e.vec(self.rt.head).detach()-old).norm())
        require(0<delta<math.inf,'zero or nonfinite head update')
        row.update(head_delta=delta,phase_step=self.step-SWITCH)
        assert row['lr']==rates(self.step)
        return row
@lru_cache(1)
def cursors():return np.load(P/'cursors.npy',mmap_mode='r')
def cursor(n):
    c=cursors()[n].tolist()
    assert sum(c)==n*128
    return c
def origin():
    meta=SW['latest'];path=SOURCE/'checkpoints'/meta['file']
    assert sha(path)==meta['sha256']
    x=checked(path,True)
    assert hashstate(x)==meta['state'] and x['contract']==SW['contract']
    assert x['step']==SWITCH and x['cursor']==GB*SWITCH and x['next_step']==SWITCH+1
    assert x['scale']==SW['scale'] and x['lam']==SW['lambda_value'] and cursor(SWITCH)==CFG['prefix']['cursor']
    assert x['calibration']==SW['calibration']==sha(SOURCE/'checks/calibration.json')
    return x
def contract():
    return dict(base=SW['latest'],origin=SW['contract'],schedule=sha(P/'schedule.json'),learning_rate=sha(C/'lr.json'),
      text=sha(P/'text.json'),batch=GB,steps=END,milestones=MILESTONES,endpoint='EMA',keys=CFG['sha256'],
      code={f:sha(B/'src'/f) for f in ('state19.py','train19.py','data19.py','extra19.py','plan19.py','topology19.py')})
def verify_source():
    for name,h in SW['contract']['contract']['source'].items():require(sha(B.parents[1]/name)==h,name)
    assert SW['contract']['contract']['torch']==str(torch.__version__)
    assert sha(e.WAN/'Wan2.1_VAE.pth')==(e.A/'review/wan.sha256').read_text().split()[0]
    assert subprocess.check_output(['git','-C',e.OFF,'rev-parse','HEAD'],text=True).strip()==SW['contract']['contract']['official']
    assert not subprocess.check_output(['git','-C',e.OFF,'--no-optional-locks','status','--porcelain','--','src'])
    checkplan()
    write(C/'contract.json',contract(),True)
def validate(x,n):
    assert x['step']==n and SWITCH<n<=END and x['cursor']==n*GB and x['next_step']==n+1
    assert x['stratum_cursor']==cursor(n) and x['scale']==SW['scale'] and x['lam']==SW['lambda_value']
    assert x['calibration']==SW['calibration'] and x['contract']==contract() and x['plan_rng']==CFG['rng_end']
    assert len(x['rng'])==x['world'] and len(set(hashstate(y) for y in x['rng']))==1
    assert x['micro']==SW['contract']['micro'] and x['recompute']==SW['contract']['recompute']
    assert x['shards']==[[i*GB//x['world'],(i+1)*GB//x['world']] for i in range(x['world'])]
    assert len(x['lora'])==len(x['ema'])==48 and len(x['head'])==6 and len(x['optimizers'])==len(x['schedulers'])==2
    for i,o in enumerate(x['optimizers']):
        assert all(g['lr']==rates(n)[i] for g in o['param_groups'])
        assert x['schedulers'][i]['next_lr']==rates(min(n+1,END))[i]
        assert len(o['state'])==[48,6][i] and all(int(v['step'])==n for v in o['state'].values())
        assert all(torch.isfinite(v[k]).all() for v in o['state'].values() for k in ['exp_avg','exp_avg_sq'])
    assert all(torch.isfinite(p).all() for p in [*x['lora'],*x['ema'],*x['head'].values()])
def load_pointer(p):
    n=p['step'];path=CK/p['file']
    assert path.name==f'update_{n:06}.pt'
    x=checked(path,True)
    seal=read(path.with_suffix('.ok'))
    assert p['sha256']==seal['sha256'] and p['state']==seal['state']
    validate(x,n)
    return x
def checkpoint(r,opt):
    ranks=e.gather(e.rng());n=opt.step
    if r.rank==0:
        snap=dict(**opt.snap(),contract=contract(),scale=SW['scale'],lam=SW['lambda_value'],calibration=SW['calibration'],
          rng=ranks,cursor=n*128,next_step=n+1,stratum_cursor=cursor(n),plan_rng=CFG['rng_end'],world=r.world,
          shards=[[i*GB//r.world,(i+1)*GB//r.world] for i in range(r.world)],micro=r.micro,recompute=r.recompute,
          devices=os.environ['CUDA_VISIBLE_DEVICES'].split(','))
        path=CK/f'update_{n:06}.pt'
        seal=publish(path,snap)
        ptr=dict(file=path.name,sha256=seal['sha256'],step=n,state=seal['state'])
        restored=load_pointer(ptr)
        if n>SWITCH:
            ema=CK/f'ema_{n:06}.pt'
            receipt=publish(ema,dict(step=n,ema=snap['ema'],signature=sig(snap['contract']),sha256=seal['sha256']))
            assert hashstate(checked(ema,True)['ema'])==hashstate(restored['ema'])
            ema_index=dict(ema=ema.name,ema_sha256=receipt['sha256'])
        if n in MILESTONES:
            write(CK/f'epoch_{MILESTONES.index(n)+1}.json',dict(**ptr,ema=ema.name,ema_sha256=receipt['sha256']),True)
        previous=maybe(CK/'latest.json')
        if previous:
            assert previous['step']<n
            write(CK/'previous.json',previous)
        write(CK/'latest.json',ptr)
        write(C/f'readback_{n:06}.json',dict(**ptr,**ema_index,verified=True,permanent=n in MILESTONES,time=stamp(),world=r.world))
        keep=set(MILESTONES+[n,(previous or {}).get('step')])
        keep.update(sorted(int(p.stem[7:]) for p in CK.glob('update_*.pt') if int(p.stem[7:])%500==0)[-2:])
        for p in [*CK.glob('update_*.pt'),*CK.glob('ema_*.pt')]:
            if int(p.stem.split('_')[-1]) not in keep:
                p.with_suffix('.ok').unlink(missing_ok=True);p.unlink()
        collect_old(n)
    e.barrier()
def repair():
    # Only under the exclusive domain training lease. Never repair an R13 file.
    if (C/'contract.json').exists():require(read(C/'contract.json')==contract(),'different training contract')
    quarantine=CK/'recovery'/str(time.time_ns())
    def quarantine_file(p):
        if p.exists():
            quarantine.mkdir(parents=True,exist_ok=True)
            os.replace(p,quarantine/p.name)
    n=SWITCH
    candidates={}
    rejected=[]
    sources=[CK/'latest.json',CK/'previous.json',*CK.glob('epoch_*.json'),*C.glob('readback_*.json')]
    for path in sources:
        if not path.is_file():continue
        try:
            ptr={k:read(path)[k] for k in ('step','sha256','file','state')}
            step=ptr['step']
            assert type(step)==int and SWITCH<step<=END and ptr['file']==f'update_{step:06}.pt'
            if (CK/ptr['file']).is_file():candidates[sig(ptr)]=ptr
        except Exception as exc:rejected.append([path.name,repr(exc)])
    trusted=[]
    for ptr in sorted(candidates.values(),key=lambda a:-a['step']):
        if trusted and ptr['step']==trusted[-1]['step']:continue
        try:
            load_pointer(ptr)
            trusted.append(ptr)
            if len(trusted)==2:break
        except Exception as exc:rejected.append([ptr['file'],repr(exc)])
    if trusted:n=trusted[0]['step']
    elif any(CK.glob('update_*.pt')) or (CK/'latest.json').exists():
        origin()
        if any(CK.glob('epoch_*.json')):raise RuntimeError('no trustworthy archived milestone, retain files')
    for i,name in enumerate(('latest','previous')):
        p=CK/(name+'.json')
        if len(trusted)>i:
            if p.exists() and p.read_bytes()!=json.dumps(trusted[i],indent=1,sort_keys=True).encode():
                quarantine.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,quarantine/p.name)
            write(p,trusted[i])
        elif p.exists():quarantine_file(p)
    if rejected:write(quarantine/'reason.json',dict(invalid=rejected,replay_from=n,time=stamp()))
    for pattern in ('update_*.pt','ema_*.pt'):
        for p in CK.glob(pattern):
            if int(p.stem.split('_')[-1])>n:
                quarantine_file(p);quarantine_file(p.with_suffix('.ok'))
    for j,m in enumerate(MILESTONES,1):
        if m>n:quarantine_file(CK/f'epoch_{j}.json')
        else:
            idx=read(CK/f'epoch_{j}.json')
            snap=load_pointer(idx);ep=CK/idx['ema']
            try:
                z=checked(ep,True)
                assert hashstate(z['ema'])==hashstate(snap['ema']) and z['sha256']==idx['sha256'] and sha(ep)==idx['ema_sha256']
            except Exception:
                quarantine_file(ep);quarantine_file(ep.with_suffix('.ok'))
                rec=publish(ep,dict(step=m,ema=snap['ema'],signature=sig(snap['contract']),sha256=idx['sha256']))
                write(CK/f'epoch_{j}.json',dict(idx,ema_sha256=rec['sha256']))
    # Treat the pointer as authoritative. Retain uncommitted attempts outside the effective stream.
    p=D/'logs/updates.jsonl'
    if n>SWITCH and (C/'contract.json').exists():require(p.exists(),'missing formal update ledger')
    if p.exists():
        keep=[];orphan=[]
        for line in p.read_bytes().splitlines(keepends=True):
            try:step=json.loads(line)['global_step'] if line.endswith(b'\n') else END+1
            except Exception:step=END+1
            (keep if step<=n else orphan).append(line)
        assert len(keep)==n-SWITCH
        for i,line in enumerate(keep,SWITCH+1):
            row=json.loads(line)
            assert row['global_step']==row['step']==i and row['positions']==i*GB and row['n']==GB
            assert row['batch_plan']==CFG['sha256']['windows.npy'] and row['lr']==rates(i)
            data=pk.windows()[(i-1)*GB:i*GB]
            assert row['sample_key']==hashlib.sha256(data.tobytes()).hexdigest()
            assert row['n_future']==int(data['future'].sum()) and row['lambda_value']==SW['lambda_value']
        if orphan:
            quarantine.mkdir(exist_ok=True,parents=True);(quarantine/'uncommitted.jsonl').write_bytes(b''.join(orphan))
            temp=p.with_suffix('.tmp');temp.write_bytes(b''.join(keep));os.replace(temp,p)
        if keep:write(R/'progress.json',json.loads(keep[-1]))
        else:(R/'progress.json').unlink(missing_ok=True)
    return n
