"""Paired CPU inference. Run in the isolated working directory."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np, torch
from loopskip.wam import model
from loopskip.wam.train import Windows, LatentCache, make_batch
from loopedwam.data.text import read_text,prompt_path
R=Path(os.environ['R'])
P=Path(os.environ['PARENT'])
OLD=P/'experiments/2026-12-15/03-layer-skip'
DATA=P/'data/prepared/libero'
CK=P/'outputs/wam_libero/h8_e8_stage1_skip7'
VAE=P/'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'
FULL='012345/012345'
V08='45/234/0134/035|35/2345/135/345'
assert json.loads((OLD/'runs/frozen.json').read_text())['plan']==V08
def slots(s):
    masks=s.split('/')
    assert len(masks) in (2,4) and all(x and ''.join(sorted(set(x)))==x and set(x)<=set('012345') for x in masks)
    return (0,1,2,*(27-6*(len(masks)-i)+int(j) for i,m in enumerate(masks) for j in m),27,28,29)
def twice(s): return s+'|'+s
def load(epoch):
    m,pl=model.load_wam_skip(CK/epoch,VAE,device='cpu',use_ema=True)
    m.dense_first_frame=True
    assert m.action_horizon==m.end_prefix==8
    for key,values in pl['ema_trainable'].items():
        assert all(torch.equal(getattr(m,key).state_dict()[k],v) for k,v in values.items())
    info={k:pl.get(k) for k in ('identity','step','epoch','loopskip_version')}
    info.update(ema=list(pl['ema_trainable']),source=model.__file__,torch=str(torch.__version__),threads=torch.get_num_threads())
    print(epoch,info,flush=True)
    return m,info
def data(w,lat,ix):
    s=make_batch(w,lat,ix)
    s['context']=s['context'].float()
    assert not s['action_is_pad'][:,:8].any()
    return s
def observe(m,s):
    c,mask,k,v,a=m.prefill(s,video_mode='full30')
    assert a is None and len(k)==len(v)==30 and all(t is not None for t in k+v)
    return (k,v,a),m.conditioning(m.student_action,c,mask)
def predict(m,cache,cond,plan,gear,custom=None):
    n=cache[0][0].size(0)
    z=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(n,-1,-1).contiguous()
    times,dt=m.parent.infer_action_scheduler.build_inference_schedule(2,'cpu',torch.float32,shift_override=1.)
    assert times.tolist()==[1000,500] and dt.tolist()==[-.5,-.5]
    trace=[]; sched=m.student.virtual_schedule()
    orig=m._run_slot
    def record(mot,index,slot,*args):
        x=orig(mot,index,slot,*args)
        trace[-1].append([slot,index])
        return x
    m._run_slot=record
    try:
        for step,(s,t,delta) in enumerate(zip(plan.split('|'),times,dt,strict=True)):
            trace.append([])
            base=m.base_tmod((t/1000).expand(n),d=.5,native_timestep=t.expand(n))
            x=m.forward_prelude_slot0(z,base,cond,cache)
            core,coda=(m.gear_condition(gear),m.coda_gear_condition(gear)) if custom is None else custom(m,step)
            g=base+core.to(base)
            end=g+coda.to(base)
            for j in slots(s)[1:]:
                x=m._run_slot(m.student,sched[j][1],j,x,m.student_action.get_freqs(8),end if j>=27 else g,
                       cond[1],*cache,cond[2],False,False)
            z=z+m.student_action.post(x)*delta
            assert trace[-1]==[[j,j if j<3 else j-18 if j>=27 else 3+(j-3)%6] for j in slots(s)]
    finally: m._run_slot=orig
    assert torch.isfinite(z).all()
    return z.numpy(),trace
X=['45/234/0134/035','04/0234/034/035']
Y=['35/2345/135/345','35/2345/1345/35']
PLANS=dict(A=(twice(FULL),4),G6=(twice(FULL+'/'+FULL),6))
for xx,yy in [(0,0),(1,0),(0,1),(1,1)]:PLANS[f'P{xx}{yy}']=(X[xx]+'|'+Y[yy],4)
assert PLANS['P00']==(V08,4) and slots(FULL)==model.ACTION_GEAR_SLOTS[4]
assert list(set(slots(Y[0]))-set(slots(Y[1])))==[25] and list(set(slots(Y[1]))-set(slots(Y[0])))==[19]
def physical(j):return j if j<3 else j-18 if j>=27 else 3+(j-3)%6
assert sorted(map(physical,slots(Y[0])))==sorted(map(physical,slots(Y[1])))
def run_pair(m,cache,cond,xx):
    # One X, ONE second-step prefix. Branch only at the output of slot 18.
    n=cache[0][0].size(0)
    z=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(n,-1,-1).contiguous()
    times,dt=m.parent.infer_action_scheduler.build_inference_schedule(2,'cpu',torch.float32,shift_override=1.)
    assert times.tolist()==[1000,500] and dt.tolist()==[-.5,-.5]
    sched=m.student.virtual_schedule()
    actual=[];orig=m._run_slot
    def record(mot,index,slot,*args):
        res=orig(mot,index,slot,*args)
        actual.append([slot,index])
        return res
    m._run_slot=record
    def step(z,t,ids):
        base=m.base_tmod((t/1000).expand(n),d=.5,native_timestep=t.expand(n))
        x=m.forward_prelude_slot0(z,base,cond,cache)
        g=base+m.gear_condition(4).to(base)
        end=g+m.coda_gear_condition(4).to(base)
        def block(x,j):
            return m._run_slot(m.student,sched[j][1],j,x,m.student_action.get_freqs(8),end if j>=27 else g,
                                    cond[1],*cache,cond[2],False,False)
        for j in ids[1:]:
            prev=x
            x=block(x,j)
        return prev,x,block
    try:
        _,x,_=step(z,times[0],slots(X[xx]))
        z=z+m.student_action.post(x)*dt[0]
        trace_x=actual.copy();actual.clear()
        k=slots(Y[0]).index(18)+1
        prefix=slots(Y[0])[:k]
        assert slots(Y[1])[:k]==prefix
        prev,x,block=step(z,times[1],prefix)
        tic=time.perf_counter()
        ratio=(x-prev).flatten(1).norm(dim=1)/prev.flatten(1).norm(dim=1).clamp_min(1e-9)
        feat=torch.cat([x.mean(1),ratio[:,None]],1)
        pool_s=time.perf_counter()-tic
        assert torch.isfinite(feat).all()
        trace_prefix=actual.copy()
        result={f'feat{xx}':feat.numpy()};traces={}
        for yy in (0,1):
            label=f'P{xx}{yy}';actual.clear()
            y=x.clone()
            for j in slots(Y[yy])[k:]:y=block(y,j)
            output=z+m.student_action.post(y)*dt[1]
            assert torch.isfinite(output).all()
            result[label]=output.numpy()
            traces[label]=[trace_x,trace_prefix+actual]
            assert traces[label]==[[[j,physical(j)] for j in slots(s)] for s in [X[xx],Y[yy]]]
    finally:m._run_slot=orig
    return result,traces,pool_s

def verify(m,s,w,ix,values,traces,ref):
    # Re-read text, first frames and vision, then execute paths independently.
    for j,i in enumerate(ix):
        txt,mask=read_text(prompt_path(DATA/'text',w.prompt(i)))
        assert torch.equal(s['context'][j],txt.float()) and torch.equal(s['context_mask'][j],mask)
    alt=data(Windows(DATA),LatentCache(DATA/'observations',len(w),(16,1,28,56)),ix)
    assert all(torch.equal(alt[k],s[k]) for k in s)
    errs={}
    for name,(p,g) in PLANS.items():
        cache,cond=observe(m,alt)
        a,tr=predict(m,cache,cond,p,g)
        assert traces[name]==tr
        errs[name]=float(np.max(np.abs(a-values[name])))
        if name in ('A','G6'):
            z=torch.randn(1,8,7,generator=torch.Generator().manual_seed(42)).expand(len(ix),-1,-1).contiguous()
            for t in (1000.,500.):
                tt=torch.full((len(ix),),t)
                z=z-.5*m.velocity(z,tt/1000,cond,cache,gear=g,d=.5,native_timestep=tt)
            errs['native_'+name]=float(np.max(np.abs(a-z.numpy())))
    if ref is not None:
        for name,old in [('A','A'),('P00','C'),('G6','G6'),('target','target')]:
            if name!='target':assert json.loads(str(ref['meta']))['trace'][old]==traces[name]
            errs['R01_'+old]=float(np.max(np.abs(ref[old]-values[name])))
    assert max(errs.values())<1.e-5,errs
    return errs
@torch.inference_mode()
def run(group,start=0,stride=4):
    assert group in ('pilot','train','dev','test') and start%4==stride%4==0
    if group=='test':
        freeze=json.loads((R/'freeze.json').read_text())
        assert freeze['split_sha256']==hashlib.sha256((R/'split.json').read_bytes()).hexdigest()
    if group=='pilot':rows=json.loads((R.parent/'R01/split.json').read_text())['dev'][:12]
    else:
        assert hashlib.sha256((R/'split.json').read_bytes()).hexdigest()=='e7a108837cfea6cda15af96485d3721c0b99dba59556bff239d2253822f340f0'
        rows=json.loads((R/'split.json').read_text())[group]
        assert (R/'sample_lock.json').is_file()
    out=R/'raw'/group;out.mkdir(exist_ok=True)
    m,identity=load('final.pt')
    w=Windows(DATA);lat=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    identity['implementation']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for i in range(start,len(rows),stride):
        dest=out/f'{i:04}.npz'
        ix=[r['idx'] for r in rows[i:i+4]]
        if dest.exists():
            with np.load(dest) as check:
                assert check['ix'].tolist()==ix and json.loads(str(check['metadata']))['identity']['implementation']==identity['implementation']
            continue
        t0=time.monotonic();start_unix=time.time()
        s=data(w,lat,ix)
        cache,cond=observe(m,s)
        pre=time.monotonic()-t0
        values=dict(ix=ix,target=s['action'][:,:8].numpy(),state=s['proprio'][:,0].numpy())
        tr={};timings={}
        for name in ['A','G6']:
            tic=time.monotonic()
            values[name],tr[name]=predict(m,cache,cond,*PLANS[name])
            timings[name]=time.monotonic()-tic
        for xx in (0,1):
            tic=time.monotonic()
            result,trace,pool=run_pair(m,cache,cond,xx)
            values.update(result);tr.update(trace)
            timings[f'X{xx}']=time.monotonic()-tic
            timings[f'pool{xx}']=pool
        for name,trace in tr.items():assert sum(map(len,trace))==(60 if name=='G6' else 36)
        meta=dict(identity=identity,pre=pre,total=time.monotonic()-t0,times=timings,plans=PLANS,trace=tr,begin=start_unix)
        if i==0:
            ref=np.load(R.parent/'R01'/'raw/dev/000.npz') if group=='pilot' else None
            if ref is not None:assert ref['ix'].tolist()==ix
            meta['parity']=verify(m,s,w,ix,values,tr,ref)
            print('parity',group,meta['parity'])
        meta['end']=time.time()
        tmp=dest.with_suffix('.part'+str(os.getpid()))
        with tmp.open('xb') as f:np.savez(f,**values,metadata=json.dumps(meta))
        os.link(tmp,dest);tmp.unlink()
        print(time.strftime('%FT%T%z'),group,i,round(meta['total'],3),'s/B4',flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
