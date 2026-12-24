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
PLANS=dict(A=(twice(FULL),4),B=(twice(FULL),6),C=(V08,4),D=(V08,6),G6=(twice(FULL+'/'+FULL),6),
           v05=('04/0234/034/035|35/2345/135/345',6),v10=('45/234/0134/035|35/2345/1345/35',6))
for name in ['v05','v10']:
    assert PLANS[name][0] in (OLD/f'runs/reviews/{name}/METHOD.md').read_text()
assert slots(FULL)==model.ACTION_GEAR_SLOTS[4]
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
def check(m,s,w,ix,expected,trace):
    # Reload files, regenerate full KV, use unmodified native forward and 03 executor.
    import importlib
    sys.path.append(str(OLD))
    from engine import Engine
    e=Engine.__new__(Engine)
    for j,i in enumerate(ix):
        txt,mask=read_text(prompt_path(DATA/'text',w.prompt(i)))
        assert torch.equal(s['context'][j],txt.float()) and torch.equal(s['context_mask'][j],mask)
    alt=data(Windows(DATA),LatentCache(DATA/'observations',len(w),(16,1,28,56)),ix)
    assert all(torch.equal(alt[k],s[k]) for k in s)
    e.m=m;e.schedule=m.student.virtual_schedule();e.calls=[]
    e.times,e.deltas=m.parent.infer_action_scheduler.build_inference_schedule(2,'cpu',torch.float32,shift_override=1.)
    e.observe(alt)
    run=m._run_slot
    def tap(mot,index,slot,*args):
        e.calls.append([slot,index]);return run(mot,index,slot,*args)
    m._run_slot=tap
    errors={}
    try:
        for name in ('A','D','G6'):
            out,tr=e.predict(PLANS[name][0],original=name!='D')
            errors[name]=float(np.max(np.abs(out-expected[name])))
            assert errors[name]<1e-5 and trace[name]==tr and e.gears==[PLANS[name][1]]*2
    finally: m._run_slot=run
    return errors
def historic():
    a=[]
    for f in sorted((OLD/'runs/test').glob('*.npz')):
        x=np.load(f); rec=json.loads(str(x['metadata']))['log']
        assert rec['sparse']['gears']==[6,6] and rec['sparse']['plan']==V08
        a.append(np.stack([((x[n].astype(float)-x['target'])**2).mean((1,2)) for n in ['full2','matched_g6','sparse','full4']],1))
    v=np.concatenate(a)
    assert len(v)==80
    print('historical',v.mean(0),(v[:,2]<v[:,0]).sum())
    return v
@torch.inference_mode()
def run(group,start=0,stride=4):
    assert group in ('old','bridge','dev','test')
    replay=group in ('old','bridge')
    if group=='test': assert (R/'freeze.json').exists()
    if replay: historic()
    rows=json.loads(((OLD if replay else R)/'split.json').read_text())['test' if replay else group]
    if replay:rows=rows[:4]
    out=R/'raw'/group;out.mkdir(exist_ok=True)
    m,identity=load('epoch_05.pt' if group=='old' else 'final.pt')
    w=Windows(DATA);lat=LatentCache(DATA/'observations',len(w),(16,1,28,56))
    for i in range(start,len(rows),stride):
        dest=out/f'{i:03}.npz'
        ix=[r['idx'] for r in rows[i:i+4]]
        if dest.exists():
            assert np.load(dest)['ix'].tolist()==ix
            continue
        t0=time.monotonic()
        s=data(w,lat,ix)
        cache,cond=observe(m,s)
        pre=time.monotonic()-t0
        values=dict(ix=ix,target=s['action'][:,:8].numpy(),state=s['proprio'][:,0].numpy())
        trace={}; timings={}
        for name,(p,g) in PLANS.items():
            t=time.monotonic()
            values[name],trace[name]=predict(m,cache,cond,p,g)
            assert sum(map(len,trace[name]))==(60 if name=='G6' else 36)
            timings[name]=time.monotonic()-t
        assert trace['A']==trace['B'] and trace['C']==trace['D']
        meta=dict(identity=identity,pre=pre,total=time.monotonic()-t0,times=timings,plans=PLANS,trace=trace)
        if i==0:
            meta['parity']=check(m,s,w,ix,values,trace)
            if group=='old':
                ref=np.load(OLD/'runs/test/00.npz')
                meta['vs03']={name:float(np.max(np.abs(values[name]-ref[other]))) for name,other in zip(['target','A','B','D','G6'],['target','full2','matched_g6','sparse','full4'])}
                assert max(meta['vs03'].values())<1e-4,meta
            print('parity',meta.get('parity'),meta.get('vs03'))
        if not replay:
            # Frozen KV in memory-mappable files for the one subsequent intervention.
            torch.save((cache,cond),out/f'{i:03}.pt')
        with dest.open('xb') as handle: np.savez(handle,**values,meta=json.dumps(meta))
        print(time.strftime('%FT%TZ'),group,i,round(meta['total'],2),{k:round(float(((values[k]-values['target'])**2).mean()),6) for k in trace},flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
