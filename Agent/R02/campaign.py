"""R02-only harness queues. One student and two synchronous simulation clients at a time."""
from pathlib import Path
import os,sys,subprocess,json,time,math,collections,hashlib
import numpy as np
from bench_records import native,read,lines,status,export
R=Path(__file__).resolve().parent
D=R/'raw';B=D/'bench';C=R/'cohorts'
P=R.parents[1]
DEADLINE='2026-12-16T07:35:00+08:00'
LAST=1797377700
def save(f,x):
    b=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)
    if f.exists():assert f.read_text()==b
    else:
        with f.open('x') as h:h.write(b)
def capture(kind,details):
    with (D/'campaign.jsonl').open('a') as f:print(json.dumps(dict(time=time.time(),kind=kind,**details)),file=f)
    print(time.strftime('%FT%T%z'),kind,details,flush=True)
def compare(r1,r2,suite):
    def traces(r):
        if r.startswith('R01_'):
            d=R.parent/'R01/raw/bench'/r[4:]
            return (lines(d/(suite+'_task00.jsonl')),[p for p in lines(d/'plans.jsonl') if p['key']==[suite,0,0]])
        ep,=[ep for ep in lines(B/r/'episodes.jsonl') if ep['suite']==suite]
        return lines(Path(ep['step_file'])),lines(Path(ep['plan_file']))
    a,x=traces(r1);b,y=traces(r2)
    assert a[0]['initial']==b[0]['initial'] and x[0]['image']==y[0]['image']
    out=dict(suite=suite,steps=[len(a),len(b)],success=[a[-1]['done'],b[-1]['done']],sha256=a[0]['initial'])
    for typ,rows,cols,keys,stride in [('step',a,b,['action','state','grip'],1),('plan',x,y,['batch','commands','states','physical_step','image','action_gears','contact_delta'],8)]:
        for k in keys:
            for i,(g,h) in enumerate(zip(rows,cols)):
                v,w=(g['action'][-1],h['action'][-1]) if k=='grip' else (g[k],h[k])
                if v!=w:
                    out[k]=dict(step=i*stride,maxdiff=None if k=='image' else float(np.abs(np.array(v)-np.array(w)).max()))
                    break
            else:out[k]=None
    out['same_input_max_cmd']=max(float(np.abs(np.array(p['commands'])-np.array(q['commands'])).max()) for p,q in zip(x,y)
                if p['image']==q['image'] and p['states']==q['states'] and p['contact_delta']==q['contact_delta'])
    assert out['same_input_max_cmd']<1e-4 and not out['physical_step'] and not out['action_gears']
    return out
def run(name,jobs,wait):
    if time.time()>=LAST:return None
    root=B/name
    if (root/'plan.json').exists():
        plan,db,items,rows,errors=native(root)
        assert [{k:j[k] for k in ('policy','suite','task','init')} for j in plan['jobs']]==jobs and wait==plan['wait_ms']
        if len(rows)==len(jobs):
            if not (root/'summary.json').exists() or read(root/'summary.json')['missing']:return export(root)
            return read(root/'summary.json')
    else:
        if (root/'run.lock').exists():raise RuntimeError('Existing queue has no committed plan')
        if not (name.startswith('cal') or name.startswith('jointfull') or name.startswith('rescue')):
            done={j['name'] for f in B.glob('*/plan.json') if not f.parent.name.startswith('cal') for j in read(f)['jobs']}
            assert all('{policy}_{suite}_t{task:02d}_i{init:02d}'.format(**x) not in done for x in jobs)
    save(C/(name+'.json'),jobs)
    for trial in range(2):
        cmd=[sys.executable,'-u','-m','r02_bench','--name',name,'--jobs',str(C/(name+'.json')),'--shards','2','--batch','2','--wait-ms',str(wait),'--deadline',DEADLINE]
        if root.exists():
            if len(list(root.glob('attempt-*')))>=2:raise RuntimeError('Recovery limit')
            cmd+=['--resume']
        log=D/'logs'/f'{name}-{time.time_ns()}.log'
        with log.open('xb') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            capture('run',dict(pid=proc.pid,argv=cmd,log=str(log),name=name))
            code=proc.wait()
        if not (root/'plan.json').exists():raise RuntimeError(f'{name} did not create plan; see {log}')
        info=status(root);capture('status',dict(**info,exit=code))
        if not info['missing'] or time.time()>=LAST or (root/'STOP').exists():
            if code or not (root/'summary.json').exists():return export(root)
            return read(root/'summary.json')
        # Only incomplete queue / native infrastructure errors. No reset after task failure.
        if not info['valid'] and time.time()-read(root/'plan.json')['start']<130:
            raise RuntimeError('Early start failure; inspect logs before recovery')
        if trial==0:time.sleep(8)
    raise RuntimeError('Incomplete queue after bounded recovery; inspect')
def calibrate():
    proof=read(D/'parity_ok.json')
    assert proof['pass'] and proof['code_digest']==hashlib.sha256((R/'work/r02_infer.py').read_bytes()).hexdigest()
    summaries=[];pairs={}
    for name,delay in [('cal1500',1500),('cal200',200)]:
        s=run(name,read(C/'cal.json'),delay)
        assert s['valid']==2 and not s['errors']
        summaries.append(s)
        for base in ['R01_B1warm','R01_B2']+(['cal1500'] if name=='cal200' else []):
            pairs[base+'_vs_'+name]=[compare(base,name,suite) for suite in ['libero_spatial','libero_10']]
    save(D/'cal_diff.json',pairs)
    qualified=[s for s in summaries if s['distribution'].get('2',0)>0]
    assert qualified,'No observed batching, inspect grace periods'
    winner=max(qualified,key=lambda z:z['episodes_h'])
    freeze=dict(shards=2,batch=2,wait_ms=winner['wait_ms'],threads=6,source=winner['name'],calibration=[{k:s[k] for k in ('name','planned','valid','distribution','wall_s','avg_batch','episodes_h','errors')} for s in summaries],
      mode='sync',precision='CPU FP32',deadline=DEADLINE,fingerprint=read(B/winner['name']/'plan.json')['sources'])
    save(R/'harness_lock.json',freeze)
    capture('calibration',dict(wait=winner['wait_ms'],rate=winner['episodes_h']))
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ['OMP_NUM_THREADS']=='6'
    if not (R/'harness_lock.json').exists():calibrate()
    lock=read(R/'harness_lock.json')
    for f,h in lock['fingerprint'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    delay=lock['wait_ms']
    for name in ['main00']+['ext'+p.stem[1:] for p in sorted(C.glob('r??t??.json'))]:
        if time.time()>=LAST or (R/'pause_campaign').exists():break
        jobs=read(C/'seed.json') if name=='main00' else read(C/('r'+name[3:]+'.json'))
        # Do not open another complete round if it will not fit before the final review.
        if name!='main00' and not (B/name).exists():
            from progress import report
            est=report()
            if time.time()>=1797376500 or (est['estimated_additional_triples'] is not None and est['estimated_additional_triples']<4):
                capture('stop_before_round',dict(name=name,forecast=est['estimated_additional_triples']))
                break
        s=run(name,jobs,delay)
        if not s or s['missing']:break
        cohort=collections.defaultdict(dict); ab=[]
        for ep in lines(B/name/'episodes.jsonl'):
            k=ep['suite'],ep['task'],ep['init']
            row=cohort[k];assert row.setdefault('sha',ep['initial_state_sha256'])==ep['initial_state_sha256']
            row[ep['policy']]=ep['success']
        for (suite,t,i),res in cohort.items():
            if res['A'] and res['G6'] and not res['Joint']:ab.append(dict(policy='JointFull',suite=suite,task=t,init=i))
        if ab and time.time()<LAST:
            run('jointfull_'+name,ab,delay)
        capture('round_done',dict(name=name,n=len(cohort),ablations=len(ab)))
if __name__=='__main__':main()
