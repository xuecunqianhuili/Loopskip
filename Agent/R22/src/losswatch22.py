"""Half-hour R22 observations and an independent check of the solved training objective."""
from common22 import *
from datetime import datetime,timezone
import math,traceback

INTERVAL=1800
STATE='state/loss_watch.json'
LOG='logs/loss_watch.jsonl'
FIT='checks/budget_fit.json'
RELOAD='checks/budget_reload.json'
ETA='plans/deployment.json'
READY='checks/ready.json'
def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='seconds')

def objective_check():
    import numpy as np
    fit=read(FIT)
    doc={k:v for k,v in fit.items() if k!='signature'}
    raw=json.dumps(doc,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    check(hashlib.sha256(raw).hexdigest()==fit['signature'] and fit['status']=='PASS','fit signature')
    check(fit['source']==fingerprint(fit['source']) and fit['artifacts']==fingerprint(fit['artifacts']),'source integrity')
    check(fit['source']['plans/collection.json']==ident() and fit['replayed']==4608
          and fit['fp32_score_mismatches']==fit['decision_mismatches']==0,'online mismatch')
    proof=read('checks/records.json')
    check(proof['sha256']==sha('collection/records.jsonl') and proof['collection_sha256']==ident()
          and proof['status']=='PASS' and proof['real_branches']==5876,'pack signature')
    with open('collection/records.jsonl') as inp:
        train=[d for d in map(json.loads,inp) if d['split']=='train']
    check(len(train)==3456 and len({d['root'] for d in train})==1152,'training coverage')
    # Here all tasks have 48 roots with 3 anchors each, so the exact weights are uniform.
    h=np.array([d['h'] for d in train],dtype=np.float64)
    y=np.array([[d['F']-d['A'],d['S']-d['A']] for d in train],dtype=np.float64)
    with np.load('weights/heads_solution.npz',allow_pickle=False) as sol:
        for name in sol.files:check(np.isfinite(sol[name]).all(),'nonfinite '+name)
        theta=sol['theta']
        check(theta.shape==(65,2) and np.allclose(sol['mu'],h.mean(0),rtol=1e-10,atol=1e-12)
              and np.allclose(sol['scale'],np.maximum(h.std(0),1e-6),rtol=1e-10,atol=1e-12),'train normalization')
        z=(h-sol['mu'])/sol['scale']
        error=z@theta[:-1]+theta[-1]-y
        mse=np.mean(error**2,axis=0)
        penalty=np.sum(theta[:-1]**2,axis=0)
        loss=mse+penalty
        v=y.var(axis=0)
        check(np.max(np.abs(error.mean(0)))<1e-10 and np.max(np.abs(z.T@error/len(y)+theta[:-1]))<1e-10,
              'nonstationary training objective')
        # With standardized features, trace(X^T W X) <= 64. Ridge lambda=1.
        check(np.all(loss<=v+1e-10) and np.all(loss>=v/65-1e-10) and np.all(penalty<=v/4+1e-10),
              'loss outside the bounds implied by training labels')
        for name,observed in (('mse',mse),('penalty',penalty),('loss',loss)):
            check(np.allclose(fit['solve'][name],observed,atol=1e-10,rtol=0)
                  and np.allclose(sol[name],observed,atol=1e-10,rtol=0),'loss mismatch '+name)
        for name,limit in (('residual',1e-10),('lstsq_error',1e-9),('fold_error',1e-8)):
            check(all(math.isfinite(x) and 0<=x<limit for x in fit['solve'][name]),'solver '+name)
    metrics={k:dict(mse=float(mse[i]),penalty=float(penalty[i]),loss=float(loss[i]),
                    constant_baseline=float(v[i]),residual=fit['solve']['residual'][i])
             for i,k in enumerate(['F','S'])}
    check(math.isfinite(fit['calibration']['eta']),'nonfinite eta')
    if Path(RELOAD).exists():
        r=read(RELOAD)
        check(r['status']=='PASS' and r['source']==fingerprint(r['source']) and r['replayed']==4608
              and r['decision_mismatches']==r['fp32_score_mismatches']==0,'reload mismatch')
    if Path(ETA).exists():
        from release22 import verify
        verify(formal=Path(READY).exists())
    return dict(heads=metrics,decision_mismatches=fit['decision_mismatches'],fp32_mismatches=fit['fp32_score_mismatches'],
                eta=fit['calibration']['eta'],constant=fit['calibration']['dev_constant'],checked=fit['replayed'],
                reload=Path(RELOAD).exists(),sealed=Path(ETA).exists(),ready=Path(READY).exists())

def observe(s,previous):
    check(s['collection']==ident(),'unexpected collection')
    phase_check()
    n=s['real_done']
    check(n==s['verified']['F']+s['verified']['S'] and n<=s['real_target']==5876,'branch coverage')
    check(n>=previous.get('verified',0),'signed keys lost')
    check(not s.get('formal'),'formal mode')
    now=time.time()
    gain=n-previous['verified'] if 'verified' in previous else None
    elapsed=now-previous['when'] if 'when' in previous else None
    rate=round(3600*gain/elapsed,2) if elapsed and elapsed>60 else None
    stage=s['stage']
    flags=[]
    if stage!='READY_FOR_EVAL' and (now-s['ts']>180 or birth(s['control'])!=s['birth']):flags.append('supervisor')
    if stage in ('paused','检查异常'):flags.append('control error')
    if stage=='collect' and gain==0 and elapsed and elapsed>=1700:flags.append('no new verified branch')
    if stage in ('fit','seal','certify','pack') and s.get('last_issue','').startswith('logs/cpu-'):flags.append('check CPU job log')
    m=objective_check() if Path(FIT).is_file() else None
    if m:check(n==s['real_target'],'fit before complete collection')
    if s.get('ready_for_eval'):check(m and m['ready'] and m['sealed'] and m['reload'],'premature readiness')
    return dict(stage=stage,verified=n,remaining=5876-n,split=s.get('by_split_verified'),F=s['verified']['F'],
                S=s['verified']['S'],retry=s['retry_keys'],lanes=s['active_lanes'],supervisor=s['control'],
                gain=gain,elapsed_s=elapsed,rate_per_h=rate,current_eta=s['eta'],loss=m,flags=flags,
                note=s['message'],status='attention' if flags else 'ok')

def follow():
    last=get(STATE)
    if last:check(last['collection']==ident(),'other watch signature')
    deadline=time.time()
    seen=None
    while True:
        now=time.time()
        try:
            st=read('STATUS.json')
            if st.get('formal'):break
            event=(st['stage'],*(Path(f).exists() for f in (FIT,RELOAD,ETA,READY)))
            if now>=deadline or event!=seen:
                result=observe(st,last)
                if now>=deadline:deadline=now+INTERVAL
                record=dict(collection=ident(),monitor=os.getpid(),birth=birth(os.getpid()),when=now,
                            utc=iso(now),next_utc=iso(deadline),script=sha(__file__),**result)
                log(LOG,review=record)
                put(STATE,record)
                check(read(STATE)==record,'watch write')
                print(canon(record),flush=True)
                seen=event
                last=record
                if st.get('ready_for_eval') or st['stage']=='paused':break
        except Exception:
            detail=traceback.format_exc()
            log('logs/loss_alerts.jsonl',monitor=os.getpid(),error=detail)
            print(detail,flush=True)
            time.sleep(60)
            continue
        time.sleep(min(10,max(1,deadline-time.time())))

if __name__=='__main__':
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU monitor only')
    if sys.argv[1:]==['--follow']:
        with lock('loss_watch') as acquired:
            if acquired:follow()
    else:
        check(not sys.argv[1:],'unexpected argument')
        print(canon(observe(read('STATUS.json'),{})))
