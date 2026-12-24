"""Compute completed comparisons only. Do not load any partial case or replace the six-case tables."""
from stats09 import *
from verify09 import mcnemar
from pathlib import Path
root=Path(__file__).resolve().parent
pl=read(OUT/'plans/waves.json')
assert pl['protocol_sha256']==canonical(pl['protocol'])
cases=('B0_42','C_42','F_42','B0_43','C_43')
compares=(('F_42','C_42'),('F_42','B0_42'),('C_42','B0_42'),('C_43','B0_43'))
labels={(r['suite'],r['task']):r['language'] for r in read(OUT/'checks/eval_tasks.json')['tasks']}
wins={}; raw={}; anchors={}; behavior=[]; summaries=[]; latency=[]; checks={}
for case in cases:
    m,sd=case.split('_')
    rows,lat=collect(OUT,case,int(sd),m,pl,anchors,behavior)
    raw[case]=rows
    checks[case]=dict(sha256=digest(OUT/f'results/{case}/episodes.jsonl'),keys=canonical(sorted((k,r) for k,r in rows.items())))
    wins[case]=np.array([rows[k][0] for k in KEYS],dtype=np.int16).reshape(40,50)
    w=wins[case]; long=[r for r in behavior if r['case']==case]; assert len(long)==500
    summaries.append(dict(case=case,n=2000,success=int(w.sum()),percent=w.sum()/20,gap1950=1950-w.sum(),gap1970=1970-w.sum(),
        **{s:int(w[i].sum()) for s,i in SCOPES.items() if s!='all'},short=sum(r['observed']<100 for r in long),
        **{k:np.mean([r[k] for r in long]) for k in ('boundary_mse','inside_mse','switches')}))
    latency.append(lat)
assert set(anchors)==set(KEYS) and len(anchors)==2000
rng=np.random.default_rng(42)
bootstrap_rows={case:np.empty((40,10000),dtype=np.int16) for case in cases}
for t in range(40):
    ix=rng.integers(0,50,size=(10000,50))
    freq=np.bincount((ix+np.arange(10000)[:,None]*50).ravel(),minlength=500000).reshape(10000,50)
    for case,w in wins.items():
        arr=w[t][ix].sum(axis=1)
        assert np.array_equal(arr,freq@w[t])
        bootstrap_rows[case][t]=arr
paired=[]; task=[]
for x,y in compares:
    d=bootstrap_rows[x]-bootstrap_rows[y]
    meta=dict(seed=int(x[-2:]),comparison=x.split('_')[0]+'-'+y.split('_')[0])
    def score(ix):
        r=compare(wins[x],wins[y],d,ix)
        assert math.isclose(mcnemar(r['W'],r['L']),r['mcnemar_p'],rel_tol=1e-12)
        assert r['W']+r['L']+r['both_success']+r['both_failure']==r['n']
        return r
    for scope,ix in SCOPES.items():paired.append(dict(**meta,scope=scope,**score(ix)))
    for t,(s,i) in enumerate(TASKS):
        task.append(dict(**meta,suite=GROUPS[t//10],task=i,instruction=labels[s,i],**score([t])))
index=[]
for k in KEYS:
    state,frame,gpu,worker,slot,wave=anchors[k]
    index.append(dict(suite=k[0],task=k[1],episode=k[2],state_sha256=hashlib.sha256(state).hexdigest(),first_frame_sha256=frame,
        gpu=gpu,worker=worker,slot=slot,wave=wave,**{c:raw[c][k][0] for c in cases},event_42=outcome(raw['F_42'][k][0],raw['C_42'][k][0])))
tables=dict(summary=summaries,paired=paired,per_task=task,index=index,long_first100=behavior,latency=latency)
for name,data in tables.items():save_table(root/(name+'.csv'),data)
save(root/'analysis.json',dict(tables={k:digest(root/(k+'.csv')) for k in tables},cases=checks,seed=42,bootstrap=10000,script=digest(Path(__file__))))
print('completed', {k:len(v) for k,v in tables.items()})
