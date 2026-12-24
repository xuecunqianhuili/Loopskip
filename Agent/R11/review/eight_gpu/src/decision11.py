"""Accuracy gates and tie-break are deterministic functions of the complete 42 groups."""
from protocol11 import *
import numpy as np
DEC=P/'decision_42.json'
def scores(model):
    data={}
    for r in 'SCAB':
        case=f'{model}_{r}42'
        d=RESULTS/case
        q=read(d/'run.json')
        audit=read(C/f'raw_{case}.json')
        assert audit['status']=='PASS' and q['episodes']==2000 and q['waves']==500 and q['noise_seed']==42
        assert digest(d/'episodes.jsonl')==q['episodes_sha256']
        rows={}
        with (d/'episodes.jsonl').open() as f:
            for txt in f:
                a=json.loads(txt)
                k=key(a)
                assert k not in rows and a['case']==case and a['path']==r
                rows[k]=a['success']
        assert set(rows)=={(s,t,e) for s in SUITES for t in range(10) for e in range(50)}
        n=sum(rows.values());l=sum(s for k,s in rows.items() if k[0]==SUITES[3])
        assert n==audit['success'] and l==audit['long_success']
        data[r]=dict(success=n,long=l,basic=n>=1900 and l>=450,desired=n>=1920 and l>=455,run_sha256=digest(d/'run.json'),raw_sha256=digest(C/f'raw_{case}.json'))
    return data

def review_n2():
    g=read(C/'gates_C3.json')
    assert g['sha256']==digest(model_path('C3'))==C3_SHA
    assert g['G0']['stats_sha256']==digest(STATS)==OFFICIAL_STATS_SHA and g['G0']['merged_only']
    for x in [4,3,1]:
        t=g['traces'][f'42/{x}/C']
        assert t['reference']==t['deployed'] and t['native_times']==[1000.,500.] and t['d']==[.5,.5]
        assert t['k_reads']==t['v_reads']==[list(range(30))]*2
    assert read(C/'history_C3_S42.json')['status']=='PASS'
    return dict(gates_sha256=digest(C/'gates_C3.json'),K4N2_schedule=[1000,500],d=.5,slots='0-29 twice',
                stats_sha256=digest(STATS),source_sha256=C3_SHA,gripper='raw sign(1-2g) cross-checked independently',native_equal=True)
def decide():
    a=scores('C3')
    r=review_n2()
    return dict(model='C3',noise_seed=42,scores=a,trigger=not (a['A']['basic'] or a['B']['basic']),
        trigger_rule='train iff both A and B miss 1900 total or 450 Long individually',review=r,
        changes={f'{x}-{y}':{k:a[x][k]-a[y][k] for k in ('success','long')} for x,y in ['CS','AC','BA','AS','BS']})
def pick(s,ms):
    for level in ('desired','basic'):
        pool=[r for r in 'AB' if s[r][level]]
        if not pool:continue
        criteria=dict(total_ok=s['B']['success']>=s['A']['success']-5,long_ok=s['B']['long']>=s['A']['long']-2,
                      speed_ok=ms['B']<=.95*ms['A'])
        best=pool[0] if len(pool)==1 else ('B' if all(criteria.values()) else 'A')
        return dict(level=level,pool=pool,fast=best,tiebreak=criteria,latency_target=ms[best]<=150.)
    return dict(level=None,pool=[],fast=None,tiebreak=None,latency_target=None)
def selection():
    decision=locked(DEC)
    assert decision==decide()
    details={}
    chosen=None
    for model in (['C3','M1'] if decision['trigger'] else ['C3']):
        data=scores(model)
        path=RESULTS/f'b1_{model}_42.json'
        bench=read(path)
        assert bench['seed']==42 and bench['status']=='PASS'
        ms={r:bench['routes'][r]['wall_ms']['mean'] for r in 'SCAB'}
        sel=pick(data,ms)
        ref=decision['scores']['S']
        guard=data['S']['success']>=ref['success']-5 and data['S']['long']>=ref['long']-2
        if guard and sel['fast']:chosen=model
        details[model]=dict(guard=guard,scores=data,ms=ms,shared=bench['shared'],sha256=digest(model_path(model)),b1_sha256=digest(path),**sel)
    return dict(status='QUALIFIED_42' if chosen else 'NO_QUALIFIED_PAIR',model=chosen,slow='S',
          fast=details[chosen]['fast'] if chosen else None,decision_sha256=digest(DEC),evidence=details,
          manifest_sha256=digest(MAN),seed=42,training=decision['trigger'])
if __name__=='__main__':
    if sys.argv[1]=='decide':
        a=decide();lock(DEC,a);print('training trigger',a['trigger'])
    elif sys.argv[1]=='select':
        a=selection()
        if not SEL.exists():
            assert not list(RESULTS.glob('*43*')) and not list((C/'repeat').glob('*43'))
        lock(SEL,a);print(a['status'],a['model'],a['fast'])
