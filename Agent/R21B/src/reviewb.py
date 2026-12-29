"""Score only native, nonofficial paired roots and keep cut-specific evidence receipts."""
from evalproto import D,read,canonical,digest,atomic,now
import evalb
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import itertools,csv,sys,json,math
from functools import lru_cache
from bundle import spec

@lru_cache(None)
def meta(case,stage):return evalb.signature(case,stage)

@lru_cache(None)
def load(stage,case,w):
    assert stage in ('dev','independent')
    data=evalb.checked(stage,case,w,meta(case,stage))
    rows=[]
    for r in data['rows']:
        tiers=[t['budget'] for t in r['call_trace']]
        assert len(tiers)==r['requests']
        paired=canonical([r['root_key'],r['initial_state_sha256'],r['noise_sha256'],r['input_sha256'][0],r['first_frame_sha256'],r['slot'],r['wave']])
        rows.append(dict(root=r['root_key'],paired=paired,success=int(r['success']),steps=r['steps'],long=r['suite']=='libero_10',slot=r['slot'],task=(r['suite'],r['task_id']),tiers=tiers,
                         variant=any(t!=42 for t in tiers),switches=sum(i!=j for i,j in zip(tiers,tiers[1:])),wave=w))
    return rows
def files(stage,case):
    return sorted(int(f.stem.split('_')[1]) for f in (D/stage/case).glob('wave_*.json'))
def axes(cases):
    out=[]
    for stage in ['dev','independent']:
        overlap=set.intersection(*[set(files(stage,k)) for k in set(cases)|{'R17'}])
        for j in range(4):
            waves=[4*i+j for i in range(40)]
            if set(waves)<=overlap:out.append((stage,j))
    return out
def records(case,blocks):
    out=[];pairs=[];sources={}
    for stage,j in blocks:
        assert stage in ('dev','independent') and j in range(4)
        for w in range(j,160,4):
            a=load(stage,case,w);b=load(stage,'R17',w)
            assert all(i['paired']==k['paired'] for i,k in zip(a,b))
            for name in ('R17',case):
                f=evalb.target(stage,name,w)
                sources[str(f.relative_to(D))]=digest(f)
            out.extend(a);pairs.extend(b)
    assert len(out)==len(set(x['root'] for x in out))==160*len(blocks)>0
    return out,pairs,sources
def summary(case,blocks,timing=None):
    a,b,fileset=records(case,blocks)
    calls=Counter(j for x in a for j in x['tiers'])
    n=sum(calls.values());cost=sum(k*v for k,v in calls.items())/n
    delta=np.array([i['success']-j['success'] for i,j in zip(a,b)])
    tasks=Counter()
    for x,v in zip(a,delta):tasks[x['task']]+=int(v)
    assert len(tasks)==40
    ls=np.array([x['long'] for x in a])
    score=dict(case=case,signature=spec(case)['signature'],blocks=[list(x) for x in blocks],n=len(a),success=sum(x['success'] for x in a),
           ref=sum(x['success'] for x in b),W=int(sum(delta>0)),L=int(sum(delta<0)),net=int(delta.sum()),
           worst_net=int(delta.sum())-max(tasks.values()),best_net=int(delta.sum())-min(tasks.values()),
           long=sum(x['success'] for x in a if x['long']),longref=sum(x['success'] for x in b if x['long']),
           longW=int(sum(delta[ls]>0)),longL=int(sum(delta[ls]<0)),longnet=int(delta[ls].sum()),requests=n,
           episodes_vary=sum(x['switches']>0 for x in a),n39=calls[39],n42=calls[42],n45=calls[45],mean=cost,
           dynamic=len(calls)>1 and any(x['switches'] for x in a),changes=sum(x['switches'] for x in a),
           nonstandard=sum(x['variant'] for x in a),steps=sum(x['steps'] for x in a),refsteps=sum(x['steps'] for x in b),
           matched=abs(cost-42)<=.10,timing_group=timing,extra_ms=None,source=canonical(fileset))
    if timing and case!='R17':
        measured=read(f'dev/timing/{timing}/latency.json')
        assert measured['status']=='PASS'
        score['extra_ms']=measured['extra'][case]['R17']['mean_ms']
    return score
def order(entries):
    valid=[v for v in entries if v['dynamic'] and v['case'] not in ('R17','R21')]
    assert valid
    out=[]
    while valid:
        near=[v for v in valid if v['matched']]
        low=[v for v in valid if v['mean']<41.9]
        if near:pool=near+[v for v in low if v['net']>max(t['net'] for t in near)]
        elif low:pool=low
        else:pool=[min(valid,key=lambda v:(abs(v['mean']-42),v['case']))]
        top=max(v['net'] for v in pool)
        tied=[v for v in pool if v['net']>=top-1]
        pick=min(tied,key=lambda x:(-x['worst_net'],-x['longnet'],x['extra_ms'] if x['extra_ms'] is not None else float('inf'),abs(x['mean']-42),x['case']))
        out.append(pick['case']);valid.remove(pick)
    return out
def receipt(cases,blocklist,timing=None):
    result=[summary(k,blocklist,timing) for k in cases]
    return dict(candidates=result,order=order(result),timing=timing,blocks=[list(x) for x in blocklist])
if __name__=='__main__':
    cases=sys.argv[1:]
    blocks=axes(cases)
    assert blocks
    print(json.dumps(receipt(cases,blocks),indent=2))
