"""Paired estimands. Only accept complete runs with verified signatures."""
from itertools import product
from collections import Counter
from math import isfinite
from paths import SUITES,KEYS,ORDER,need
PRIMARY=('A2-A3','A5-A6','V2-VC','M2-A4')
PAIRS=(
    'A1-A0 A2-A0 A2-A1 A3-A0 A3-A1 A2-A3 A5-A6 '
    'A5-A4 A6-A4 A7-A4 A8-A4 VC-A4 V1-A4 V2-A4 V3-A4 V4-A4 '
    'V1-VC V2-VC V3-VC M1-A4 M2-A4 M3-A4 M2-M1 M3-M1'
).split()
for x,y in product(ORDER,('A4','M1')):
    if x!=y and f'{x}-{y}' not in PAIRS and f'{y}-{x}' not in PAIRS:PAIRS.append(f'{x}-{y}')
def index(rows,protocol,names,ident):
    out={}
    for r in rows:
        k=r['suite'],r['task_id'],r['init_state']
        need(type(k[1]) is int and type(k[2]) is int and k in EXPECTED,('key',k))
        need(k not in out,('duplicate',k))
        need(r['protocol_hash']==protocol and protocol and r['id']==ident,('protocol',k))
        need(r['task_name']==names[k[:2]],('name',k))
        need(type(r['success']) is bool,('success',k))
        h=r['stabilized_state_hash']
        need(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h),('hash',k))
        out[k]=r
    need(out.keys()==EXPECTED,('coverage',len(out)))
    return out
EXPECTED=set(KEYS)
def check_counts(r):
    n,a,b,w,l,s,f=(r[k] for k in ('n','candidate','control','W','L','both_success','both_failure'))
    need(n>0 and min(s,f,w,l)>=0 and s+f+w+l==n and a==s+w and b==s+l and w-l==a-b==r['net'],('counts',r))
def paired(a,b,keys,expected):
    from scipy.stats import binomtest
    need(len(keys)==len(set(keys))==expected and expected>0,('denominator',expected))
    c=Counter()
    for k in keys:
        x,y=a[k],b[k]
        for field in ('protocol_hash','stabilized_state_hash','task_name'):
            need(x[field]==y[field],(field,k))
        c[x['success'],y['success']]+=1
    w,l=c[True,False],c[False,True]
    n=len(keys)
    u=sum(a[k]['success'] for k in keys);v=sum(b[k]['success'] for k in keys)
    r=dict(n=n,candidate=u,control=v,candidate_pct=100*u/n,control_pct=100*v/n,
           both_success=c[True,True],both_failure=c[False,False],W=w,L=l,net=w-l,delta_pp=100*(w-l)/n,
           p=float(binomtest(w,w+l,0.5,alternative='two-sided').pvalue) if w+l else 1.)
    check_counts(r)
    return r
def interval(diff,seed=42):
    # Task strata fixed. Resample 50 paired outcomes per task via empirical frequencies.
    import numpy as np
    d=np.asarray(diff,dtype=np.int64).reshape(-1,50)
    rng=np.random.default_rng(seed)
    total=np.zeros(10000,dtype=np.int64)
    for task in d:
        values,counts=np.unique(task,return_counts=True)
        total+=rng.multinomial(50,counts/50,size=10000)@values
    lo,hi=np.quantile(total*(100/d.size),[.025,.975])
    return dict(ci95_lo_pp=float(lo),ci95_hi_pp=float(hi))
def holm(rows):
    tests=[r for r in rows if r['pair'] in PRIMARY and r['scope'] in ('all','long')]
    need(len(tests)==8 and {(r['pair'],r['scope']) for r in tests}==set(product(PRIMARY,('all','long'))),'Holm family')
    prev=0.
    for i,r in enumerate(sorted(tests,key=lambda t:t['p'])):
        need(isfinite(r['p']) and 0<=r['p']<=1,'invalid p')
        prev=max(prev,min(1.,(8-i)*r['p']))
        r['holm_p']=prev
def analyze(data,protocol,names):
    need(set(data)==set(ORDER),'coverage')
    ds={i:index(data[i],protocol,names,i) for i in ORDER}
    scopes=[('all',KEYS,2000)]
    for s in SUITES:
        sk=tuple(k for k in KEYS if k[0]==s)
        scopes.append((s,sk,500))
        for t in range(10):scopes.append((f'{s}/{t}',tuple(k for k in sk if k[1]==t),50))
    for tag,ids in [('468',(4,6,8)),('other',(0,1,2,3,5,7,9))]:
        scopes.append(('long/'+tag,tuple(k for k in KEYS if k[0]=='long' and k[1] in ids),50*len(ids)))
    rows=[];inter=[];changes=[]
    for label in PAIRS:
        x,y=label.split('-')
        a,b=ds[x],ds[y]
        for scope,keys,n in scopes:
            r=dict(pair=label,scope=scope,holm_p=None,task_name=names[keys[0][:2]] if n==50 else '',**paired(a,b,keys,n))
            if scope in ('all','long'):
                r.update(interval([int(a[k]['success'])-int(b[k]['success']) for k in keys]))
            rows.append(r)
    for x,y in product(ORDER,('A4','M1')):
        if x==y:continue
        a,b=ds[x],ds[y]
        changes.extend(dict(pair=x+'-'+y,suite=k[0],task_id=k[1],init_state=k[2],task_name=a[k]['task_name'],
            wave=a[k]['wave'],slot=a[k]['slot'],change='W' if a[k]['success'] else 'L',
            stabilized_state_hash=a[k]['stabilized_state_hash'],candidate_actions=a[k]['actions_hash'],control_actions=b[k]['actions_hash'])
            for k in KEYS if a[k]['success']!=b[k]['success'])
    holm(rows)
    for scope,keys,n in scopes[:]:
        if scope in ('all','long'):
            d=[sum(sign*ds[i][k]['success'] for i,sign in (('M1',1),('M2',-1),('M3',-1),('A4',1))) for k in keys]
            inter.append(dict(scope=scope,n=n,mean=sum(d)/n,delta_pp=100*sum(d)/n,**interval(d)))
    return rows,inter,changes
