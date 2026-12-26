"""R18A within-episode switch accounting and fixed eight-request comparison.

CPU only. Inputs are the R18A four-way episode join and signed R17 CSVs.
All indices count real requests in an episode starting with 0. Triads are
attributed to their third request, which is when a return becomes observable.
"""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and __debug__
import argparse, csv, hashlib, io, itertools, json, math, tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
assert ROOT == Path('/home/jmguo/code/LooSkip/Agent/R18A') == Path.cwd()
OLD = ROOT.parent / 'R17'
RESULTS = ROOT / 'results'
KEY = ('suite','task_id','init_state','stabilized_state_hash')
SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')
MASKS = ['P42'] + [''.join(map(str,m)) for m in itertools.combinations(range(1,7),3)]
SEED, B, N = 18042, 5000, 8
SCALE = math.lcm(N, N-1, N-2, N*(N-1))
PAIRED = ('D','11_success')
GROUPS = ('A','D','11_success','00_fail','10','01')
COUNTS = ('requests','splits','adjacent','opens','closes','gate_changes','block_changes','mask_changes',
          'pairs11','triples','jump010','jump101','jumps','block_returns','triples111')
RATIO = {'split_rate':('splits','requests'), 'open_rate':('opens','adjacent'),
         'close_rate':('closes','adjacent'), 'gate_rate':('gate_changes','adjacent'),
         'block_rate':('block_changes','adjacent'),'mask_rate':('mask_changes','adjacent'),
         'jump010_rate':('jump010','triples'),'jump101_rate':('jump101','triples'),
         'jump_rate':('jumps','triples'),'block_return_rate':('block_returns','triples'),
         'block_conditional_rate':('block_changes','pairs11'),
         'block_return_conditional_rate':('block_returns','triples111')}
METRICS = ('jump_rate','expected','excess','jump010_rate','jump101_rate','gate_rate','open_rate',
           'close_rate','block_rate','block_return_rate','mask_rate','split_rate','distinct')
INDICES = ('first_split','first_jump','first_block_change','first_block_return')
def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as fd:
        for chunk in iter(lambda: fd.read(1<<20), b''): h.update(chunk)
    return h.hexdigest()

def csv_rows(f):
    with f.open('r',encoding='utf-8',newline='') as fd:
        yield from csv.DictReader(fd)

def as_csv(rows):
    out=io.StringIO(newline='')
    wr=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    for r in rows:
        assert set(r)==set(rows[0])
        wr.writerow({k:'NA' if v is None else v for k,v in r.items()})
    return out.getvalue().encode()

def publish(name,content,verify):
    path=RESULTS/name
    if verify or path.exists():
        assert path.read_bytes()==content,('different signed analysis artifact',name)
        return
    with tempfile.NamedTemporaryFile(dir=RESULTS,prefix='.prefix.',delete=False) as f:
        tmp=Path(f.name)
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    try:
        assert tmp.read_bytes()==content
        os.link(tmp,path)
    finally: tmp.unlink()
    d=os.open(RESULTS,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(d)
    finally: os.close(d)

def identity(row,start='init_state'):
    return row['suite'],int(row['task_id']),int(row[start])

def source():
    signed={p:h for h,p in (v.split(maxsplit=1) for v in (OLD/'DONE').read_text().splitlines())}
    files=('results/requests.csv','results/episodes.csv','src/report17.py','plans/deployment.json','weights/router.pt')
    for rel in files: assert sha(OLD/rel)==signed[rel],rel
    assert signed['weights/router.pt']=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
    episodes={}
    for r in csv_rows(OLD/'results/episodes.csv'):
        key=identity(r,'episode')
        assert key not in episodes and r['deployment_sha256']==signed['plans/deployment.json']
        episodes[key]=r
    assert set(episodes)==set(itertools.product(SUITES,range(10),range(50)))
    traces=defaultdict(dict)
    for t in csv_rows(OLD/'results/requests.csv'):
        key=identity(t)
        ep=episodes[key]
        assert ep['slot']==t['slot'] and ep['wave']==t['wave']
        assert t['deployment_sha256']==ep['deployment_sha256']
        j=int(t['replan'])
        assert j not in traces[key]
        u=t['U']
        proposal=int(t['proposal_id'])
        assert 1<=proposal<=20 and MASKS[proposal]==t['proposal']
        assert math.isfinite(float(t['gate']))
        accepted=float(t['gate'])>0
        assert t['accepted']==str(accepted) and u==(t['proposal'] if accepted else 'P42')
        m=set(map(int,u)) if u!='P42' else set()
        first=[0,1,2]+[b+2 for b in sorted(m)]+list(range(21,30))
        last=[0,1,2]+[b+2 for b in range(1,7) if b not in m]+list(range(9,30))
        assert list(map(int,t['step1'].split()))==first and list(map(int,t['step2'].split()))==last
        assert len(first)+len(last)==int(t['logical_calls'])==42
        assert len(last)==int(t['last_depth']) and len(first)==int(t['first_depth'])
        traces[key][j]=u
    assert set(traces)==set(episodes)
    paths={}
    for k,v in episodes.items():
        n=int(v['requests'])
        assert n==(int(v['steps'])+7)//8 and set(traces[k])==set(range(n))
        path=[traces[k][j] for j in range(n)]
        assert path==v['route_sequence'].split() and path.count('P42')==int(v['full_last'])
        assert sum(a!=b for a,b in zip(path,path[1:]))==int(v['switches'])
        paths[k]=path
    return episodes,paths,{'../R17/'+p:signed[p] for p in files}

def ratio(z):
    return {k:z[a]/z[b] if z[b] else None for k,(a,b) in RATIO.items()}

def features(path):
    n=len(path)
    assert n>0 and set(path)<=set(MASKS)
    g=''.join('0' if m=='P42' else '1' for m in path)
    pair=Counter(g[i-1:i+1] for i in range(1,n))
    tri=Counter(g[i-2:i+1] for i in range(2,n))
    jumps=[i for i in range(2,n) if g[i-2:i+1] in ('010','101')]
    blocks=[i for i in range(1,n) if g[i-1:i+1]=='11' and path[i-1]!=path[i]]
    returns=[i for i in range(2,n) if g[i-2:i+1]=='111' and path[i-2]==path[i]!=path[i-1]]
    k=g.count('1')
    z=dict(requests=n,splits=k,adjacent=n-1,opens=pair['01'],closes=pair['10'],
           gate_changes=pair['01']+pair['10'],block_changes=len(blocks),
           mask_changes=sum(a!=b for a,b in zip(path,path[1:])),pairs11=pair['11'],
           triples=max(n-2,0),jump010=tri['010'],jump101=tri['101'],
           jumps=len(jumps),block_returns=len(returns),triples111=tri['111'])
    assert set(z)==set(COUNTS)
    assert z['jumps']==z['jump010']+z['jump101']<=z['triples']
    assert z['mask_changes']==z['gate_changes']+z['block_changes']<=z['adjacent']
    z.update(ratio(z))
    z.update(distinct=len(set(path)),distinct_nonempty=len(set(path)-{'P42'}))
    z['expected']=k*(n-k)/(n*(n-1)) if n>=3 else None
    z['excess']=z['jump_rate']-z['expected'] if n>=3 else None
    def first(a):return a[0] if a else None
    z.update(first_split=g.index('1') if k else None,first_jump=first(jumps),
             first_block_change=first(blocks),first_block_return=first(returns))
    if jumps:assert z['first_split']<=jumps[0]-1
    return z

def classify(p,b,r):
    if p==b:return ('11_success' if r else 'D') if p else ('A' if r else '00_fail')
    return str(p)+str(b)

def detail(episodes,paths):
    joined={}
    for row in csv_rows(RESULTS/'episodes.csv'):
        key=identity(row)
        assert key not in joined
        ep=episodes[key]
        assert row['stabilized_state_hash']==ep['initial_state_sha256']
        assert row['masks'].split()==paths[key] and int(row['requests'])==len(paths[key])
        p,b,s,r=(int(row[k]) for k in 'PBSR')
        assert all(x in (0,1) for x in (p,b,s,r)) and bool(r)==(ep['success']=='True')
        assert row['group']==classify(p,b,r)
        joined[key]=row
    assert set(joined)==set(episodes)
    rows=[]
    for key,j in sorted(joined.items()):
        path=paths[key]
        n=len(path)
        z=features(path)
        q=features(path[:N]) if n>=N else {k:None for k in z}
        # Independent recount from transitions and equal endpoints.
        binary=np.array([x!='P42' for x in path],dtype=int)
        transitions=np.diff(binary)
        assert z['opens']==(transitions==1).sum() and z['closes']==(transitions==-1).sum()
        assert z['jumps']==(np.abs(np.diff(transitions))==2).sum()
        assert z['mask_changes']==int(episodes[key]['switches'])
        t=int(episodes[key]['steps'])
        order=('no_split' if not z['splits'] else 'split_no_jump' if not z['jumps'] else
               'split_jump_on_last_request' if z['first_jump']==n-1 else 'split_jump_before_last_request')
        row={k:j[k] for k in KEY+('P','B','S','R','group')}
        row.update(steps=t,terminal_request=n-1,order=order,eligible8=int(n>=N),
                   prefix_masks=' '.join(path[:N]) if n>=N else None,**z)
        for k in INDICES:
            x=z[k]
            row[k+'_request_lag_to_last']=n-1-x if x is not None else None
            row[k+'_steps_until_end']=t-8*x if x is not None else None
        row.update({'p8_'+k:v for k,v in q.items()})
        rows.append(row)
    return rows

def mean(xs):
    xs=[x for x in xs if x is not None]
    return math.fsum(xs)/len(xs) if xs else None

def total(rows):
    counts={k:sum(row[k] for row in rows) for k in COUNTS}
    orders=Counter(r['order'] for r in rows)
    order={k:orders[k] for k in ('no_split','split_no_jump','split_jump_before_last_request','split_jump_on_last_request')}
    order['jump_in_prefix8']=sum(r['first_jump'] is not None and r['first_jump']<8 for r in rows)
    order['first_jump_after_prefix8']=sum(r['first_jump'] is not None and r['first_jump']>=8 for r in rows)
    order['ends_after_prefix8']=sum(r['requests']>8 for r in rows)
    assert order['jump_in_prefix8']+order['first_jump_after_prefix8']==sum(r['jumps']>0 for r in rows)
    temporal={}
    for k in INDICES:
        at=[r[k] for r in rows if r[k] is not None]
        lag=[r['terminal_request']-r[k] for r in rows if r[k] is not None]
        temporal[k+'_n']=len(at)
        temporal[k+'_median']=float(np.median(at)) if at else None
        temporal[k+'_median_lag_to_last']=float(np.median(lag)) if lag else None
    return dict(episodes=len(rows),counts=counts,pooled=ratio(counts),
                episode_mean={k:mean(r[k] for r in rows) for k in (*COUNTS,*RATIO,'expected','excess','distinct')},
                defined={k:sum(r[k] is not None for r in rows) for k in (*RATIO,'expected','excess')},
                order=order,timing=temporal)

def full(rows):
    groups={g:total([r for r in rows if r['group']==g]) for g in GROUPS}
    groups['all']=total(rows)
    flat=[]
    for key,v in groups.items():
        flat.append(dict(group=key,episodes=v['episodes'],**{(p+'_'+k if p else k):m
                    for tag,p in [('counts',''),('pooled','pooled'),('episode_mean','mean'),
                                   ('defined','defined'),('order',''),('timing','')]
                    for k,m in v[tag].items()}))
    allrows=groups['all']['counts']
    assert [allrows[k] for k in ('requests','adjacent','mask_changes','splits','triples')]==[40451,38451,5762,8489,36451]
    return groups,flat

def exact(row,m):
    # Use integral multiples of 1/168 to preserve exact zero directions.
    z=row['p8_'+m]
    assert z is not None and abs(z*SCALE-round(z*SCALE))<1.e-10
    return round(z*SCALE)

def matched(rows):
    eligible={k:[r for r in rows if r['group']==k and r['eligible8']] for k in PAIRED}
    coverage={}
    for key,cell in eligible.items():
        n=sum(r['group']==key for r in rows)
        coverage[key]=dict(total=n,eligible=len(cell),excluded=n-len(cell),matched=0)
    assert sum(v['total'] for v in coverage.values())==1901
    metric_rows=[];task_rows=[];failure_rows=[]
    signed={k:Counter() for k in METRICS}
    tasks=sorted(itertools.product(SUITES,range(10)))
    strata=[]
    for task in tasks:
        same=[r for r in rows if identity(r)[:2]==task]
        d,c=([r for r in same if r['group']==key and r['eligible8']] for key in PAIRED)
        counts=[sum(r['group']==key for r in same) for key in PAIRED]
        ok=bool(d and c)
        task_row=dict(suite=task[0],task_id=task[1],failure_total=counts[0],failure_n=len(d),
                      success_total=counts[1],success_n=len(c),failure_excluded=counts[0]-len(d),
                      success_excluded=counts[1]-len(c),matched=int(ok),failure_singleton=int(len(d)==1),
                      success_singleton=int(len(c)==1),no_comparable_success=int(bool(counts[0] and not c)))
        if ok:
            strata.append((d,c))
            for key,a in zip(PAIRED,(d,c)):coverage[key]['matched']+=len(a)
        for m in METRICS:
            x,y=[Fraction(sum(exact(r,m) for r in z),len(z)*SCALE) if z else None for z in (d,c)]
            a=x-y if ok else None
            sign=None if a is None else (a>0)-(a<0)
            task_row[m+'_failure']=float(x) if x is not None else None
            task_row[m+'_success']=float(y) if y is not None else None
            task_row[m+'_delta']=float(a) if ok else None
            task_row[m+'_delta_pp']=float(100*a) if ok and m!='distinct' else None
            task_row[m+'_direction']=sign
            if ok:signed[m][sign]+=1
        task_rows.append(task_row)
        for r in (z for z in same if z['group']=='D'):
            entry={k:r[k] for k in KEY}
            entry.update(eligible8=r['eligible8'],comparable=int(ok and r['eligible8']),controls=len(c),
                         reason='too_short' if not r['eligible8'] else ('matched' if ok else 'no_eligible_success'))
            for m in METRICS:
                z=r['p8_'+m];y=task_row[m+'_success']
                entry[m]=z
                entry[m+'_task_control']=y
                entry[m+'_delta']=z-y if entry['comparable'] else None
            failure_rows.append(entry)
    for z in coverage.values():z['eligible_unmatched']=z['eligible']-z['matched']
    n=coverage['D']['matched']
    assert n and len(failure_rows)==coverage['D']['total']
    rng=np.random.default_rng(SEED)
    boot=np.zeros((B,len(METRICS)),dtype=np.float64)
    estimate=np.zeros((2,len(METRICS)),dtype=np.float64)
    for d,c in strata:
        for idx,cell in enumerate((d,c)):
            values=np.array([[exact(r,m) for m in METRICS] for r in cell],dtype='int64')
            draws=rng.integers(len(cell),size=(B,len(cell)))
            estimate[idx]+=values.sum(axis=0)*len(d)/len(cell)
            # Same resampled task control mean for every failure in its stratum.
            boot+=(1 if idx==0 else -1)*values[draws].sum(axis=1)*len(d)/len(cell)
    estimate/=n*SCALE
    boot/=n*SCALE
    metrics={}
    for j,m in enumerate(METRICS):
        d,c=map(float,estimate[:,j]);diff=d-c
        alt=mean(r[m+'_delta'] for r in failure_rows)
        assert math.isclose(diff,alt,abs_tol=1.e-13)
        lo,hi=np.quantile(boot[:,j],[.025,.975],method='linear').tolist()
        multiple=1 if m=='distinct' else 100
        out=dict(failure=d,success=c,delta=diff,ci95=[lo,hi],
                 delta_pp=100*diff if m!='distinct' else None,ci95_pp=[100*lo,100*hi] if m!='distinct' else None,
                 positive_tasks=signed[m][1],negative_tasks=signed[m][-1],tied_tasks=signed[m][0],
                 failure_all_eligible=mean(r['p8_'+m] for r in eligible['D']),
                 success_all_eligible=mean(r['p8_'+m] for r in eligible['11_success']))
        metrics[m]=out
        metric_rows.append(dict(metric=m,n_failure=n,n_control=coverage['11_success']['matched'],tasks=len(strata),
                                unit='count' if m=='distinct' else 'pp',failure=d*multiple,success=c*multiple,
                                difference=diff*multiple,low95=lo*multiple,high95=hi*multiple,
                                positive_tasks=signed[m][1],negative_tasks=signed[m][-1],tied_tasks=signed[m][0],
                                failure_all_eligible=out['failure_all_eligible']*multiple,
                                success_all_eligible=out['success_all_eligible']*multiple))
    assert abs(metrics['jump_rate']['delta']-metrics['expected']['delta']-metrics['excess']['delta'])<1.e-13
    assert abs(metrics['mask_rate']['delta']-metrics['gate_rate']['delta']-metrics['block_rate']['delta'])<1.e-13
    matched_rows=[x for x in task_rows if x['matched']]
    label=lambda r:r['suite']+'/'+str(r['task_id'])
    meta=dict(matched_tasks=len(strata),
              singleton_failure_tasks=[label(r) for r in matched_rows if r['failure_singleton']],
              singleton_success_tasks=[label(r) for r in matched_rows if r['success_singleton']],
              tasks_without_controls=[label(r) for r in task_rows if r['no_comparable_success']],
              matched_counts={'D':{m:sum(r['p8_'+m] for d,c in strata for r in d) for m in COUNTS},
                              '11_success':{m:sum(r['p8_'+m] for d,c in strata for r in c) for m in COUNTS}})
    return coverage,metrics,meta,metric_rows,task_rows,failure_rows

def main(verify=False):
    episodes,paths,source_files=source()
    rows=detail(episodes,paths)
    whole,flat=full(rows)
    coverage,metrics,meta,mrows,trows,frows=matched(rows)
    result=dict(all=whole['all']['counts'],full=whole,coverage=coverage,metrics=metrics,**meta,
                source_sha256={**source_files,'results/episodes.csv':sha(RESULTS/'episodes.csv'),'src/prefix18.py':sha(Path(__file__))},
                bootstrap=dict(seed=SEED,repetitions=B,rng='numpy PCG64',numpy=np.__version__,
                     strata='sorted (suite, task_id), D then 11_success, observed cell size with replacement',
                     unit='episode, first 8 real requests, same draw for all metrics',
                     estimate='equal weight per eligible matched failure minus mean of same-task eligible successes',
                     interval='descriptive percentile [.025, .975], linear interpolation, fixed strata'),
                definitions=dict(index='zero-based, triads counted at third request, overlapping allowed',
                     terminal_request='last real request, control termination after its last executed command',
                     primary='010 or 101 per n-2 opportunities, conditional random-placement expectation k(n-k)/(n(n-1))',
                     gate='01 and 10 changes per n-1 opportunities',
                     block='changed accepted mask in 11 per n-1 opportunities, ABA in 111 per n-2',
                     conditional='additional rates within 11 and 111 are descriptive, NA if denominator zero',
                     units='JSON rates as proportions, CSV prefix_metrics in percentage points except distinct',
                     missing='JSON null or CSV NA when undefined or fewer than eight requests',
                     full='pooled = ratio of totals, episode_mean = mean per defined episode'))
    for name,table in [('episodes',rows),('metrics',mrows),('tasks',trows),('matched',frows),('full',flat)]:
        publish('prefix_'+name+'.csv',as_csv(table),verify)
    publish('prefix_summary.json',(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(),verify)
    print('prefix PASS',coverage,meta['matched_tasks'],[(m,metrics[m]['delta_pp'],metrics[m]['ci95_pp']) for m in ('jump_rate','excess','gate_rate','block_rate')])

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    main(arg.parse_args().verify)
