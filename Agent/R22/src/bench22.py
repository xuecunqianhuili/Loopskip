"""Opt-in single-device paired B1 latency. No simulator rollouts, no results consumed by training."""
import argparse
from collections import Counter
import json
import os
import sys
import time

import numpy as np

from common22 import D, DEV, FRESH, OLD, check, lock, put, read, sha, sig, canon
from eval22 import admission, ready, TIERS

CASES = ('Adaptive','Shuffle','R20','BS2-42')
G = 'robocasa_gr1'
ROOT = D/'latency'
RESULT = ROOT/'result.json'
PIN = {'bench19.py':'4647ff61bddd6bf4fbfd0889a4b770de74c0fcec13b44e6f564f92c3329b1acf',
       'exclusive19.py':'a10b3c01728e2e80d0f4fac9af624fc191579b4e6a7b965455256f59a568583e'}


def order(j):
    base = ((0,1,3,2),(2,3,1,0),(1,2,0,3),(3,0,2,1))[j%4]
    return [CASES[(i+j//4)%4] for i in base]


def check_orders(n):
    rounds = [order(i) for i in range(n)]
    for k in range(4):
        check(Counter(x[k] for x in rounds)==dict.fromkeys(CASES,n//4),'positions')
    directed = Counter((a,b) for row in rounds for a,b in zip(row,row[1:]))
    check(len(directed)==12 and set(directed.values())=={n//4}, 'imbalanced neighbors')


def summary(rows):
    stages = [(s,i) for s,n in [('warmup',20),('timing',120)] for i in range(n)]
    check([(r['stage'],r['index']) for r in rows]==stages, 'B1 coverage')
    ids = [r['input_id'] for r in rows[20:]]
    check(len(set(ids))==120, 'paired input identity')
    previous = 0
    for row in rows:
        times = row['times']
        check(row['input_id']==ids[row['index']] and row['order']==order(row['index']) and
              set(times)==set(CASES), 'order or input')
        check(len({(m['input'],m['noise']) for m in times.values()})==1,'input or noise drift')
        check(len({times[c]['features'] for c in CASES[:3]})==1, 'feature drift')
        for c in row['order']:
            m = times[c]
            check(previous <= m['start_ns'] < m['end_ns'] and
                  m['ms']==(m['end_ns']-m['start_ns'])*1.e-6, 'timer')
            previous = m['end_ns']
            check(m['calls'] in TIERS and m['calls']==sum(m['depths']) and
                  m['t5']==m['action_executions']==1 and m['execution']==('cuda_graph' if m['route']==0 else 'eager'), 'B1 request count')
            for other in times.values():
                if m['route']==other['route']:
                    check(m['output']==other['output'] and m['command']==other['command'],'same-path mismatch')
            if c in ('R20','BS2-42'):
                check(m['calls']==42 and (c!='BS2-42' or m['route']==1),'fixed budget')
            if c=='Shuffle':
                check(m['calls']==row['draw'],'wrong Shuffle tier')
        if row['stage']=='warmup':
            for c in CASES:
                check(all(times[c][k]==rows[20+row['index']]['times'][c][k] for k in
                          ('input','features','noise','route','output','command')), 'warm-up replay drift')
    arr = np.array([[row['times'][c]['ms'] for c in CASES] for row in rows[20:]])
    check(arr.shape==(120,4) and np.isfinite(arr).all(), 'nonfinite latency')
    draws = np.random.default_rng(42).integers(0,5,size=(20000,24,5)) + np.arange(24)[None,:,None]*5
    boot = np.concatenate([arr[block].mean(axis=(1,2)) for block in np.split(draws,40)])
    ci = lambda a:np.percentile(a,[2.5,97.5]).tolist()
    result = {}
    for j,c in enumerate(CASES):
        ms = arr[:,j]
        calls = np.array([r['times'][c]['calls'] for r in rows[20:]])
        result[c] = dict(n=len(ms),mean_ms=float(ms.mean()),p50_ms=float(np.median(ms)),
                         p95_ms=float(np.percentile(ms,95)),mean_ci95_ms=ci(boot[:,j]),
                         mean_calls=float(calls.mean()),
                         execution=dict(Counter(r['times'][c]['execution'] for r in rows[20:])),by_calls={str(b):dict(n=int((calls==b).sum()),
                         mean_ms=float(ms[calls==b].mean()) if (calls==b).any() else None) for b in TIERS})
        if j:
            result[c]['adaptive_minus_ms'] = float((arr[:,0]-ms).mean())
            result[c]['adaptive_minus_ci95_ms'] = ci(boot[:,0]-boot[:,j])
    return result


def clearance(dev, token):
    release = ready()
    return dict(deployment=release,token=token,admission=admission(token,dev,release,timing=True),hardware=dev,
                sources={f:sha(D/'src'/f) for f in ('model22.py','budget22.py','bench22.py','capacity22.py')},
                old_engine=sha(OLD/'src/model20.py'),old_helpers=PIN)


def free(dev, before):
    from capacity22 import snapshot
    g = snapshot()[dev['id']]
    check(g['uuid']==dev['uuid'] and not g['reserved'] and not g['peer_extra'] and not g['libero_extra']
          and not g['foreign'], 'reserved or occupied UUID')
    if before:
        check(g['contexts']==0 and g['usable']>=32000, 'need exclusive headroom')
    else:
        check(set(g['ours'])=={str(os.getpid())}, 'unexpected GPU PID')


def benchmark(dev,token):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')==dev['uuid'], 'only requested UUID may be visible')
    identity = clearance(dev,token)
    free(dev,True)
    for f,h in PIN.items():
        check(sha(FRESH/'latency'/f)==h,'R19A helper changed')
    sys.path.extend((str(FRESH/'latency'),str(FRESH/'analysis19')))
    from exclusive19 import Exclusive
    import bench19
    import episodes19
    from model22 import old, Engine, paths, slots, torch
    from budget22 import deck
    from checkmodel22_cpu import observation
    xs,manifest = bench19.inputs(G)
    cases = [x for x in episodes19.layout(G) if x['trial']<5]
    check(len(xs)==len(cases)==120 and all(x['task']==row['task'] for x,row in zip(xs,cases)) and
          all(len({a['task'] for a in xs[j:j+5]})==1 for j in range(0,120,5)), 'task-major GR1 B1')
    work = ROOT/str(time.time_ns())
    work.mkdir(parents=True)
    put(work/'inputs.json',manifest,True)
    obs,text,scene,_ = observation()
    rows=[]
    free(dev,True)
    with Exclusive(dev['uuid'],work) as guardian:
        eng = Engine('weights/heads.pt',local=True,compact=True)
        proof = eng.prepare(obs,text,scene)
        check(proof['status']=='PASS' and proof['R20_engineering'], 'engineering verification')
        put(work/'engineering.json',proof,True)
        guardian.verify_context()
        free(dev,False)
        draws = [int(deck(episodes19.key(row),eng.budget.counts)[0]) for row in cases]
        def invoke(c,x,j):
            request = {'BS2-42':1,'R20':-1,'Shuffle':('Shuffle',draws[j]),'Adaptive':'Adaptive'}[c]
            return eng.predict(request,x['obs'],x['text'],timed=True)[0]
        def clock():
            torch.cuda.synchronize()
            return time.perf_counter_ns()
        def measure(c,x,j):
            guardian.check()
            start_calls = eng.local.forward.calls
            visual = eng.visual.count
            before = [eng.graphs[i].count for i in range(61)]
            start = clock()
            cmd = invoke(c,x,j)
            end = clock()
            check(eng.local.forward.calls == start_calls+1 and not eng.local.memo, 'fresh T5')
            change = [eng.graphs[i].count-n for i,n in enumerate(before)]
            check(sum(change)==1 and change.count(1)==1 and eng.visual.count==visual+1, 'one selected path')
            route = change.index(1)
            features = paths.describe(eng.x)['sha256']
            output = eng.graphs[route].out[-1]
            sample,noise = eng.s,eng.z
            check(paths.describe(noise)['sha256']==eng.noise, 'noise reset')
            command = paths.command(cmd)
            check(command == paths.command(old.cmd(eng.base,output)[1]),'B1 command mismatch')
            depths = list(map(len,slots(route)))
            guardian.check()
            return dict(ms=(end-start)*1.e-6,start_ns=start,end_ns=end,t5=1,action_executions=1,execution=eng.graphs[route].kind,
                        calls=sum(depths),depths=depths,route=route,noise=eng.noise,features=features,
                        input=sig([paths.describe(sample[k]) for k in sorted(eng.s)]),
                        output=paths.describe(output),command=command)
        for case in CASES:
            guardian.check()
            invoke(case,xs[0],0)
        for stage,n in [('warmup',20),('timing',120)]:
            for j in range(n):
                free(dev,False)
                x = xs[j]
                times = {c:measure(c,x,j) for c in order(j)}
                rows.append(dict(stage=stage,index=j,input_id=x['input_id'],draw=draws[j],order=order(j),times=times))
        guardian.verify_context()
        free(dev,False)
    stats = summary(rows)
    put(work/'requests.jsonl',''.join(canon(row)+'\n' for row in rows),True)
    check(clearance(dev,token)==identity, 'deployment drift')
    doc = dict(status='PASS',binding=identity,metrics=stats,root=work.name,
               files={p.name:sha(p) for p in work.iterdir()},warmup=20,paired_inputs=120,
               timer='B1 synchronized host from prediction through packaged action. Fresh resident T5 per request.',
               pairing='24 tasks x 5 archived R19A inputs. Same R22 compact engine including frozen router for all methods. No simulation.',
               execution='One visual CUDA graph. P42 action CUDA graph, all other action paths eager. '
                         'BS2-42 is forced route 1 including router overhead. R20 uses frozen Gate, no budget heads.',
               interval='task-stratified 20000 paired bootstrap draws, seed 42')
    put(RESULT,doc,True)
    verify()


def verify():
    doc = read(RESULT)
    b = doc['binding']
    check(doc['status']=='PASS' and clearance(b['hardware'],b['token'])==b, 'timing binding')
    work = ROOT/doc['root']
    check(work.resolve().parent==ROOT and doc['files']=={p.name:sha(p) for p in work.iterdir()}, 'timing evidence')
    rows = [json.loads(x) for x in (work/'requests.jsonl').read_bytes().splitlines()]
    check(summary(rows)==doc['metrics'], 'timing metrics')
    print(canon(doc['metrics']))


def selftest():
    rows=[]
    for stage,n in [('warmup',20),('timing',120)]:
        check_orders(n)
        for i in range(n):
            times={}
            for j,c in enumerate(order(i)):
                t = (len(rows)*4+j)*2000000
                times[c] = dict(ms=1.,start_ns=t,end_ns=t+1000000,calls=42,depths=[15,27],route=1,
                                noise='same',input=str(i),features=str(i),output=str(i),command=str(i),t5=1,action_executions=1,execution='eager')
            rows.append(dict(stage=stage,index=i,input_id=str(i),draw=42,order=order(i),times=times))
    out = summary(rows)
    assert all(out[c]['n']==120 and out[c]['mean_ci95_ms']==[1.,1.] for c in CASES)
    for f,h in PIN.items():
        check(sha(FRESH/'latency'/f)==h, 'R19A helper changed')
    print('PASS synthetic order, timing checks and paired bootstrap. No GPU or timing measurements.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('selftest','verify','run'))
    parser.add_argument('--uuid')
    parser.add_argument('--token')
    a = parser.parse_args()
    if a.action=='selftest':
        selftest()
    elif a.action=='verify' or RESULT.exists():
        verify()
    else:
        matches=[d for d in DEV if d['uuid']==a.uuid]
        check(len(matches)==1 and a.token, 'run requires --uuid and --token from verified reload or formal admission')
        with lock('gpu-'+a.uuid) as acquired, lock('bench22') as bench:
            check(acquired and bench,'GPU or timing lock busy')
            benchmark(matches[0],a.token)
