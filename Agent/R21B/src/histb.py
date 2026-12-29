"""Only after R21B freeze. Verify original LIBERO waves, including dynamic R21 Adaptive."""
from __future__ import annotations
import argparse, hashlib, itertools, json, math
import numpy as np
from pathlib import Path

from common import read, digest, canonical, OFFICIAL_STATS_SHA, SUITES
from protocol09 import validate, atomic, key

R=Path(__file__).resolve().parents[1]
assert R.name=='R21B' and Path.cwd()==R and __debug__
OLD=R.parent/'R17'
ADAPTIVE=R.parent/'R21'
from evalproto import W,P
assert W['protocol_sha256']==canonical(P)=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
assert P['stats']==OFFICIAL_STATS_SHA and len(P['waves'])==500 and P['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
EXPECTED={'R17':(1944,476),'BS2-42':(1941,474),'R21':None,'F60':(1937,475)}
IDENTITY=['suite','task_id','episode','initial_state_sha256','noise_sha256','env_seed','noise_seed','slot','wave','first_frame_sha256','input_sha256','proprio_sha256']
OFFICIAL=set(itertools.product(SUITES,range(10),range(50)))
TRIPLES=[()]+list(itertools.combinations(range(1,7),3))

def slim(r):
    d={k:r[k] for k in IDENTITY+['success','episode_s','requests','planning_s','steps','terminal','action_sha256']}
    for k in ['proprio_sha256','input_sha256']: d[k]=d[k][0]
    if 'call_trace' in r:
        tiers=[t.get('logical_calls',t.get('action_blocks')) for t in r['call_trace']]
        assert len(tiers)==r['requests'] and set(tiers)<={39,42,45,60}
        d.update(logical_calls=sum(tiers),mean_cost=sum(tiers)/len(tiers),
            n39=tiers.count(39),n42=tiers.count(42),n45=tiers.count(45),
            tier_sequence=' '.join(map(str,tiers)),
            switches=sum(a!=b for a,b in zip(tiers,tiers[1:])))
    return d

def stats(rows,batches,physical):
    requests=sum(z['requests'] for z in rows)
    calls=sum(z['logical_calls'] for z in rows)
    counts={'n'+str(k):sum(z['n'+str(k)] for z in rows) for k in (39,42,45)}
    if calls and sum(counts.values()):
        assert sum(counts.values())==requests
        assert calls==42*requests+3*(counts['n45']-counts['n39'])
    values=dict(requests=requests,batches=batches,physical=physical,physical_calls=physical,
        logical_calls=calls,cost=calls/max(1,requests),mean_cost=calls/max(1,requests),
        mean_episode_calls=calls/max(1,len(rows)),mean_batch_calls=physical/max(1,batches),
        slot_utilization=requests/max(1,batches*4),**counts)
    values.update({'p'+k[1:]:v/max(1,requests) for k,v in counts.items()})
    return values

def commit(path,data,readonly):
    path=R/path
    if readonly: assert read(path)==data,path
    else: atomic(path,data)
    return digest(path)

def check(name,manifest,readonly):
    base=R.parent/({'R17':'R17','BS2-42':'R14C'}.get(name,'R14B'))
    src=base/'results'/name
    if name=='R17':
        spec=read(OLD/'plans/eval.json')
        folder=OLD/'recordings'
        proof=read(OLD/'checks/acceptance.json')
        run=read(OLD/'plans/run.json')
        assert proof['status']=='PASS' and proof['signature']==run['signature']==canonical(run['spec'])
        assert spec==run['spec']['inference']
        assert proof['router']==spec['router_sha256']==digest(OLD/'weights/router.pt')=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
        assert digest(OLD/'checks/waves_audit.json')==proof['files']['checks/waves_audit.json']
        receipt=read(OLD/'checks/waves_audit.json')
        assert receipt['status']=='PASS' and spec==receipt['signature'] and not receipt['violations']
        filehash=receipt['per_wave_sha256']
        assert all(manifest['recordings/'+k]==v for k,v in filehash.items())
    else:
        spec=read(src/'spec.json')
        folder=base/'recordings'/name
        fr=base/'plans/frozen.json'
        assert digest(fr)==fr.with_suffix('.sha256').read_text().split()[0]
        assert read(fr)['signatures'][name]==spec['signature_sha256']
        filehash=read(OLD/'checks/history.json')[name]['raw']
    assert canonical({k:v for k,v in spec.items() if k!='signature_sha256'})==spec['signature_sha256']
    assert spec['case']==name and spec['N']==2 and spec['K']=={'BS2-42':[2,4],'P42':[1,4]}.get(name,4) and spec['d']==.5
    assert spec['model_sha256']=='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
    assert spec['env_seed']==spec['noise_seed']==42
    assert spec['noise_sha256']=='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
    assert spec['protocol_sha256']==W['protocol_sha256'] and spec['topology_sha256']==W['topology_sha256']
    assert spec['action_blocks']==(60 if name=='F60' else 42)
    rows=[]; files={}; stream=hashlib.sha256(); gaps=[]; physical=batches=0
    for w,b in enumerate(P['waves']):
        path=folder/f'wave_{w:03d}.json'
        if not path.is_file(): gaps.append(w);continue
        files[path.name]=digest(path)
        assert files[path.name]==filehash[path.name],path
        x=read(path)
        assert x['execution']['signature']==spec and x['sha256']==canonical(x['rows'])
        validate(x['rows'],spec,b,P['topology'][b['worker']])
        for r in x['rows']:
            assert r['requests']==len(r['call_trace'])
            for t,active in zip(r['call_trace'],r['active_slots'],strict=True):
                if name=='R17':
                    u=TRIPLES[t['proposal']] if t['gate']>0 else ()
                    assert t['accepted']==(t['gate']>0) and tuple(t['U'])==u and t['logical_calls']==42
                    assert t['steps_slots']==[[0,1,2]+[b+2 for b in u]+list(range(21,30)),
                        [0,1,2]+[b+2 for b in range(1,7) if b not in u]+list(range(9,30))]
                else:
                    assert t['steps_slots']==spec['steps_slots'] and t['action_blocks']==spec['action_blocks']
                if r['slot']==min(active):
                    batches+=1
                    physical+=t.get('physical_calls',spec['action_blocks'])
            stream.update((json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode())
            rows.append(slim(r))
    totals=(sum(r['success'] for r in rows),sum(r['success'] for r in rows if r['suite']=='libero_10'))
    requests=sum(r['requests'] for r in rows)
    if not gaps:
        assert totals==EXPECTED[name] and files==filehash,(totals,name)
        assert {key(r) for r in rows}==OFFICIAL and len(rows)==2000
        if name=='R17':
            assert requests==proof['requests'] and physical==proof['physical'] and batches==receipt['batches']
        else: assert stream.hexdigest()==read(src/'run.json')['episodes_sha256']
    assert len(set(key(r) for r in rows))==len(rows)
    print(name,len(rows),totals,requests,stream.hexdigest(),flush=True)
    cache=commit('review/'+name+'.json',rows,readonly)
    return dict(verified=len(rows),gaps=gaps,success=totals[0],long=totals[1],raw=files,
        stream=stream.hexdigest(),rows_sha256=cache,spec=canonical(spec),**stats(rows,batches,physical))

def verify_adaptive_wave(rows,spec,wave):
    validate(rows,spec,wave,P['topology'][wave['worker']])
    assert all(len(r['call_trace'])==r['requests'] for r in rows)
    eta=np.float32(spec['eta'])
    assert float(eta)==spec['eta'] and np.isfinite(eta)
    n=max(r['requests'] for r in rows)
    physical=0
    for j in range(n):
        live=[r for r in rows if r['requests']>j]
        batch=[set(),set()]
        for row in live:
            t=row['call_trace'][j]
            assert 1<=t['proposal']<=20 and tuple(t['U'])==TRIPLES[t['proposal']]
            g=t['gate']
            assert t['accepted']==(g>0) and t['q42']==max(0,g)
            scores=[t['q42'],np.float32(t['q39'])+eta,np.float32(t['q45'])-eta]
            assert np.isfinite(scores).all() and math.isfinite(g)
            choice=[42,39,45][int(np.argmax(scores))]
            assert choice==t['adaptive']==t['budget']==t['logical_calls']
            proposal=t['proposal']
            idx={39:20+proposal,42:proposal if g>0 else 0,45:40+proposal}[choice]
            assert idx==t['id']
            u={x+2 for x in t['U']}
            first=set(range(3))|set(range(21,30))
            second=set(range(30))
            if choice==45 or (choice==42 and g>0):first|=u
            if choice==39 or (choice==42 and g>0):second-=u
            assert [sorted(first),sorted(second)]==t['steps_slots'] and len(first)+len(second)==choice
            batch[0].update(first);batch[1].update(second)
        calls=sum(map(len,batch))
        assert 39<=calls<=48 and all(r['call_trace'][j]['physical_calls']==calls and
            r['call_trace'][j]['batch_slots']==list(map(sorted,batch)) for r in live)
        physical+=calls
    return n,physical

def adaptive(readonly):
    # Content hashes and independent acceptance anchor the historical wave set.
    manifest={line[66:]:line[:64] for line in (ADAPTIVE/'DONE').read_text().splitlines()}
    def load(path):
        assert digest(ADAPTIVE/path)==manifest[path],path
        return read(ADAPTIVE/path)
    outcome=load('checks/independent.json')
    audit=load('checks/waves_audit.json')
    deploy=load('plans/deployment.json')
    summary=load('results/summary.json')['Adaptive']
    run=load('plans/run.json')
    assert audit['status']==outcome['status']=='PASS'
    assert run['signature']==canonical(run['spec']) and run['spec']['deployment']==deploy['signature']
    assert deploy['signature']==canonical({k:v for k,v in deploy.items() if k not in ('signature','router_sha256')})
    assert deploy['signature']=='5a29cf42e855173a3e68b43a5256fa185f8376e60dc61a487998a61bdff0c756'
    assert outcome['router']==deploy['router_sha256']==digest(ADAPTIVE/'weights/router.pt')
    assert outcome['router']==manifest['weights/router.pt']
    proof=audit['cases']['Adaptive']
    filehash=proof['per_wave_sha256']
    passed=outcome['closed']['Adaptive']
    spec=run['spec']['inference']['Adaptive']
    assert spec==proof['signature'] and spec['case']=='Adaptive'
    assert spec['signature_sha256']==canonical({k:v for k,v in spec.items() if k!='signature_sha256'})
    assert spec['deployment_sha256']==manifest['plans/deployment.json'] and spec['deployment']==deploy['signature']
    assert spec['router_sha256']==deploy['router_sha256'] and spec['eta']==deploy['eta']
    prior=read(OLD/'plans/eval.json')
    assert all(prior[k]==spec[k] for k in ['K','N','d','batch','H','E','stats_sha256','env_seed','noise_seed',
                  'model_sha256','protocol_sha256','topology_sha256','noise_sha256'])
    assert spec['parent_router_sha256']==prior['router_sha256'] and spec['action_blocks']==[39,42,45]
    assert not spec['smoke'] and spec['protocol_sha256']==W['protocol_sha256']
    assert digest(ADAPTIVE/'checks/anchor.json')==manifest['checks/anchor.json']
    rows=[];files={};stream=hashlib.sha256();gaps=[];batches=physical=0;cards={}
    for w,b in enumerate(P['waves']):
        name=f'wave_{w:03d}.json'
        path=ADAPTIVE/'recordings/Adaptive'/name
        if not path.is_file():
            gaps.append(w);continue
        files[name]=digest(path)
        assert files[name]==filehash[name]==manifest['recordings/Adaptive/'+name]
        x=read(path)
        e=x['execution']
        assert e['signature']==spec and e['stage']=='formal' and x['sha256']==canonical(x['rows'])
        assert e['topology']==P['topology'][b['worker']]
        g=e['physical']['gpu']
        path_gpu=f'checks/gpu{g}.json'
        if g not in cards:cards[g]=load(path_gpu)
        card=cards[g]
        assert card['device']==e['physical']==P['topology'][g] and card['status']=='PASS'
        assert card['anchor_sha256']==manifest['checks/anchor.json'] and card['signature']==spec['deployment']
        assert e['cross_sha256']==manifest[path_gpu]
        nb,nc=verify_adaptive_wave(x['rows'],spec,b)
        batches+=nb;physical+=nc
        for r in x['rows']:
            assert r['physical']==e['physical']
            stream.update((json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode())
            rows.append(slim(r))
    success=sum(z['success'] for z in rows)
    long=sum(z['success'] for z in rows if z['suite']=='libero_10')
    totals=stats(rows,batches,physical)
    assert len(set(key(r) for r in rows))==len(rows)
    if not gaps:
        assert len(rows)==2000==passed['episodes'] and {key(r) for r in rows}==OFFICIAL
        assert files==filehash and passed['success']==summary['success']==success
        assert passed['long']==summary['long']==long
        assert batches==proof['batches']==passed['batches']
        assert physical==proof['physical_calls']==passed['physical']
        assert totals['requests']==proof['requests']==passed['requests']
        assert abs(totals['cost']-passed['mean'])<1e-12
        assert all(passed['tiers'].get(str(k),0)==totals['n'+str(k)] for k in (39,42,45))
        assert all(math.isclose(totals[k],summary[k],abs_tol=1e-12) for k in
                   ('logical_calls','mean_cost','mean_episode_calls','physical_calls','n39','n42','n45','p39','p42','p45'))
    print('R21 Adaptive',len(rows),'requests',totals['requests'],'mean',totals['cost'],flush=True)
    cache=commit('review/R21.json',rows,readonly)
    return dict(verified=len(rows),gaps=gaps,success=success,long=long,raw=files,
        stream=stream.hexdigest(),rows_sha256=cache,spec=canonical(spec),**totals)

def audit(readonly=False):
    # Defer access to the historical formal trajectories until a signed R21B release exists.
    from bundle import spec
    spec('Adaptive')
    manifest={line[66:]:line[:64] for line in (OLD/'DONE').read_text().splitlines()}
    for f in ['checks/acceptance.json','checks/history.json','plans/run.json','plans/eval.json','plans/waves.json']:
        assert digest(OLD/f)==manifest[f],f
    records={case:(adaptive(readonly) if case=='R21' else check(case,manifest,readonly)) for case in EXPECTED}
    prior={key(r):r for r in read('review/R17.json')}
    for case,v in records.items():
        gaps=[]
        for r in read('review/'+case+'.json'):
            wrong=[k for k in IDENTITY if r[k]!=prior.get(key(r),{}).get(k)]
            if wrong:gaps.append([list(key(r)),wrong])
        v['pair_gaps_vs_R17']=gaps
        print(case,'gaps vs R17',len(gaps))
    commit('checks/history.json',records,readonly)
    return records

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--readonly',action='store_true')
    audit(ap.parse_args().readonly)
