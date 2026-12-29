"""Verify original waves, signatures and pairing keys, independent of the new policy."""
from __future__ import annotations
import argparse, hashlib, itertools, json
from pathlib import Path

from common import read, digest, canonical, OFFICIAL_STATS_SHA, SUITES
from protocol09 import validate, atomic, key

R=Path(__file__).resolve().parents[1]
assert R.name=='R21' and Path.cwd()==R and __debug__
OLD=R.parent/'R17'
W=read(OLD/'plans/waves.json')
P=W['protocol']
assert W['protocol_sha256']==canonical(P)=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
assert P['stats']==OFFICIAL_STATS_SHA and len(P['waves'])==500 and P['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
EXPECTED={'R17':(1944,476),'BS2-42':(1941,474),'P42':(1938,476),'F60':(1937,475)}
IDENTITY=['suite','task_id','episode','initial_state_sha256','noise_sha256','env_seed','noise_seed','slot','wave','first_frame_sha256','input_sha256','proprio_sha256']
OFFICIAL=set(itertools.product(SUITES,range(10),range(50)))
TRIPLES=[()]+list(itertools.combinations(range(1,7),3))

def slim(r):
    d={k:r[k] for k in IDENTITY+['success','episode_s','requests','planning_s','steps','terminal','action_sha256']}
    for k in ['proprio_sha256','input_sha256']: d[k]=d[k][0]
    return d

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
        requests=requests,batches=batches,physical=physical,cost=spec['action_blocks'],
        stream=stream.hexdigest(),rows_sha256=cache,spec=canonical(spec))

def audit(readonly=False):
    manifest={line[66:]:line[:64] for line in (OLD/'DONE').read_text().splitlines()}
    for f in ['checks/acceptance.json','checks/history.json','plans/run.json','plans/eval.json','plans/waves.json']:
        assert digest(OLD/f)==manifest[f],f
    records={case:check(case,manifest,readonly) for case in EXPECTED}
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
