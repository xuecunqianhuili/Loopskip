"""Read-only reference ingestion for R18C. No model, simulation or scheduler imports."""
import argparse,csv,hashlib,itertools,json,math,os,tempfile
from collections import Counter
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[1]
assert __debug__ and D==Path.cwd() and D.name=='R18C'
A=D.parent/'R18A'; R=D.parent/'R17'
S=('libero_spatial','libero_object','libero_goal','libero_10')
REF={'R17':('R17/recordings',1944,476),'BS2-42':('R14C/recordings/BS2-42',1941,474),
     'P42':('R14B/recordings/P42',1938,476),'F60':('R14B/recordings/F60',1937,475),'F150':('R10F/recordings/F5_42',1941,472),'P90-B':('R14B/recordings/P90-B',1927,461),'BS5-90':('R14C/recordings/BS5-90',1938,468)}
WEIGHTS='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
DEPLOY='a9c8df79dd8c4d0f9296de41c3217e32b20e9529daf7585f9e82ae3487318281'
NAMES=['P42']+[''.join(t) for t in itertools.combinations('123456',3)]
ID=['suite','task_id','episode','initial_state_sha256']
SHARED=['env_seed','noise_seed','noise_sha256','wave','slot','first_frame_sha256']
OBS=['input_sha256','proprio_sha256']
def read(p):return json.loads(Path(p).read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def pack(o):return json.dumps(o,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()
def canon(o):return sha(pack(o))
def key(r):return tuple(r[n] for n in ID)
def named(u):return ''.join(map(str,u)) or 'P42'
def save(p,b,readonly=False):
    p=Path(p);assert D in p.resolve().parents
    if not isinstance(b,bytes):b=pack(b)+b'\n'
    if readonly or p.exists():
        assert p.read_bytes()==b,('mismatched artifact',p)
        return sha(b)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,prefix='.'+p.name) as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    temp=Path(f.name)
    assert temp.read_bytes()==b
    os.replace(temp,p)
    return sha(b)
def metadata():
    sources=read(A/'checks/sources.json');analysis=read(A/'plans/analysis.json');v=read(A/'checks/verify.json');end=read(A/'DONE')
    assert v['status']=='PASS' and digest(A/'checks/verify.json')==end['verified']
    assert canon(analysis['spec'])==end['signature']==analysis['signature']==v['analysis_signature']
    for f in ('checks/sources.json','plans/analysis.json','results/episodes.csv'):
        assert digest(A/f)==v['sha256'][f]
    done={name:h for h,name in (line.split(maxsplit=1) for line in (R/'DONE').read_text().splitlines())}
    assert digest(R/'DONE')==analysis['spec']['anchors']['../R17/DONE']==sources['files']['../R17/DONE']
    for f in ('plans/run.json','plans/eval.json','plans/deployment.json','checks/acceptance.json','checks/history.json',
              'checks/waves_audit.json','plans/waves.json','results/per_task_time.csv','weights/router.pt','weights/router.json'):
        assert done[f]==digest(R/f)
        if f!='weights/router.json':assert done[f]==sources['files']['../R17/'+f]
    checks=read(R/'checks/acceptance.json');run=read(R/'plans/run.json');dep=read(R/'plans/deployment.json')
    assert checks['status']=='PASS' and checks['signature']==run['signature']==canon(run['spec'])
    assert checks['deployment']==dep['signature']==run['spec']['model']
    assert checks['router']==done['weights/router.pt']==dep['router_sha256']==analysis['spec']['router']==WEIGHTS
    assert done['plans/deployment.json']==DEPLOY==run['spec']['deployment']
    assert list(map(named,dep['paths']))==NAMES
    spec=read(R/'plans/eval.json');waves=read(R/'plans/waves.json')
    assert spec==run['spec']['inference']==sources['specs']['R'] and spec['router_sha256']==WEIGHTS and not spec['smoke']
    assert canon(waves['protocol'])==waves['protocol_sha256']==spec['protocol_sha256']
    hist=read(R/'checks/history.json');audit=read(R/'checks/waves_audit.json')
    assert audit['signature']==spec and audit['status']=='PASS' and not audit['smoke']
    info={}
    for name,(folder,n,long) in REF.items():
        case='F5_42' if name=='F150' else name
        if name=='R17':sp=spec; hashes=audit['per_wave_sha256']
        else:
            sp=read(D.parent/folder.split('/')[0]/'results'/case/'spec.json')
            if name in ('P90-B','BS5-90'):
                root=D.parent/folder.split('/')[0]
                frozen=read(root/'plans/frozen.json')
                assert frozen['signatures'][name]==sp['signature_sha256']
                assert sp['N']==5 and sp['action_blocks']==90 and sp['d']==.2
                assert sp['lock_sha256']==digest(root/'plans/paths.json')
                assert all(digest((root.parent if k.startswith("R10F/") else root)/k)==v for k,v in sp['code'].items())
                hashes={p.name:digest(p) for p in sorted((D.parent/folder).glob('wave_*.json'))}
                if name=='P90-B':
                    verdict=read(root/'checks/rev_raw_P90-B.json')
                    records=verdict['sources']
                    assert records['wave_files']==canon(hashes)
                else:
                    verdict=read(root/'checks/stats_audit_BS5-90.json')
                    records=verdict['sources']
                    au=read(root/'checks/audit_c.json')
                    assert au['status']=='PASS' and au['groups'][name]['wave_files_sha256']==canon(hashes)
                assert verdict['status']=='PASS' and verdict['episodes']==2000
                for tag,file in [('run','run.json'),('episodes','episodes.jsonl'),('spec','spec.json')]:
                    assert records[tag]==digest(root/'results'/name/file)
            else:
                h=hist[name];assert h['verified']==2000 and not h['gaps'] and h['spec']==canon(sp)
                hashes=h['raw']
        if name!='F150':assert canon({k:v for k,v in sp.items() if k!='signature_sha256'})==sp['signature_sha256']
        assert sp['case']==case and all(sp[f]==spec[f] for f in ('env_seed','noise_seed','noise_sha256','protocol_sha256','model_sha256','topology_sha256'))
        assert set(hashes)=={f'wave_{j:03d}.json' for j in range(500)}
        if name in ('P42','BS2-42','R17'):
            code={'P42':'P','BS2-42':'B','R17':'R'}[name]
            assert sources['folders'][code]=='../'+folder and sources['per_wave_sha256'][code]==hashes and sources['specs'][code]==sp
        info[name]=dict(folder=folder,spec=sp,hashes=hashes)
    return info,waves
def index(meta,w,name):
    file=f'wave_{w:03d}.json';m=meta[name];p=D.parent/m['folder']/file
    raw=p.read_bytes();assert sha(raw)==m['hashes'][file],p
    x=json.loads(raw)
    assert x['execution']['signature']==m['spec'] and len(x['rows'])==4
    assert x['execution'].get('stage')=='formal' or name=='F150' and 'stage' not in x['execution']
    return x['rows']
def compact(r,plan,w,spec):
    assert r['wave']==w and all(r[k]==v for k,v in plan.items()) and all(r[k]==v for k,v in spec.items())
    assert r['env_seed']==r['noise_seed']==42 and r['first_frame_sha256']==r['rgb_sha256'][0]
    assert sha(np.asarray(r['initial_state'],'<f8').tobytes())==r['initial_state_sha256']
    assert type(r['success']) is bool and r['terminal']==('success' if r['success'] else 'timeout')
    limit=700 if r['suite']=='libero_10' else 400
    assert 0<r['steps']<=limit and (r['success'] or r['steps']==limit) and r['requests']==(r['steps']+7)//8
    assert math.isclose(r['episode_s'],(r['end_ns']-r['start_ns'])*1.e-9,abs_tol=1e-11)
    d={k:r[k] for k in ID+SHARED+['success','terminal','requests','steps','episode_s','planning_s','action_sha256']}
    for k in OBS:
        if r['case']=='F5_42':assert k not in r
        else:d[k]=r[k][0]
    return d
def history(readonly):
    meta,waves=metadata();plan=waves['protocol']['waves'];cached={};methods={};stats=Counter()
    ref={}
    for name in REF:
        m=meta[name];cases={}
        for w in range(500):
            for row,slot in zip(index(meta,w,name),plan[w]['slots'],strict=True):
                item=compact(row,slot,w,m['spec']);k=key(item)
                assert k not in cases;cases[k]=item
                if name=='R17':
                    tr=row['call_trace'];seq=[named(e['U']) for e in tr]
                    assert len(seq)==row['requests']
                    assert all(t['accepted']==(t['gate']>0) and a==(NAMES[t['proposal']] if t['accepted'] else 'P42') for a,t in zip(seq,tr))
                    stats.update(requests=len(seq),splits=len(seq)-seq.count('P42'),pure_P42=int(set(seq)=={'P42'}),
                        gate_changes=sum((a=='P42')!=(b=='P42') for a,b in zip(seq,seq[1:])),
                        nonempty_changes=sum(a!=b and 'P42' not in (a,b) for a,b in zip(seq,seq[1:])),
                        intervention_episodes=int(any(a not in ('P42','123') for a in seq)))
                else:assert all(item[c]==ref[k][c] for c in SHARED+([] if name=='F150' else OBS)),(name,k)
        if name=='R17':ref=cases
        assert len(cases)==2000 and set(cases)==set(ref) and {k[:3] for k in cases}==set(itertools.product(S,range(10),range(50)))
        n=sum(r['success'] for r in cases.values());long=sum(r['success'] for r in cases.values() if r['suite']=='libero_10')
        assert (n,long)==REF[name][1:]
        methods[name]=dict(success=n,long=long,n=len(cases),missing=OBS if name=='F150' else [],spec_sha256=canon(m['spec']),folder=m['folder'],raw_sha256=canon(m['hashes']))
        cached[name]=list(cases.values())
        print('reference verified',name,len(cases),n,long,flush=True)
    assert [stats[k] for k in ('requests','splits','pure_P42','gate_changes','nonempty_changes')]==[40451,8489,559,3516,2246]
    with (A/'results/episodes.csv').open(newline='') as f:
        a={(r['suite'],int(r['task_id']),int(r['init_state']),r['stabilized_state_hash']):r for r in csv.DictReader(f)}
    assert set(a)==set(ref)
    for m,c in [('P42','P'),('BS2-42','B'),('R17','R')]:
        assert all(int(a[key(r)][c])==r['success'] for r in cached[m])
    h=save(D/'review/history18.json',cached,readonly)
    receipt=dict(status='PASS',methods=methods,r17=stats,index_sha256=h,archive_R17=digest(R/'DONE'),archive_R18A=digest(A/'DONE'),
                 r17_router=WEIGHTS,r17_deployment=DEPLOY,identity=ID,checks=SHARED+OBS)
    save(D/'checks/history18.json',receipt,readonly)
    print('references PASS',dict(stats),flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--history',action='store_true')
    parser.add_argument('--readonly',action='store_true')
    args=parser.parse_args()
    if args.history:history(args.readonly)
    else:
        from pair_tables18 import build
        build(args.readonly)
if __name__=='__main__':main()
