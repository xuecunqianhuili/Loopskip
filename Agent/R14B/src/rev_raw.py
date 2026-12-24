"""Independent closed-loop audit from atomic wave files. Does not import the serving path."""
import collections, hashlib, itertools, json, math, re
from pathlib import Path
import numpy as np
from rev_sessions import Journal, sessions
from rev_history import OUT,F,DESIGN,STATIC,WEIGHT,CASE,H,read,save,digest,canonical
CHECK=OUT/'checks'
RES=OUT/'results'
PL=OUT/'plans'
HISTORY='F150'
A=OUT.parent/'R14A_F5'
REUSED=('F150','F36','L30')
CFG=read(DESIGN)
assert digest(DESIGN)==DESIGN.with_suffix('.sha256').read_text().split()[0]=='852e4292ef0db7211d29901270c0008de5a704c7dd7e77653997a13aa8a33138'
assert CFG['weight']==WEIGHT
CASES=tuple(CFG['calls'])
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
TASKS=tuple(itertools.product(SUITES,range(10)))
ALL=set(itertools.product(SUITES,range(10),range(50)))
TIMES={'reset_start_ns','service_start_ns','service_end_ns','request_ms','batch_ms','wall_s','episode_s','planning_s','request_start_ns','request_end_ns','start_ns','end_ns'}
WAVES=read(PL/'waves.json')
P=WAVES['protocol']
PROOF=read(CHECK/'protocol.json')
HIST_SPEC=read(CASE/'spec.json')
assert __debug__ and PROOF['status']=='PASS' and PROOF['spec']==HIST_SPEC
assert digest(F/'plans/waves.json')==PROOF['waves_sha256']==digest(PL/'waves.json')
assert CFG['protocol_sha256']==canonical(P) and CFG['topology_sha256']==canonical(P['topology'])
assert len(P['waves'])==500 and P['repeat']==[62*i for i in range(8)]
assert digest(F/'checks/eval_tasks.json')==P['tasks_sha256']
LANG={(r['suite'],r['task']):r['language'] for r in read(F/'checks/eval_tasks.json')['tasks']}
assert set(LANG)==set(TASKS)


def check_fields(item,**ref):
    for k,v in ref.items(): assert item[k]==v,(k,item[k],v)


def identity(item):
    return item['suite'],item['task_id'],item['episode']


def mask_table(case):
    depths=CFG['calls'][case]
    n=len(depths)
    modes=['S24' if case=='S36' and d==24 else f'D{d}' for d in depths]
    physical=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
    slots=[]
    for mode,depth in zip(modes,depths):
        if mode=='S24': keep=[j for j in range(30) if j not in (3,4,11,12,19,20)]
        else: keep=[0,1,2]+list(range(33-depth,30))
        assert len(keep)==depth
        slots.append(keep)
    masks=[[''.join(str(i-j+1) for i in row if j<=i<j+6) for j in (3,9,15,21)] for row in slots]
    for mode,items in zip(modes,masks):
        assert items[-1]=='123456'
        if mode=='S24': assert items==CFG['partial'][mode]
        if mode=='D15': assert items[2:]==CFG['partial'][mode]
    visited=[sum(bool(m) for m in ms) for ms in masks]
    k=visited[0] if len(set(visited))==1 else visited
    grid=np.asarray([(n-i)/n for i in range(n+1)],dtype=np.float32)
    schedule=[dict(t=float(np.float32(1000)*grid[i]),d=1/n,dt=float(grid[i+1]-grid[i])) for i in range(n)]
    order=[[physical[i] for i in q] for q in slots]
    calls=sum(map(len,order))
    assert calls==int(case[1:].split('-')[0])
    trace=dict(Kv=4,N=n,d=1/n,H=8,E=8,batch=4,video_depth=30,action_blocks=calls,video_prefills=1,
               velocity_calls=n,video_order=physical,action_order=order)
    if case==HISTORY:
        trace.update(Ka=4,video_rounds=4,action_rounds=20)
    else: trace.update(steps_slots=slots)
    return dict(route=case,K=k,N=n,d=1/n,action_blocks=calls,steps_slots=slots,modes=modes,
                masks=masks,depths=depths,schedule=schedule),trace


def spec_for(case):
    design,trace=mask_table(case)
    if case==HISTORY: spec=HIST_SPEC
    else:
        spec=read(RES/case/'spec.json')
        assert digest(PL/'frozen.json')==(PL/'frozen.sha256').read_text().split()[0]
        assert read(PL/'frozen.json')['signatures'][case]==spec['signature_sha256']
        assert spec['signature_sha256']==canonical({k:v for k,v in spec.items() if k!='signature_sha256'})
        check_fields(spec,case=case,**design,lock_sha256=digest(PL/'paths.json'),comparisons_sha256=digest(DESIGN),code_sha256=canonical(spec['code']))
        assert {'src/paths14b.py','src/worker14.py','src/proto14.py','env.sh'}<=set(spec['code'])
        for rel,sha in spec['code'].items():
            assert digest((OUT.parent if rel.startswith('R10F/') else OUT)/rel)==sha,rel
    check_fields(spec,model='F5',model_sha256=WEIGHT,noise_seed=42,env_seed=42,noise_sha256=HIST_SPEC['noise_sha256'],**STATIC)
    return spec,design,trace


def sigrows(rows):
    return canonical([{k:v for k,v in row.items() if k not in TIMES|{'physical'}} for row in rows])


def cross_check(g,need):
    observed={}
    for w in need:
        path=CHECK/f'transfer/gpu{g}/wave_{w:03d}.json'
        x=read(path)
        old=read(F/f'recordings/{H}/wave_{w:03d}.json')
        for wave in (x,old):
            assert canonical(wave['rows'])==wave['sha256']
            assert wave['execution']['signature']==HIST_SPEC
        assert x['source']==digest(OUT/'src/replay.py')
        assert x['execution']['physical']==P['topology'][g]
        assert sigrows(old['rows'])==sigrows(x['rows'])
        observed[w]=digest(path)
    return observed


def cross_gate(g):
    gate=CHECK/f'gpu{g}.json'
    item=read(gate)
    check_fields(item,status='PASS',signature=HIST_SPEC,device=P['topology'][g])
    assert {e['wave']:e['raw_sha256'] for e in item['evidence']}==cross_check(g,[0,62])
    return digest(gate)


def replay():
    gate=read(CHECK/'replay_F150.json')
    check_fields(gate,status='PASS',spec=HIST_SPEC,episodes=32,history_sha256=digest(CHECK/'rev_history.json'))
    observed={}
    assert [r['wave'] for r in gate['evidence']]==P['repeat']
    for item in gate['evidence']:
        w,g=item['wave'],item['gpu']
        history=read(F/f'recordings/{H}/wave_{w:03d}.json')
        h=cross_check(g,[w])[w]
        check_fields(item,raw_sha256=h,history_sha256=history['sha256'],matched_sha256=sigrows(history['rows']))
        observed[w]=dict(gpu=g,sha256=h)
    return observed


def extract(row,case,spec,trace):
    check_fields(row,**spec)
    req,steps=row['requests'],row['steps']
    limit=700 if row['suite']=='libero_10' else 400
    assert type(req)==type(steps)==int and req==(steps+7)//8 and 0<steps<=limit
    assert type(row['success'])==bool and row['terminal']==('success' if row['success'] else 'timeout')
    assert row['success'] or steps==limit
    for name in ('rgb_sha256','raw_plan_sha256','plan_sha256')+(() if case==HISTORY else ('input_sha256',)):
        assert len(row[name])==req and all(re.fullmatch('[0-9a-f]{64}',x) for x in row[name])
    state=np.asarray(row['initial_state'],dtype='<f8')
    assert state.ndim==1 and state.size>0 and np.isfinite(state).all()
    assert hashlib.sha256(state.tobytes()).hexdigest()==row['initial_state_sha256']
    assert row['first_frame_sha256']==row['rgb_sha256'][0]
    plan=np.asarray(row['plans'],dtype='<f4')
    commands=np.asarray(row['commands'],dtype='<f4')
    assert plan.shape==(req,8,7) and commands.shape==(steps,7)
    assert np.isfinite(plan).all() and np.isin(plan[...,6],[-1,0,1]).all()
    assert commands.tobytes()==plan.reshape(-1,7)[:steps].tobytes()
    assert hashlib.sha256(commands.tobytes()).hexdigest()==row['action_sha256']
    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in plan]==row['plan_sha256']
    assert len(row['call_trace'])==req
    for c in row['call_trace']: check_fields(c,**trace)
    if case!=HISTORY:
        assert row['input_sha256'][0]==canonical([row['first_frame_sha256'],row['proprio_sha256'][0],LANG[row['suite'],row['task_id']],0,0.])
        for col in ('normalized_sha256','proprio_sha256'):
            assert len(row[col])==req and all(re.fullmatch('[0-9a-f]{64}',h) for h in row[col])
        assert 0<row['reset_start_ns']<=row['start_ns']
        assert len(row['service_start_ns'])==len(row['service_end_ns'])==req
        for j,(a,b) in enumerate(zip(row['service_start_ns'],row['service_end_ns'])):
            assert row['request_start_ns'][j]<=a<b<=row['request_end_ns'][j]
            assert math.isclose((b-a)*1.e-6,row['batch_ms'][j],abs_tol=1.e-6)

    start=row['start_ns']
    end=row['end_ns']
    assert type(start)==type(end)==int and 0<start<end
    assert all(len(row[f])==req for f in ('request_start_ns','request_end_ns','request_ms','batch_ms','active_slots'))
    spans=[]
    prev=start
    for a,b,m,t in zip(row['request_start_ns'],row['request_end_ns'],row['request_ms'],row['batch_ms'],strict=True):
        assert type(a)==type(b)==int and prev<=a<b<=end
        assert m==(b-a)*1.e-6 and 0<t<=m+1.e-6
        spans.append(b-a)
        prev=b
    ep=(end-start)*1.e-9
    planning=sum(spans)*1.e-9
    assert row['wall_s']+1.e-6>=ep>=planning>0
    assert math.isclose(ep,row['episode_s'],rel_tol=1.e-12) and math.isclose(planning,row['planning_s'],rel_tol=1.e-12)
    keep=('suite','task_id','episode','wave','slot','initial_state_sha256','first_frame_sha256','noise_sha256',
          'protocol_sha256','topology_sha256','model_sha256','env_seed','steps','requests','action_sha256','terminal')
    return dict(case=case,**{k:row[k] for k in keep},success=int(row['success']),episode_s=ep,planning_s=planning,
                input0_sha256=row.get('input_sha256',['NA'])[0],request_mean_ms=planning*1000/req,
                queue_ipc_s=planning-sum(row['batch_ms'])/1000)


def inspect_wave(path,case,spec,trace,w,stage,cross):
    x=read(path)
    rows=x['rows']
    assert len(rows)==4 and canonical(rows)==x['sha256'],path
    ex=x['execution']
    wave=P['waves'][w]
    logical=P['topology'][wave['worker']]
    check_fields(ex,signature=spec,topology=logical)
    assert len(set(ex['clients']))==4
    phys=ex['physical']
    g=phys['gpu']
    assert {k:v for k,v in phys.items() if k!='worker'}=={k:v for k,v in P['topology'][g].items() if k!='worker'}
    if case!=HISTORY:
        if g not in cross: cross[g]=cross_gate(g)
        cert=CHECK/ex['path_check_file']
        assert cert.parent==CHECK and cert.name.startswith(f'path_gpu{g}')
        check_fields(ex,stage=stage,cross_sha256=cross[g],path_check_sha256=digest(cert))
        assert digest(cert)==cert.with_suffix('.sha256').read_text().split()[0]
        check_fields(read(cert),status='PASS',anchor=digest(CHECK/'step0.json'))
    summary=[]
    for r,s in zip(rows,wave['slots'],strict=True):
        check_fields(r,**s,**logical,wave=w,physical=phys)
        summary.append(extract(r,case,spec,trace))
    times=[]
    for j in range(max(r['requests'] for r in rows)):
        active=[i for i,r in enumerate(rows) if j<r['requests']]
        t=rows[active[0]]['batch_ms'][j]
        assert all(rows[i]['active_slots'][j]==active and rows[i]['batch_ms'][j]==t for i in active)
        times.append(t)
    return x,summary,times


def repeats(case,spec,trace,cross):
    mark=read(CHECK/f'repeat_{case}.json')
    check_fields(mark,status='PASS',differences=0,excluded=64,spec=spec)
    journal=Journal()
    sigs={}
    captures={}
    workers=[set() for i in range(2)]
    subprocesses=[set() for i in range(2)]
    for stage in ('repeatA','repeatB'):
        suites=set()
        pad=early=False
        for i,w in enumerate(P['repeat']):
            file=CHECK/f'repeat/{case}/{stage}/wave_{w:03d}.json'
            x,summary,times=inspect_wave(file,case,spec,trace,w,stage,cross)
            journal.inspect(case,x,stage,w)
            sig=sigrows(x['rows'])
            check_fields(mark['waves'][i],wave=w,sha256=sig)
            assert mark['waves'][i]['files'][int(stage=='repeatB')]==digest(file)
            assert sigs.setdefault(w,sig)==sig
            run=x['execution']
            segment=int(stage=='repeatB')
            workers[segment].add(run['worker_pid'])
            subprocesses[segment].update(run['clients'])
            captures[str(file.relative_to(OUT))]=digest(file)
            suites.update(r['suite'] for r in summary)
            pad|=any(r['requests']<len(times) for r in summary)
            early|=any(r['success'] and r['steps']<P['horizon_limits'][r['suite']] for r in summary)
        assert suites==set(SUITES) and pad and early
    for i,j in itertools.combinations(range(2),2):
        assert workers[i].isdisjoint(workers[j]) and subprocesses[i].isdisjoint(subprocesses[j])
    return sigs,captures


def finished():
    cases=[]
    for case in CASES:
        if case in REUSED:
            if all((CHECK/name).exists() and read(CHECK/name)['status']=='PASS' for name in (f'rev_archive_{case}.json',f'replay_{case}.json')):
                cases.append(case)
        else:
            path=RES/case/'run.json'
            if path.exists() and read(path).get('episodes')==2000: cases.append(case)
    return cases


def audit_case(case,fresh=False):
    assert case in finished()
    if case in REUSED:
        from rev_replay import qualify
        return qualify(case)
    spec,design,trace=spec_for(case)
    root=OUT
    folder=RES/case
    raw=root/'recordings'/case
    run=read(folder/'run.json')
    check_fields(run,episodes=2000,episodes_sha256=digest(folder/'episodes.jsonl'))
    check_fields(run,**spec,waves=500)
    assert run['full_elapsed_s']+1.e-6>=run['net_execution_s']>0
    assert {x.name for x in raw.glob('wave_*.json')}=={f'wave_{w:03d}.json' for w in range(500)}
    waves={f.name:digest(f) for f in sorted(raw.glob('wave_*.json'))}
    rawfiles={'episodes':run['episodes_sha256'],'spec':digest(folder/'spec.json'),'run':digest(folder/'run.json'),
              'journal_sha256':digest(OUT/'src/rev_sessions.py'),'audit_sha256':digest(__file__),'wave_files':canonical(waves)}
    cross={}
    rawfiles['session_sha256']=sessions(case,spec,run)
    sigs,chks=repeats(case,spec,trace,cross)
    rawfiles.update(repeats=canonical(chks),check=digest(CHECK/f'repeat_{case}.json'))
    cache=OUT/f'cache/review/{case}.json'
    header=CHECK/f'rev_raw_{case}.json'
    if not fresh and cache.exists() and header.exists():
        certified=read(header)
        if certified['sources']==rawfiles and certified['cache_sha256']==digest(cache):
            for g,h in certified['cross'].items(): assert cross_gate(int(g))==h
            return read(cache)
    print('Rebuilding',case,'from 500 committed waves',flush=True)
    canonical_rows={}
    rows=[]
    devices=[]
    req_ms=[]
    queue_ms=[]
    batch_ms=[]
    barrier_ms=[]
    journal=Journal()
    for w in range(500):
        path=raw/f'wave_{w:03d}.json'
        x,items,times=inspect_wave(path,case,spec,trace,w,'formal',cross)
        if w in sigs: assert sigrows(x['rows'])==sigs[w]
        ex=x['execution']
        phys=ex['physical']
        commits,assignments=journal.inspect(case,x,'formal',w)
        before=ex.get('before',{})
        for j in range(len(times)):
            arrivals=[r['request_start_ns'][j] for r in x['rows'] if r['requests']>j]
            barrier_ms.extend((max(arrivals)-ns)/1e6 for ns in arrivals)
        devices.append(dict(case=case,wave=w,logical_gpu=ex['topology']['gpu'],**phys,
                           worker_commit_acks=commits,manager_assignments=assignments,
                           admitted_free_MiB=before.get('available_mib','NA'),admitted_util_pct=before.get('util_percent','NA'),
                           free_end_MiB=x.get('memory_free_MiB','NA'),reserved_GiB=x.get('reserved_GiB','NA'),
                           worker_pid=ex['worker_pid'],wave_s=x['wave_s'],peak_GiB=x['peak_GiB'],
                           requests=sum(i['requests'] for i in items),batches=len(times),sha256=waves[path.name]))
        batch_ms.extend(times)
        rows.extend(items)
        for item in x['rows']:
            req_ms.extend(item['request_ms'])
            queue_ms.extend(a-b for a,b in zip(item['request_ms'],item['batch_ms'],strict=True))
            key=identity(item)
            assert key not in canonical_rows
            canonical_rows[key]=canonical(item)
    assert set(canonical_rows)==ALL and len(rows)==2000
    with (folder/'episodes.jsonl').open('rb') as fp:
        for rawline in fp:
            item=json.loads(rawline)
            assert canonical_rows.pop(identity(item))==canonical(item)
    assert not canonical_rows
    payload=dict(rows=sorted(rows,key=identity),devices=devices,batch_ms=batch_ms,request_ms=req_ms,queue_ms=queue_ms,barrier_ms=barrier_ms,
                 wait_s=run.get('wait_s','NA'),design=design,net_execution_s=run['net_execution_s'],full_elapsed_s=run['full_elapsed_s'])
    save(cache,payload)
    save(header,dict(status='PASS',case=case,sources=rawfiles,cross=cross,cache_sha256=digest(cache),
                     episodes=len(rows),waves=len(devices),requests=len(req_ms),batches=len(batch_ms),design=design))
    return payload
