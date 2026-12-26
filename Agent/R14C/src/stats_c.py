"""CPU-only R14C complete-case report. Read-only R14B raw validators and statistics."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import math

import numpy as np
import stats_c_history as h
from stats_c_history import ROOT,B,RES,CHECK,BOOT,digest,save,read,canonical,rr,rs
from rev_timing import seconds
from rev_verify import verify_clock,verify_exposure,compare,quantile

PL=ROOT/'plans'
CASES=('BS5-90','BS2-42')
REF={'BS5-90':('P90-B','F150'),'BS2-42':('P42','F60')}
PAIRS=[(case,REF[case][i]) for i in (0,1) for case in CASES]
PRE=[0,1,2]
D12=PRE+list(range(21,30))
SLOTS={CASES[0]:[D12,D12,PRE+[9,10,11]+list(range(21,30)),PRE+list(range(12,30)),list(range(30))],
       CASES[1]:[PRE+[3,4,5]+list(range(21,30)),PRE+list(range(6,30))]}
PHYS=[0,1,2]+list(range(3,9))*4+[9,10,11]
ROUNDS=['pre']*3+sum(([j]*6 for j in range(1,5)),[])+['coda']*3
assert __debug__

def spec_for(case):
    assert case in CASES and digest(PL/'waves.json')==digest(B/'plans/waves.json')
    for name in ('paths','comparisons','frozen'):
        assert digest(PL/f'{name}.json')==(PL/f'{name}.sha256').read_text().split()[0]
    plan=read(PL/'comparisons.json')
    assert plan['formal']==list(CASES) and plan['pairs']==[[k,*REF[k]] for k in CASES]
    assert plan['tests']=='exploratory' and plan['seed']==42
    spec=read(RES/case/'spec.json')
    rr.check_fields(spec,**dict(rr.HIST_SPEC,case=case),route=case,**read(PL/'paths.json')[case])
    assert spec['signature_sha256']==read(PL/'frozen.json')['signatures'][case]
    assert spec['signature_sha256']==canonical({k:v for k,v in spec.items() if k!='signature_sha256'})
    assert spec['code_sha256']==canonical(spec['code'])
    for name,sha in spec['code'].items():
        root=ROOT.parent if name.startswith('R10F/') else ROOT
        assert digest(root/name)==sha
    assert spec['lock_sha256']==digest(PL/'paths.json') and spec['comparisons_sha256']==digest(PL/'comparisons.json')
    slots=SLOTS[case]
    n=len(slots)
    order=[[PHYS[i] for i in row] for row in slots]
    reference,_=rr.mask_table(REF[case][0])
    assert Counter(sum(slots,[]))==Counter(sum(reference['steps_slots'],[]))
    assert spec['schedule']==reference['schedule'] and spec['depths']==list(map(len,slots))==plan['calls'][case]
    assert spec['masks']==[[''.join(str(i-j+1) for i in row if j<=i<j+6) for j in (3,9,15,21)] for row in slots]
    assert spec['steps_slots']==slots and spec['N']==n and spec['d']==1/n
    assert spec['action_blocks']==sum(map(len,slots))==reference['action_blocks']
    trace=dict(Kv=4,N=n,d=1/n,H=8,E=8,batch=4,video_depth=30,action_blocks=spec['action_blocks'],
               video_prefills=1,velocity_calls=n,video_order=PHYS,action_order=order,steps_slots=slots)
    return spec,trace

def cert(case,g,anchor):
    file=CHECK/f'path_gpu{g}_{case}.json'
    cross=CHECK/f'gpu{g}.json'
    gate=read(cross)
    physical=rr.P['topology'][g]
    rr.check_fields(gate,status='PASS',device=physical,signature=rr.HIST_SPEC)
    assert gate['source_sha256']==rr.cross_gate(g)
    assert digest(file)==file.with_suffix('.sha256').read_text().split()[0]
    obj=read(file)
    rr.check_fields(obj,status='PASS',case=case,gpu=g,model=rr.WEIGHT,stats=rr.PROOF['stats_sha256'],
                    noise=rr.HIST_SPEC['noise_sha256'],plans=digest(PL/'paths.json'),samples=digest(CHECK/f'trace_{case}.npz'))
    assert obj['device']['visible']==physical['uuid']
    assert all(digest(p)==sig for p,sig in obj['code'].items())
    assert obj['fixture']==digest(rr.F/'checks/four_suites.pt')
    assert obj['traces']==anchor['traces'] and obj['samples']==anchor['samples']
    assert set(obj['traces'])==set('1234')
    for x in obj['traces'].values():
        t=x[case]
        assert t['prefills']==1 and t['video_attn']==t['video_ffn']==PHYS
        if case=='BS5-90': assert t['steps'][:2]==x['P90-B']['steps'][:2]
        for step,expected in zip(t['steps'],SLOTS[case],strict=True):
            assert step['slot']==step['read_k']==step['read_v']==expected
            assert step['physical']==step['attn']==step['ffn']==[PHYS[i] for i in expected]
            assert step['round']==[ROUNDS[i] for i in expected]
    return dict(cross_sha256=digest(cross),path_check_file=file.name,path_check_sha256=digest(file))

def inspect_wave(file,spec,trace,w,stage,certs,anchor):
    obj=read(file)
    rows=obj['rows']
    assert canonical(rows)==obj['sha256'] and len(rows)==4
    ex=obj['execution']
    phys=ex['physical']
    g=phys['gpu']
    assert rr.P['topology'][g]==phys
    if g not in certs: certs[g]=cert(spec['case'],g,anchor)
    wave=rr.P['waves'][w]
    top=rr.P['topology'][wave['worker']]
    rr.check_fields(ex,signature=spec,stage=stage,topology=top,**certs[g])
    assert len(set(ex['clients']))==4
    summary=[]
    for row,item in zip(rows,wave['slots'],strict=True):
        rr.check_fields(row,**item,**top,wave=w,physical=phys)
        summary.append(rr.extract(row,spec['case'],spec,trace))
    batches=[]
    barrier=[]
    for j in range(max(r['requests'] for r in rows)):
        active=[r for r in rows if j<r['requests']]
        ids=[r['slot'] for r in active]
        assert all(r['active_slots'][j]==ids for r in active)
        for k in ('batch_ms','service_start_ns','service_end_ns'):
            assert len({r[k][j] for r in active})==1
        batches.append(active[0]['batch_ms'][j])
        arrival=[r['request_start_ns'][j] for r in active]
        barrier.extend((max(arrival)-e)/1.e6 for e in arrival)
    return obj,summary,batches,barrier

def repeats(case,spec,trace,certs,anchor):
    mark=read(CHECK/f'repeat_{case}.json')
    rr.check_fields(mark,status='PASS',spec=spec,excluded=64,differences=0)
    sets=[set(),set()]
    signatures={}
    for ix,stage in enumerate(('repeatA','repeatB')):
        suites=set()
        folder=CHECK/f'repeat/{case}/{stage}'
        assert {p.name for p in folder.glob('wave_*.json')}=={f'wave_{w:03d}.json' for w in rr.P['repeat']}
        for w,receipt in zip(rr.P['repeat'],mark['waves'],strict=True):
            path=CHECK/f'repeat/{case}/{stage}/wave_{w:03d}.json'
            obj,_,_,_=inspect_wave(path,spec,trace,w,stage,certs,anchor)
            sig=rr.sigrows(obj['rows'])
            assert receipt['wave']==w and digest(path)==receipt['files'][ix]
            assert signatures.setdefault(w,sig)==sig==receipt['sha256']
            ex=obj['execution']
            sets[ix].update([ex['worker_pid'],*ex['clients']])
            suites.update(r['suite'] for r in obj['rows'])
        assert suites==set(rr.SUITES)
    assert not sets[0].intersection(sets[1]) and len(signatures)==8
    return signatures

def audit(job):
    case,verify=job
    spec,trace=spec_for(case)
    root=ROOT/'recordings'/case
    folder=RES/case
    run=read(folder/'run.json')
    rr.check_fields(run,**spec,episodes=2000,waves=500,episodes_sha256=digest(folder/'episodes.jsonl'))
    paths={f'wave_{w:03d}.json' for w in range(500)}
    assert {p.name for p in root.glob('wave_*.json')}==paths
    hashes={k:digest(root/k) for k in sorted(paths)}
    anchor=read(CHECK/'actual_trace.json')[case]
    certs={}
    gates=repeats(case,spec,trace,certs,anchor)
    src=dict(spec=digest(folder/'spec.json'),run=digest(folder/'run.json'),episodes=run['episodes_sha256'],
             waves=canonical(hashes),repeat=digest(CHECK/f'repeat_{case}.json'),anchor=canonical(anchor),
             code=digest(__file__),history=digest(h.__file__))
    cache=CHECK/f'stats_c_{case}.json'
    stamp=CHECK/f'stats_audit_{case}.json'
    if not verify and cache.exists() and stamp.exists():
        proof=read(stamp)
        if proof['sources']==src and proof['cache']==digest(cache):
            for g,v in proof['certificates'].items(): assert cert(case,int(g),anchor)==v
            return read(cache)
    rows=[]
    devices=[]
    keys={}
    times=defaultdict(list)
    for w in range(500):
        path=root/f'wave_{w:03d}.json'
        obj,items,batches,waits=inspect_wave(path,spec,trace,w,'formal',certs,anchor)
        if w in gates: assert rr.sigrows(obj['rows'])==gates[w]
        for item,row in zip(items,obj['rows'],strict=True):
            ident=rr.identity(item)
            assert ident not in keys
            keys[ident]=canonical(row)
            rows.append(h.enrich(item,row,path,hashes[path.name]))
            times['request'].extend(row['request_ms'])
            times['queue_ipc'].extend(x-y for x,y in zip(row['request_ms'],row['batch_ms'],strict=True))
        times['batch'].extend(batches)
        times['barrier_wait'].extend(waits)
        ex=obj['execution']
        a,b=obj['start_unix_ns'],obj['end_unix_ns']
        assert a<b and math.isclose(obj['wave_s'],(b-a)*1.e-9,abs_tol=1e-9)
        req=sum(r['requests'] for r in items)
        devices.append(dict(case=case,wave=w,logical_gpu=ex['topology']['gpu'],**ex['physical'],
               worker_pid=ex['worker_pid'],attempt=ex['attempt'],start_unix_ns=a,end_unix_ns=b,wave_s=obj['wave_s'],
               batches=len(batches),requests=req,padding_slots=len(batches)*4-req,
               peak_GiB=obj['peak_GiB'],reserved_GiB=obj['reserved_GiB'],free_end_MiB=obj['memory_free_MiB'],
               admitted_free_MiB=ex['before']['available_mib'],sha256=hashes[path.name]))
    rows=h.sorted_rows(rows)
    with (folder/'episodes.jsonl').open('rb') as fp:
        for line in fp:
            row=json.loads(line)
            assert keys.pop(rr.identity(row))==canonical(row)
    assert not keys and len(rows)==2000
    assert sum(r['requests'] for r in rows)==len(times['request'])==len(times['barrier_wait'])==len(times['queue_ipc'])
    moments={}
    for label,samples in times.items(): moments.update(rs.moments(samples,label))
    payload=dict(case=case,rows=rows,devices=devices,moments=moments)
    save(cache,payload)
    save(stamp,dict(status='PASS',case=case,sources=src,certificates=certs,cache=digest(cache),
                    waves=500,episodes=2000,keys=2000,tasks=40,suites=4,excluded=64,repeat_waves=rr.P['repeat']))
    return payload

def summary(data,tables):
    rows,devices,case=data['rows'],data['devices'],data['case']
    timing=rs.eval_times(rows)
    verify_clock(timing,rows)
    src=f'R14C/{case}'
    counts={}
    for name,ids in rs.SCOPES.items():
        q=[r for i in ids for r in rows[50*i:50*i+50]]
        rec=rs.eval_times(q)
        verify_clock(rec,q)
        if len(ids)==1:
            suite,task=rr.TASKS[ids[0]]
            assert [rr.identity(r) for r in q]==[(suite,task,i) for i in range(50)]
            tables['per_task_time'].append(dict(case=case,suite=suite,task_id=task,
                language=rr.LANG[suite,task],task_name=rr.LANG[suite,task],source=src,**rec))
        else:
            tables['scope_times'].append(dict(case=case,scope=name,source=src,**rec))
            if name!='all':counts[name]=rec['success']
    spans=defaultdict(list)
    for d in devices: spans[d['uuid']].append((d['start_unix_ns'],d['end_unix_ns']))
    windows=sum(spans.values(),[])
    net=seconds(windows)
    wall=(max(b for a,b in windows)-min(a for a,b in windows))*1.e-9
    busy=sum(seconds(v) for v in spans.values())
    for uuid,intervals in sorted(spans.items()):
        subset=[w for w in devices if w['uuid']==uuid]
        tables['gpu_time'].append(dict(case=case,uuid=uuid,waves=len(subset),gpu_active_s=seconds(intervals),
              workers_s=sum(w['wave_s'] for w in subset),peak_GiB=max(w['peak_GiB'] for w in subset),
              peak_reserved_GiB=max(w['reserved_GiB'] for w in subset)))
    batch=sum(x['batches'] for x in devices)
    req=timing['requests']
    run=read(RES/case/'run.json')
    assert sum(x['requests'] for x in devices)==req<=batch*4
    assert math.isclose(timing['request_mean_ms'],data['moments']['request_mean_ms'],rel_tol=1e-10)
    record=dict(case=case,route=case,source=src,model='F5',N=len(SLOTS[case]),calls='+'.join(map(str,map(len,SLOTS[case]))),
        action_blocks=run['action_blocks'],**timing,**counts,batches=batch,padding_slots=batch*4-req,
        padding_fraction=1-req/(batch*4),gpu_count=len(spans),gpu_active_s=busy,activity_fraction=busy/wall/len(spans),
        active_workers_s=sum(w['wave_s'] for w in devices),net_execution_s=net,full_elapsed_s=wall,interruptions_s=wall-net,
        wait_s=run.get('wait_s','NA'),manager_net_s=run.get('net_execution_s','NA'),manager_full_s=run.get('full_elapsed_s','NA'),
        episodes_per_hour=7200000/net,full_episodes_per_hour=7200000/wall,
        peak_GiB=max(x['peak_GiB'] for x in devices),peak_reserved_GiB=max(x['reserved_GiB'] for x in devices),
        wave_mean_s=rs.mean([w['wave_s'] for w in devices]),wave_p95_s=float(np.percentile([w['wave_s'] for w in devices],95)))
    record.update(data['moments'])
    verify_exposure(record,devices)
    assert record['success']==sum(counts[x] for x in rs.LABELS)
    tables['summary'].append(record)
    tables['wave_devices'].extend(devices)
    tables['index'].extend(rows)

def pair(groups,tables):
    active=[(a,b) for a,b in PAIRS if a in groups and b in groups]
    if not active:return {}
    keys=None
    fingerprints={}
    for case,rows in groups.items():
        assert len(rows)==len({rs.unit(r) for r in rows})==2000
        fp=[h.fingerprint(r) for r in rows]
        if keys is None:keys=fp
        assert keys==fp
        for row in rows:
            if case=='F150':continue
            record=(row['input0_sha256'],row['proprio0_sha256'])
            assert 'NA' not in record and fingerprints.setdefault(rs.unit(row),record)==record
    # Reuse the accepted R14B paired bootstrap with a process-local pair list.
    cfg=rs.CFG
    try:
        rs.CFG=dict(cfg,contrasts_ordered=active)
        rs.contrasts(groups,tables)
    finally:
        rs.CFG=cfg
    for row in tables['paired']: row['role']='exploratory'
    verify_pairs(groups,tables,active)
    return dict(keys=2000,fingerprint_sha256=canonical(keys),contrasts=active,role='exploratory',
                direct_input_hashes=[k for k in groups if k!='F150'],stable_state_RGB_only=['F150'],
                key=['suite','task_id','episode','initial_state_sha256'],
                verified=['wave','slot','first_frame_sha256','noise_sha256','protocol_sha256','topology_sha256','model_sha256','env_seed'])

def verify_pairs(groups,tables,active):
    # Independent cross-check from terminal statuses and within-task bootstrap multiplicities.
    draws=BOOT['draws']
    rng=np.random.default_rng(BOOT['seed'])
    stream={c:np.empty((40,draws),dtype=np.int16) for c in groups}
    for task in range(40):
        counts=np.bincount((rng.integers(0,50,(draws,50))+50*np.arange(draws)[:,None]).ravel(),
                           minlength=draws*50).reshape(draws,50).astype(np.int16)
        for case,data in groups.items():
            binary=np.array([r['terminal']=='success' for r in data[50*task:50*task+50]],dtype=np.int16)
            stream[case][task]=counts@binary
    assert len(tables['paired'])==len(tables['paired_time'])==len(active)*len(rs.SCOPES)
    for row,t in zip(tables['paired'],tables['paired_time'],strict=True):
        a,b,scope=row['left'],row['right'],row['scope']
        assert (a,b) in active and (a,b,scope)==(t['left'],t['right'],t['scope'])
        ids=rs.SCOPES[scope]
        sample=[(groups[a][j],groups[b][j]) for i in ids for j in range(50*i,50*i+50)]
        n=len(sample)
        wins=Counter((x['terminal']=='success',y['terminal']=='success') for x,y in sample)
        w,l=wins[1,0],wins[0,1]
        shared=[(x,y) for x,y in sample if x['success'] and y['success']]
        tail=sum(math.comb(w+l,i) for i in range(min(w,l)+1))
        p=min(1.,2*tail/(1<<(w+l)))
        boot=(stream[a][ids]-stream[b][ids]).sum(axis=0)
        compare(row,n=n,W=w,L=l,common_success=len(shared),common_failure=wins[0,0],net=w-l,delta_pp=(w-l)*100/n,
            mcnemar_p=p,ci_low_pp=float(quantile(boot,.025))*100/n,ci_high_pp=float(quantile(boot,.975))*100/n,
            left_success=len(shared)+w,right_success=len(shared)+l,role='exploratory')
        assert len(shared)==t['common_success']
        for prefix,pairs in [('common',shared),('all',sample)]:
            for metric in ('episode','planning','requests','steps'):
                unit='' if metric in ('requests','steps') else '_s'
                key=metric+unit
                values=[x[key]-y[key] for x,y in pairs]
                diff=rs.mean(values)
                dest=f'{prefix}_{metric}_delta{unit}'
                if metric=='steps': t[dest]=diff
                else: compare(t,**{dest:diff})
                t[f'{prefix}_{metric}_p50_delta{unit}']=float(np.median(values)) if values else 'NA'

def build(verify=False):
    refs=h.load(verify)
    cases=[c for c in CASES if (RES/c/'run.json').exists()]
    if not cases:
        print('No complete case. Verified only historical inputs.',flush=True)
        return
    tables={name:[] for name in ('summary','per_task_time','index','wave_devices','scope_times','gpu_time','paired','paired_time')}
    with ProcessPoolExecutor(max_workers=len(cases)) as pool:
        groups=dict(zip(cases,pool.map(audit,[(c,verify) for c in cases]),strict=True))
    for d in groups.values():summary(d,tables)
    paired=pair({**refs,**{c:v['rows'] for c,v in groups.items()}},tables)
    assert len(tables['per_task_time'])==40*len(cases)
    assert len(tables['index'])==2000*len(cases)
    assert len(tables['wave_devices'])==500*len(cases)
    files={k:rs.table(RES/f'{k}.csv',v,[]) for k,v in tables.items()}
    result=dict(status='PASS',complete=len(cases)==2,cases=cases,episodes=len(tables['index']),waves=len(tables['wave_devices']),
         per_task_rows=len(tables['per_task_time']),cases_pending=[c for c in CASES if c not in cases],
         code_sha256=digest(__file__),baseline_sha256=digest(h.HIST),bootstrap=BOOT,paired=paired,tables=files,
         raw_checks={c:digest(CHECK/f'stats_audit_{c}.json') for c in cases})
    save(CHECK/'stats.json',result)
    print('PASS',cases,result['episodes'],result['per_task_rows'],'task rows',flush=True)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true',help='Rebuild R14B and new complete cases from raw waves and episode logs')
    args=parser.parse_args()
    with (CHECK/'stats_c.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        build(args.verify)

if __name__=='__main__': main()
