"""Second analysis implementation. Reads wave commits and raw episodes, never imports statsf."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from datetime import datetime

import numpy as np
from common import (OUT, R05, R08, BASE, BASE_SHA, COMMIT, OFFICIAL_STATS_SHA, STATS, SUITES,
                    canonical, digest, read, save)

LABELS = ('Spatial', 'Object', 'Goal', 'Long')
HISTORY = ('F3_42','C3_42','C3_43','F3_43')
NEW = ('F5_42','C5_42','C5_43','F5_43')
CASES = HISTORY+NEW
MODELS = ('C3','F3','C5','F5')
COMPARISONS = ('F5-F3','F5-C5','C5-C3','F5-C3','F3-C3')
R10 = R08.parent/'R10'
TIMING = {'request_ms','batch_ms','wall_s','episode_s','planning_s','request_start_ns','request_end_ns','start_ns','end_ns'}
BLOCKS = [0,1,2]+list(range(3,9))*4+[9,10,11]
TRACE = dict(Kv=4,Ka=4,N=5,d=0.2,H=8,E=8,batch=4,video_depth=30,action_blocks=150,
             video_rounds=4,action_rounds=20,video_prefills=1,velocity_calls=5,video_order=BLOCKS,action_order=[BLOCKS]*5)
ABBA = [['F3','C3','C3','F3'],['F5','C5','C5','F5']]
R09 = R08.parent/'R09'
LIMIT = dict(zip(SUITES, (400,400,400,700)))
EXPECTED = set(itertools.product(SUITES, range(10), range(50)))
NOISE = {42:'4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394',
         43:'cee784ceb7e153922a4145a0514cc6b4165dfe3901b7265d77b973509cee1b65'}


def ident(r):
    return r['suite'],r['task_id'],r['episode']


def check_fields(row, **required):
    for name, value in required.items():
        assert row[name] == value, (name, row[name], value)


def check_plan(plan):
    p = plan['protocol']
    check_fields(plan, protocol_sha256=canonical(p), topology_sha256=canonical(p['topology']))
    check_fields(p, H=8, E=8, K=4, N=5, d=0.2, batch=4, env_seed=42, gpu_graph=False,
                 visual=30,action=150,action_dim=7,trials=50,
                 amp='bf16', weights='fp32', mujoco_offsamples=0, horizon_limits=LIMIT, settling=30,
                 commit=COMMIT, normalization='min/max', stats=OFFICIAL_STATS_SHA)
    physical = read(R05/'raw/devices.json')
    topology = {}
    for item in p['topology']:
        g = item['gpu']
        assert g not in topology
        ref = physical[str(g)]
        check_fields(item, uuid=ref['visible'], egl=ref['egl'], pci=ref['pci'])
        topology[g] = item
    assert {v['worker'] for v in topology.values()} == set(topology) == set(range(8))
    assert len(p['repeat'])==len(set(p['repeat']))==8
    assert len(p['waves']) == 500
    positions = {}
    for index, w in enumerate(p['waves']):
        assert w['wave'] == index and w['worker'] == topology[w['gpu']]['worker']
        assert sorted(r['slot'] for r in w['slots']) == [0,1,2,3]
        for r in w['slots']:
            k = ident(r)
            assert k not in positions
            positions[k] = dict(wave=index, slot=r['slot'], gpu=w['gpu'], worker=w['worker'],
                                uuid=topology[w['gpu']]['uuid'], egl=topology[w['gpu']]['egl'],
                                pci=topology[w['gpu']]['pci'])
    assert positions.keys() == EXPECTED
    assert {v['gpu'] for v in positions.values()} == set(topology)
    return positions


def order_statistic(sorted_values, q):
    f = (len(sorted_values)-1) * q
    j = int(f)
    if j == len(sorted_values)-1:
        return sorted_values[j]
    return sorted_values[j]+(f-j)*(sorted_values[j+1]-sorted_values[j])


def moments(prefix, sequence):
    sequence = sorted(sequence)
    assert len(sequence)>0 and all(math.isfinite(n) and n>=0 for n in sequence)
    return {prefix+'_mean_ms': math.fsum(sequence)/len(sequence),
            prefix+'_p50_ms': order_statistic(sequence,.50),
            prefix+'_p95_ms': order_statistic(sequence,.95)}


def movement(actions):
    x = actions[:100].tolist()
    assert len(x)>=9
    points = {'boundary_mse':[], 'inside_mse':[]}
    flips = 0
    for step in range(1,len(x)):
        flips += int(x[step-1][6]!=x[step][6])
        values = points['inside_mse' if step%8 else 'boundary_mse']
        values.extend((x[step][j]-x[step-1][j])**2 for j in range(6))
    return dict(observed=len(x), switches=flips, **{k:math.fsum(v)/len(v) for k,v in points.items()})


def fixed_row(row):
    # Only the added transport metadata and measurement fields can differ.
    return canonical({k:v for k,v in row.items() if k not in TIMING|{'physical','call_trace'}})


def check_device(physical, devices):
    g=physical['gpu']
    assert type(g)==int and 0<=g<8
    key=physical['worker']
    if type(key)==int:
        assert key==g
    else:
        assert isinstance(key,str) and re.fullmatch(f'{g}[.][1-9][0-9]*',key)
    assert physical==dict(devices[g],worker=key) and type(physical['egl'])==int
    hw=read(R05/'raw/devices.json')[str(g)]
    check_fields(physical,uuid=hw['visible'],egl=hw['egl'],pci=hw['pci'])
    return str(key)


def dynamic_plan(root):
    path=root/'plans/dynamic.json'
    d=read(path)
    expected={name:digest(root/name) for name in ('src/dynproto.py','src/dynworker.py')}
    pl=read(root/'plans/waves.json')
    check_fields(d,code=expected,dynamic_sha256=canonical(expected),
                 instruction=digest(root/'plans/dynamic_request.md'),transfer_wave_ids=[0,62],
                 protocol_sha256=pl['protocol_sha256'],logical_topology=pl['topology_sha256'],
                 adapter_sha256=read(root/'plans/evalf.json')['adapter_sha256'])
    for f,h in d['prior_files'].items():
        assert f.startswith('checks/repeat/') and digest(root/f)==h
    return d


def layout(entry):
    run=entry['execution']
    assert len(entry['rows'])==4 and sorted(r['slot'] for r in entry['rows'])==[0,1,2,3]
    for r in entry['rows']:
        check_fields(r,**run['topology'])
        assert ('physical' in run)==('physical' in r)
        if 'physical' in run:
            assert r['physical']==run['physical']
    return run.get('physical',run['topology'])


def check_worker(root, case, stage, execution, wave, cache, historical=False):
    source=R09 if historical else root
    key=case[0]+'_'+case.split('_')[1] if historical else case
    attempt=str(execution['attempt'])
    assert attempt.isdigit()
    log=f'logs/eval/{key}/{stage}/{attempt}/execution.json'
    if source/log not in cache:
        cache[source/log]=read(source/log)
    receipt=cache[source/log]
    if not historical:
        assert receipt['adapter_sha256']==cache['adapter_sha256']
    check_fields(receipt,case=key,stage=stage,attempt=attempt)
    if 'logical' not in cache:
        cache['logical']=read(root/'plans/waves.json')['protocol']
    protocol=cache['logical']
    assignment=protocol['waves'][wave]
    logical=protocol['topology'][assignment['worker']]
    assert logical['gpu']==assignment['gpu'] and logical==execution['topology']
    is_dynamic='physical' in execution
    assert is_dynamic==('dynamic_sha256' in execution)==('dynamic_sha256' in receipt)
    if is_dynamic:
        assert not historical
        if 'dynamic' not in cache:
            cache['dynamic']=dynamic_plan(root)
        signature=cache['dynamic']['dynamic_sha256']
        assert receipt['dynamic_sha256']==execution['dynamic_sha256']==signature
        physical=execution['physical']
        device=check_device(physical,protocol['topology'])
    else:
        assert stage!='transfer'
        device=str(logical['gpu'])
    job=receipt['processes'][device]
    assert job['pid']==execution['worker_pid'] and receipt['planned'][device].count(wave)==1
    cmd='src/worker09.py' if historical else ('src/dynworker.py' if is_dynamic else 'src/workerf.py')
    expected=[cache['executable'],cmd,key,stage,attempt,str(receipt['manager'])]
    if is_dynamic:
        assert job['gpu']==physical['gpu']
        actual=job['cmd']
        assert len(actual) in (7,8) and actual[6].isdigit()
        expected.append(actual[6])
        if len(actual)==8:
            expected.append(device)
        else:
            assert device==str(physical['gpu'])
        if stage!='transfer':
            g=physical['gpu']
            gate_hash,when=check_transfer(root,g,cache)
            assert receipt['transfer_sha256'][device]==gate_hash
            assert when<=datetime.fromisoformat(execution['started'])
        else:
            assert case=='F3_42' and wave in (0,62) and device==str(physical['gpu'])
    assert job['cmd']==expected,(job['cmd'],expected)
    return log


def check_transfer(root,g,cache):
    """Independently compare two waves on the accepted device with the original physical A runs."""
    marker=('transfer',g)
    if marker in cache:
        return cache[marker]
    checks=root/'checks'
    proof=checks/f'transfer_gpu{g}.json'
    gate=read(proof)
    if 'dynamic' not in cache:
        cache['dynamic']=dynamic_plan(root)
    meta=read(root/'results/F3_42/spec.json')
    check_fields(gate,status='PASS',gpu=g,waves=[0,62],dynamic_sha256=cache['dynamic']['dynamic_sha256'],
                 protocol_sha256=meta['protocol_sha256'],topology_sha256=meta['topology_sha256'])
    check_fields(meta,case='F3_42',model='F3',noise_seed=42,env_seed=42,
                 model_sha256=read(root/'plans/evalf.json')['F3_sha256'],noise_sha256=NOISE[42])
    def immutable(row):
        return {k:v for k,v in row.items() if k not in TIMING|{'physical'}}
    when=datetime.fromisoformat(gate['utc'])
    for w in (0,62):
        src=checks/f'repeat/F3_42/repeatA/wave_{w:03d}.json'
        dst=checks/f'transfer/F3_42/gpu{g}/wave_{w:03d}.json'
        assert gate['files'][str(w)]==digest(dst) and gate['history'][str(w)]==digest(src)
        a,b=read(src),read(dst)
        for wave in (a,b):
            assert wave['sha256']==canonical(wave['rows']) and wave['execution']['signature']==meta
            layout(wave)
            for r in wave['rows']:
                check_fields(r,**meta,wave=w)
                check_timing(r,False)
        assert 'physical' not in a['execution']
        assert canonical(list(map(immutable,a['rows'])))==canonical(list(map(immutable,b['rows'])))
        e=b['execution']
        assert e['physical']['gpu']==g and datetime.fromisoformat(b['end'])<=when
        log=check_worker(root,'F3_42','transfer',e,w,cache)
        check_dispatch(root/log,b['rows'],e['worker_pid'],False,cache)
    cache[marker]=(digest(proof),when)
    return cache[marker]


def check_repeat(root,case,schedule,spec,repeat,cache):
    old = None
    summary=read(root/f'checks/repeat_{case}.json')
    check_fields(summary,status='PASS',spec=spec,differences=0,excluded_from_formal=64,padding_gpus=list(range(8)))
    assert [v['wave'] for v in summary['waves']]==repeat
    restart=read(root/f'checks/restart_{case}.json')
    check_fields(restart,status='PASS',case=case,stage='repeatA',overwritten=0,recovered=4,new=4,
                 full_repeats=2,excluded_from_formal=64,protocol_sha256=spec['protocol_sha256'],
                 repeat_sha256=digest(root/f'checks/repeat_{case}.json'))
    receipts=restart['preserved']+restart['resumed']
    assert len(restart['preserved'])==4 and [v['wave'] for v in receipts]==repeat
    for name in ('worker','manager','attempt'):
        assert {v[name] for v in receipts[:4]}.isdisjoint({v[name] for v in receipts[4:]})
    for stage in ('repeatA','repeatB'):
        data = {}
        procs = {}
        padded = set()
        for pos,i in enumerate(repeat):
            path=root/f'checks/repeat/{case}/{stage}/wave_{i:03d}.json'
            wave = read(path)
            assert len(wave['rows'])==4 and wave['sha256']==canonical(wave['rows'])
            actual=layout(wave)
            run = wave['execution']
            assert len(set(run['clients']))==4
            log=check_worker(root,case,stage,run,i,cache)
            check_dispatch(root/log, wave['rows'],run['worker_pid'],False,cache)
            item=summary['waves'][pos]
            j=int(stage=='repeatB')
            assert item['files'][j]==digest(path) and item['workers'][j]==run['worker_pid'] and item['attempts'][j]==run['attempt']
            assert item['gpu']==run['topology']['gpu']
            assert item['sha256']==canonical([{k:v for k,v in r.items() if k not in TIMING|{'physical'}} for r in wave['rows']])
            if not j:
                check_fields(receipts[pos],attempt=run['attempt'],worker=run['worker_pid'],manager=cache[root/log]['manager'],sha256=digest(path))
            assert sum(r['slot'] for r in wave['rows'])==6
            procs[i] = run
            assert wave['execution']['signature']==spec
            for r in wave['rows']:
                k = ident(r)
                check_fields(r,**schedule[k],**spec)
                assert k not in data and r['wave']==i
                check_timing(r,False)
                data[k] = fixed_row(r)
                if any(len(items)<4 for items in r['active_slots']): padded.add(r['gpu'])
        assert {k[0] for k in data}==set(SUITES) and padded=={s['gpu'] for s in schedule.values()}
        assert padded and data
        if old is not None:
            assert old==data
            for i,e in procs.items():
                assert e['worker_pid']!=old_pids[i]['worker_pid'] and e['attempt']!=old_pids[i]['attempt']
                assert set(e['clients']).isdisjoint(old_pids[i]['clients'])
        old,old_pids = data,procs
    return old


def check_case(root, case, agreement, schedule, signatures, b1, pending_b1):
    print('Verifying all commands and wave commits', case, flush=True)
    directory = root/'results'/case
    model, seed = case.split('_')
    run = read(directory/'run.json')
    check_fields(run, **signatures)
    repeat = read(root/'checks'/f'repeat_{case}.json')
    spec = dict(case=case, model=model, noise_seed=int(seed), env_seed=42, **signatures)
    assert repeat['status']=='PASS' and repeat['spec']==spec==read(directory/'spec.json')
    check_fields(run, **spec, episodes=2000,waves=500,episodes_sha256=digest(directory/'episodes.jsonl'))
    assert type(run['reused']) is bool and (not run['reused'] or model.endswith('3'))
    prior = run['reused']
    owner = R09 if prior else root
    original_case = f'{model[0]}_{seed}' if prior else case
    attempts = [read(owner/x) for x in run['attempts']]
    assert attempts and len(run['attempts'])==len(set(run['attempts']))
    assert all(at['case']==original_case and at['stage']=='formal' for at in attempts)
    if model.endswith('3'):
        reuse_file=root/f'checks/reuse_{case}.json'
        candidate_file=root/f'checks/candidate_{case}.json'
        reuse=read(reuse_file)
        check_fields(reuse,case=case,source_case=model[0]+'_'+seed,spec=spec,reused=prior,candidate_sha256=digest(candidate_file),
                     repeat_sha256=digest(root/f'checks/repeat_{case}.json'))
        assert bool(reuse['diagnostics'])!=prior
    if prior:
        original = R09/f'results/{original_case}'
        check_fields(reuse,compared_to_history=32)
        assert run['reuse_evidence_sha256']==digest(reuse_file)
        check_fields(read(candidate_file),status='PASS',source_case=original_case,episode_count=2000,
                     episode_sha256=run['episodes_sha256_source'],run_sha256=digest(original/'run.json'))
        base_run = read(original/'run.json')
        verify = read(R09/'checks/final_validation.json')
        assert verify['status'] in ('PASS','PENDING_B1')
        assert run['source_case']==original_case
        assert run['episodes_sha256_source']==verify['episodes_sha256'][original_case]==base_run['episodes_sha256']==digest(original/'episodes.jsonl')
        check_fields(base_run, case=original_case, model=model[0], env_seed=42, noise_seed=int(seed), **signatures)
        for name in ('wall_s','full_elapsed_s','peak_GiB','episodes_per_hour','episodes','waves','attempts'):
            assert base_run[name]==run[name]
        with (original/'episodes.jsonl').open() as f:
            prior_rows={}
            for line in f:
                row=json.loads(line)
                assert row['case']==original_case and row['model']==model[0]
                k=ident(row)
                assert k not in prior_rows
                row.update(case=case,model=model)
                prior_rows[k]=canonical(row)
        assert set(prior_rows)==EXPECTED
    assert run['full_elapsed_s']>0 and math.isfinite(run['full_elapsed_s'])
    assert math.isclose(run['wall_s'],math.fsum(a['elapsed'] for a in attempts),rel_tol=1e-12)
    assert math.isclose(run['episodes_per_hour'],7200000/run['wall_s'],rel_tol=1e-12)
    protocol=read(root/'plans/waves.json')['protocol']
    cache=dict(executable=protocol['version']['executable'],adapter_sha256=read(root/'plans/evalf.json')['adapter_sha256'])
    repeated = check_repeat(root,case,schedule,spec,protocol['repeat'],cache)
    waves = root/'recordings'/case
    assert set(waves.glob('wave_*.json')) == {waves/f'wave_{i:03d}.json' for i in range(500)}
    committed = {}
    placements = {}
    peaks=[]
    for i in range(500):
        commit = read(waves/f'wave_{i:03d}.json')
        assert len(commit['rows'])==4 and commit['sha256']==canonical(commit['rows'])
        assert commit['execution']['signature']==spec
        actual=layout(commit)
        assert not prior or 'physical' not in commit['execution']
        placements[i]=(actual,'dynamic' if 'physical' in commit['execution'] else 'fixed')
        log=check_worker(root,case,'formal',commit['execution'],i,cache,prior)
        assert log in run['attempts']
        check_dispatch(owner/log,commit['rows'],commit['execution']['worker_pid'],prior,cache)
        peaks.append(commit['peak_GiB'])
        assert sorted(r['slot'] for r in commit['rows'])==[0,1,2,3]
        for r in commit['rows']:
            k = ident(r)
            top=commit['execution']['topology']
            assert all(v==r[k0] for k0,v in top.items())
            for j,active in enumerate(r['active_slots']):
                assert active==sorted(q['slot'] for q in commit['rows'] if q['requests']>j)
            assert r['wave']==i and k not in committed
            if k in repeated: assert fixed_row(r)==repeated[k]
            committed[k] = canonical(r)
    assert set(committed)==EXPECTED and max(peaks)==run['peak_GiB']
    if prior: assert committed==prior_rows, (case,'source episode mismatch')
    batch, request, rows, diagnostics = {}, [], {}, {}
    wave_depth = defaultdict(int)
    with (directory/'episodes.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            k = ident(r)
            assert k not in rows and committed[k]==canonical(r), (case,k)
            check_fields(r, case=case, model=model, noise_seed=int(seed), env_seed=42, **signatures, **schedule[k])
            assert all(type(v) is int for v in (r['steps'],r['requests'],r['wave'],r['slot'],k[1],k[2]))
            assert math.isfinite(r['wall_s']) and r['wall_s']>0
            n = r['steps']
            req = r['requests']
            assert 0<n<=LIMIT[k[0]] and req==(n+7)//8
            assert type(r['success']) is bool
            assert r['terminal']==('success' if r['success'] else 'timeout')
            assert r['success'] or n==LIMIT[k[0]]
            assert all(len(r[name])==req for name in ('batch_ms','request_ms','rgb_sha256','plans','plan_sha256','raw_plan_sha256','active_slots'))
            assert all(re.fullmatch(r'[a-f0-9]{64}',h) for h in r['rgb_sha256']+r['raw_plan_sha256'])
            assert r['rgb_sha256'][0]==r['first_frame_sha256']
            state = np.asarray(r['initial_state'], dtype='<f8')
            assert state.ndim==1 and state.size>0 and np.isfinite(state).all()
            assert hashlib.sha256(state.tobytes()).hexdigest()==r['initial_state_sha256']
            fp = state.tobytes(),r['first_frame_sha256']
            assert agreement.setdefault(k,fp)==fp, (case,k,'state or first frame differs')
            commands = np.asarray(r['commands'], dtype='<f4')
            plans = np.asarray(r['plans'], dtype='<f4')
            assert commands.shape==(n,7) and plans.shape==(req,8,7) and np.isfinite(plans).all()
            assert np.isin(plans[:,:,6], [-1.,0.,1.]).all()
            assert commands.tobytes()==plans.reshape(-1,7)[:n].tobytes()
            assert hashlib.sha256(commands.tobytes()).hexdigest()==r['action_sha256']
            assert r['plan_sha256']==[hashlib.sha256(x.tobytes()).hexdigest() for x in plans]
            seconds,planned,ms,loops=check_timing(r,prior)
            request.extend(ms)
            wave_depth[r['wave']] = max(wave_depth[r['wave']], req)
            for j, elapsed in enumerate(r['batch_ms']):
                assert batch.setdefault((r['wave'],j),elapsed)==elapsed
            rows[k] = (int(r['success']), r['action_sha256'], seconds, planned, req, n, loops, *placements[r['wave']])
            if k[0]==SUITES[-1]:
                diagnostics[k] = movement(commands)
    assert set(rows)==EXPECTED, (case, sorted(EXPECTED-rows.keys()),sorted(rows.keys()-EXPECTED))
    assert len(diagnostics)==500 and len(batch)==sum(wave_depth.values()) and len(wave_depth)==500
    assert len(request)<=4*len(batch) and 0<run['peak_GiB']<81 and run['wall_s']>0
    latency = dict(case=case, reused=prior, wall_s=run['wall_s'],downtime_s=max(0.,run['full_elapsed_s']-run['wall_s']),
                   episode_mean_s='NA' if prior else math.fsum(r[2] for r in rows.values())/2000,
                   planning_mean_s=math.fsum(request)/2000000,episodes_per_hour=2000/(run['wall_s']/3600),
                   full_elapsed_s=run['full_elapsed_s'],full_episodes_per_hour=2000/(run['full_elapsed_s']/3600),
                   batches=len(batch), requests=len(request), mean_requests=len(request)/2000,
                   padding_fraction=(4*len(batch)-len(request))/(4*len(batch)), peak_GiB=run['peak_GiB'],
                   **moments('batch', batch.values()), **moments('request', request))
    latency['B1_status'] = 'PENDING' if pending_b1 else ('EXCLUSIVE' if b1['exclusive'] else 'SHARED')
    latency['B1_samples'] = 0 if pending_b1 else len(b1['models'][model]['total_ms'])
    if not pending_b1:
        got = b1['models'][model]
        assert got['model_sha256']==signatures['model_sha256'] and got['warmup']==20 and latency['B1_samples']>=100
    for part in ('total','model','preprocess','vae','vision','action','postprocess'):
        if pending_b1:
            for stat in ('mean','p50','p95'):
                latency[f'B1_{part}_{stat}_ms']='NA'
        else:
            seq = got[part+'_ms']
            assert len(seq)==latency['B1_samples']
            latency.update(moments('B1_'+part, seq))
    if not pending_b1:
        assert got['iterations']==latency['B1_samples']
        for t,p,m,h in zip(got['total_ms'],got['preprocess_ms'],got['model_ms'],got['postprocess_ms'],strict=True):
            assert math.isclose(t,p+m+h,abs_tol=.002) and min(t,p,m,h)>=0
    return rows, diagnostics, latency


def compare_table(root, name, expected_rows, key_fields):
    def indexing(r):
        return tuple(str(r[k]) for k in key_fields)
    remaining = {indexing(r):r for r in expected_rows}
    assert len(remaining)==len(expected_rows)
    with (root/'results'/(name+'.csv')).open(newline='') as f:
        data = csv.DictReader(f)
        assert sorted(data.fieldnames)==sorted(expected_rows[0])
        for row in data:
            key = indexing(row)
            assert key in remaining, (name, 'unexpected or duplicate', key)
            required = remaining.pop(key)
            assert row.keys()==required.keys()
            for field, value in required.items():
                if isinstance(value,(float,np.floating)):
                    ok = math.isclose(float(row[field]),float(value),rel_tol=2e-11,
                                      abs_tol=0 if field=='mcnemar_p' else 1e-12)
                else:
                    ok = str(value)==row[field]
                assert ok, (name,key,field,value,row[field])
    assert not remaining, (name, 'missing', list(remaining)[:10])
    return len(expected_rows)


def mcnemar(w,l):
    total = w+l
    if not total or w==l:
        return 1.0
    tail = sum(math.comb(total,k) for k in range(min(w,l)+1))
    return min(1.,float(Fraction(2*tail,1<<total)))


def check_timing(r,prior):
    n=r['requests']
    assert 0<n==len(r['request_ms'])==len(r['batch_ms'])
    assert all(t>0 and math.isfinite(t) for t in r['request_ms']+r['batch_ms'])
    if prior:
        assert set(r).isdisjoint((TIMING|{'call_trace'})-{'request_ms','batch_ms','wall_s'})
        return None,math.fsum(r['request_ms'])/1000,r['request_ms'],None
    assert type(r['start_ns'])==type(r['end_ns'])==int and 0<r['start_ns']<r['end_ns']
    assert n==len(r['request_start_ns'])==len(r['request_end_ns'])==len(r['call_trace'])
    last=r['start_ns']
    spans=[]
    loops=Counter()
    for j,(a,b,trace) in enumerate(zip(r['request_start_ns'],r['request_end_ns'],r['call_trace'],strict=True)):
        assert type(a)==type(b)==int and last<=a<b<=r['end_ns']
        last=b
        assert trace==TRACE
        loops.update(video_rounds=trace['video_order'].count(3),video_depth=len(trace['video_order']),
            velocity_calls=len(trace['action_order']),action_rounds=sum(o.count(3) for o in trace['action_order']),
            action_blocks=sum(len(o) for o in trace['action_order']))
        spans.append(b-a)
        assert math.isclose(r['request_ms'][j],(b-a)/1000000,rel_tol=1.e-12)
        assert r['request_ms'][j]+1.e-6>=r['batch_ms'][j]
    seconds=(r['end_ns']-r['start_ns'])/1000000000
    planned=sum(spans)/1000000000
    assert r['wall_s']+1e-6>=seconds>=planned>0
    assert math.isclose(seconds,r['episode_s'],rel_tol=1.e-12)
    assert math.isclose(planned,r['planning_s'],rel_tol=1.e-12)
    return seconds,planned,[t/1000000 for t in spans],loops


def check_dispatch(log,rows,pid,prior,cache):
    """Worker journal is a separate source from wave commits and client timestamps."""
    actual=rows[0].get('physical')
    worker=actual['worker'] if actual else rows[0]['gpu']
    paths=log.parent/f"gpu{worker}_events.jsonl" 
    if paths not in cache:
        by_wave=defaultdict(list)
        starts={}
        device_ok=False
        with paths.open() as events:
            for line in events:
                if not line.endswith('\n'):
                    break  # a last incomplete line from an interrupted subsequent wave cannot certify a commit
                e=json.loads(line)
                if actual:
                    check_fields(e,pid=pid,gpu=actual['gpu'])
                    if e['phase']=='check_device':
                        check_fields(e,physical=actual,protocol_sha256=rows[0]['protocol_sha256'],
                            dynamic_sha256=cache['dynamic']['dynamic_sha256'])
                        device_ok=True
                    if e['phase']=='wave_start':
                        assert device_ok and e['wave'] not in starts and e['physical']==actual
                        starts[e['wave']]=e['logical']
                if e['phase']=='dispatched':
                    assert e['pid']==pid
                    by_wave[e['wave']].append(e)
        cache[paths]=by_wave
        cache['starts',paths]=starts
    if actual:
        logical=cache['starts',paths][rows[0]['wave']]
        assert logical=={k:rows[0][k] for k in ('gpu','worker','uuid','egl','pci')}
    selected=cache[paths][rows[0]['wave']]
    assert len(selected)==max(r['requests'] for r in rows)
    for j,e in enumerate(selected):
        active=sorted((r for r in rows if r['requests']>j),key=lambda r:r['slot'])
        check_fields(e,plan=j,active=[r['slot'] for r in active],hashes=[r['plan_sha256'][j] for r in active])
        if not prior:
            check_fields(e,call_trace=TRACE,batch_ms=active[0]['batch_ms'][j])


def resampled_totals(rows):
    # A frequency matrix over initial states, jointly applied to successes and flips.
    rng=np.random.Generator(np.random.PCG64(42))
    names=list(CASES)+[m+'_flip' for m in MODELS]
    totals={}
    for task in itertools.product(SUITES,range(10)):
        keys=[(*task,j) for j in range(50)]
        data=np.array([[rows[name][k][0] for name in names] for k in keys],dtype=np.int16)
        choices=rng.integers(0,50,(10000,50),dtype=np.int64)
        f=np.bincount((choices+np.arange(10000)[:,None]*50).ravel(),minlength=500000).reshape(10000,50)
        draws=f.astype(np.int16) @ data
        totals[task]={name:draws[:,i] for i,name in enumerate(names)}
    return totals


def verify_estimate(keys,sums,rows,coefs,flips=False):
    n=len(keys)
    ts={k[:2] for k in keys}
    assert len(ts)*50==n
    net=sum(c*sum(rows[m][k][0] for k in keys) for m,c in coefs.items())
    draws=sum(c*sum(sums[t][m] for t in ts) for m,c in coefs.items())
    vals=np.sort(draws).tolist()
    out=dict(n=n,net=net,delta_pp=net*100/n,ci95_lo_pp=order_statistic(vals,.025)*100/n,ci95_hi_pp=order_statistic(vals,.975)*100/n)
    if len(coefs)==2:
        x,y=coefs
        assert coefs[x]==1 and coefs[y]==-1
        counts=Counter((rows[x][k][0],rows[y][k][0]) for k in keys)
        a,w,l,b=(counts[k] for k in [(1,1),(1,0),(0,1),(0,0)])
        assert w-l==net and a+w+l+b==n
        out.update(W=w,L=l,discordant=w+l,mcnemar_p=mcnemar(w,l))
        if flips:
            out.update(flip_X=a+w,flip_Y=a+l,both_flip=a,both_no_flip=b)
        else:
            out.update(success_X=a+w,success_Y=a+l,both_success=a,both_failure=b)
    return out


def avg(seq):
    return math.fsum(seq)/len(seq) if seq and None not in seq else 'NA'


def check_task_time(case,task,label,d,reuse):
    order=sorted(r[2] for r in d) if not reuse else []
    success=[r[2] for r in d if r[0]]
    requests=sum(r[4] for r in d)
    loops=Counter()
    if not reuse:
        for row in d:
            loops.update(row[6])
    model,seed=case.split('_')
    return dict(case=case,model=model,noise_seed=seed,reused=reuse,suite=task[0],task_id=task[1],instruction=label,
        n=len(d),successes=len(success),success_pct=100*len(success)/len(d),
        episode_mean_s=avg(order),episode_p50_s=order_statistic(order,.5) if order else 'NA',
        episode_p95_s=order_statistic(order,.95) if order else 'NA',planning_mean_s=avg([r[3] for r in d]),
        request_mean_ms=1000*math.fsum(r[3] for r in d)/requests,success_episode_mean_s=avg(success),
        success_n=len(success),steps_mean=sum(r[5] for r in d)/len(d),requests_mean=requests/len(d),
        Kv_mean='NA' if reuse else loops['video_rounds']/requests,
        Ka_mean='NA' if reuse else loops['action_rounds']/loops['velocity_calls'],
        N_mean='NA' if reuse else loops['velocity_calls']/requests,
        **{k+'_per_episode':'NA' if reuse else loops[k]/len(d) for k in
             ('velocity_calls','video_rounds','action_rounds','video_depth','action_blocks')})


def paired_clock(keys,x,y):
    both=[k for k in keys if x[k][0]==y[k][0]==1]
    result=dict(n=len(keys),both_success=len(both))
    for j,f in [(2,'episode'),(3,'planning')]:
        ax,ay=[avg([a[k][j] for k in both]) for a in (x,y)]
        result[f+'_X_mean_s']=ax
        result[f+'_Y_mean_s']=ay
        result[f+'_paired_delta_s']=ax-ay if 'NA' not in (ax,ay) else 'NA'
    return result


def derive(records,agreement,positions,labels,behavior,latency):
    tasks=list(itertools.product(SUITES,range(10)))
    groups={s:[k for k in sorted(EXPECTED) if k[0]==suite] for s,suite in zip(LABELS,SUITES,strict=True)}
    groups.update(all=sorted(EXPECTED),first_three=groups['Spatial']+groups['Object']+groups['Goal'],
                  Long_2_4_6_8=[k for k in groups['Long'] if k[1] in [2,4,6,8]])
    units={task:[(*task,j) for j in range(50)] for task in tasks}
    index={}
    placements={}
    for k in EXPECTED:
        state,frame=agreement[k]
        row=index[k]=dict(suite=k[0],task_id=k[1],episode=k[2],initial_state_sha256=hashlib.sha256(state).hexdigest(),
                  first_frame_sha256=frame,**{f:positions[k][f] for f in ['wave','worker','gpu','slot']})
        for m in CASES:
            row[m],row[m+'_action_sha256']=records[m][k][:2]
            actual,mode=records[m][k][7:9]
            row[m+'_physical_gpu']=actual['gpu']
            placement=dict(case=m,wave=positions[k]['wave'],mode=mode,migrated=actual['gpu']!=positions[k]['gpu'])
            for f in ('gpu','worker','uuid','egl','pci'):
                placement['logical_'+f]=positions[k][f]
                placement['physical_'+f]=actual[f]
            assert placements.setdefault((m,row['wave']),placement)==placement
        for m in MODELS:
            row[m+'_flip']=int(row[m+'_42']!=row[m+'_43'])
        for seed in ('42','43'):
            row['D_'+seed]=(row['F5_'+seed]-row['C5_'+seed])-(row['F3_'+seed]-row['C3_'+seed])
    for m in MODELS:
        records[m+'_flip']={k:(v[m+'_flip'],) for k,v in index.items()}
    sums=resampled_totals(records)
    summary,cell,ind,group,prior=[],[],[],[],[]
    new,inter,pair_t,trans,stability,flips=[],[],[],[],[],[]
    for case in CASES:
        model,seed=case.split('_')
        score=sum(r[0] for r in records[case].values())
        side=behavior[case]
        summary.append(dict(case=case,model=model,noise_seed=seed,reused=latency[case]['reused'],n=2000,successes=score,
                    success_pct=score/20,gap_1950=1950-score,gap_1970=1970-score,
                    **{g:sum(records[case][k][0] for k in keys) for g,keys in groups.items() if g!='all'},
                    long_short=sum(r['observed']<100 for r in side.values()),
                    **{'long_'+f:avg([r[f] for r in side.values()]) for f in ['inside_mse','boundary_mse','switches']}))
        cell.extend(dict(case=case,task_id=k[1],episode=k[2],**v) for k,v in side.items())
        for t,keys in units.items():
            item=check_task_time(case,t,labels[t],[records[case][k] for k in keys],latency[case]['reused'])
            (prior if case in HISTORY else new).append(item)
    for scope,keys in {**groups,**units}.items():
        if scope in groups:
            loc=dict(scope=scope,suite='ALL',task_id='ALL',instruction='ALL')
        else:
            loc=dict(scope='task',suite=scope[0],task_id=scope[1],instruction=labels[scope])
        for noise in ('42','43'):
            coefs={m+'_'+noise:sgn for m,sgn in [('F5',1),('C5',-1),('F3',-1),('C3',1)]}
            est=verify_estimate(keys,sums,records,coefs)
            assert est['net']==sum(index[k]['D_'+noise] for k in keys)
            inter.append(dict(noise_seed=noise,**loc,**est))
            for comparison in COMPARISONS:
                x,y=[m+'_'+noise for m in comparison.split('-')]
                fields=dict(noise_seed=noise,comparison=comparison)
                v=verify_estimate(keys,sums,records,{x:1,y:-1})
                if scope in groups:
                    group.append(dict(**fields,scope=scope,**v))
                else:
                    ind.append(dict(**fields,**loc,**v))
                pair_t.append(dict(**fields,**loc,**paired_clock(keys,records[x],records[y])))
        if scope not in groups:
            continue
        twins={}
        for m in MODELS:
            d=Counter((index[k][m+'_42'],index[k][m+'_43']) for k in keys)
            a,p,q,z=(d[c] for c in [(1,1),(1,0),(0,1),(0,0)])
            twins[m]=a
            stability.append(dict(scope=scope,model=m,n=len(keys),abs_score_gap=abs(p-q),both_success=a,only_42=p,
                    only_43=q,both_failure=z,flips=p+q,flip_pct=(p+q)*100/len(keys)))
        for m in ('F3','C3','C5'):
            v=verify_estimate(keys,sums,records,{'F5_flip':1,m+'_flip':-1},True)
            flips.append(dict(scope=scope,comparison='F5-'+m,dual_success_X=twins['F5'],dual_success_Y=twins[m],
                              dual_success_net=twins['F5']-twins[m],**v))
        states={(1,0):'X_only',(0,1):'Y_only',(1,1):'both_success',(0,0):'both_failure'}
        for cmp in ('F5-F3','F5-C5'):
            x,y=cmp.split('-')
            counts=Counter()
            for k in keys:
                row=index[k]
                a,b=((row[x+'_'+s],row[y+'_'+s]) for s in ['42','43'])
                row[cmp+'_42'],row[cmp+'_43']=states[a],states[b]
                counts[a,b]+=1
            for a,b in itertools.product(states,repeat=2):
                if a[0]==a[1]:
                    kind='tied_both_seeds' if b[0]==b[1] else 'new_disagreement'
                elif b[0]==b[1]:
                    kind='flattened'
                else:
                    kind='same_direction' if a==b else 'reversed'
                trans.append(dict(scope=scope,comparison=cmp,state_42=states[a],state_43=states[b],transition=kind,n=counts[a,b]))
                if scope=='all':
                    for k in keys:
                        row=index[k]
                        if row[cmp+'_42']==states[a] and row[cmp+'_43']==states[b]:
                            row[cmp+'_transition']=kind
    for m in MODELS:
        del records[m+'_flip']
    task_fields=['noise_seed','scope','suite','task_id']
    assert len(placements)==4000
    return dict(wave_devices=(list(placements.values()),['case','wave']),summary=(summary,['case']),latency=(list(latency.values()),['case']),index=(list(index.values()),['suite','task_id','episode']),
        long_first100=(cell,['case','task_id','episode']),paired=(group,['comparison','scope','noise_seed']),
        per_task=(ind,['comparison',*task_fields]),per_task_time=(new,['case','suite','task_id']),
        historical_per_task_time=(prior,['case','suite','task_id']),paired_time=(pair_t,['comparison',*task_fields]),
        interaction=(inter,task_fields),transition=(trans,['scope','comparison','state_42','state_43']),
        noise_stability=(stability,['model','scope']),flip_comparison=(flips,['comparison','scope']))


def deployment(root,eval_plan):
    paths={m:R09/f'weights/{m[0]}_ep3_merged.pt' if m.endswith('3') else root/f'weights/{m}_ep5_merged.pt' for m in MODELS}
    weights={m:digest(p) for m,p in paths.items()}
    check_fields(eval_plan,models={m:str(p) for m,p in paths.items()},C3_sha256=weights['C3'],F3_sha256=weights['F3'])
    assert len(set(weights.values()))==4
    for m,model in paths.items():
        step=6510 if m.endswith('3') else 10850
        source=R09/f'checkpoints/{m[0]}/step_06510.pt' if step==6510 else (R10 if m=='C5' else root)/'checkpoints/step_10850.pt'
        state=digest(source)
        matrices=root/f'checks/deploy_{m}_matrices.json'
        a=read(matrices)
        check_fields(a,status='PASS',tag=m,sha256=weights[m],step=step,base=BASE_SHA,checkpoint_sha256=state,
                     checkpoint=str(source),path=str(model),source_arm=m[0],online_distinct=True,
                     stats_sha256=OFFICIAL_STATS_SHA,ema_tensors_compared=48,unchanged=973)
        assert a['independent_ema_sha256']==digest(a['independent_ema'])
        assert set(a['matrices'])=={f'blocks.{i}.self_attn.{linear}.weight' for i in range(3,9) for linear in 'qkvo'}
        check_fields(read(model.with_suffix('.json')),sha256=weights[m],step=step)
        if step==6510:
            check_fields(read(R09/f'checks/merge_{m[0]}.json'),status='PASS',sha256=weights[m],
                denied_labels=True,disabled_vs_removed_identical=True)
        if m!='C3':
            gate=read(root/f'checks/merge_{m}.json')
            check_fields(gate,status='PASS',sha256=weights[m],step=step,online_distinct=True,bitwise=True,same_device=True,
                     changed=24,checkpoint_sha256=state,matrix_audit=digest(matrices),clean_native_state_verified=True,
                     denied_labels=True,K=4,N=5,horizon=8,E=8,d=.2,active=[4,3,1],batch=4)
        if m=='C5':
            check_fields(read(root/'checks/C5_lineage.json'),status='PASS',checkpoint_sha256=state,
                  deployed=weights[m],updates_checked=4340,valid=555426,source_sha256=digest(R09/'checkpoints/C/step_06510.pt'))
    return weights


def check_b1(root,static,weights):
    b1=read(root/'results/b1.json')
    check_fields(b1,**static)
    assert b1['uuid']==read(R05/'raw/devices.json')[str(b1['gpu'])]['visible']
    assert type(b1['exclusive']) is bool and b1['occupancy_samples']
    for o in b1['occupancy_samples']:
        assert {'gpu_util','sm_MHz','memory_MHz','loadavg','n_cpu','cpu_ticks','involuntary_switches','cpu_psi'}<=o.keys()
        if b1['exclusive']:
            assert o['exclusive'] and set(o['pids'])=={b1['process']}
    checks=root/'checks'
    check_fields(b1,status='PASS',seed=42,cuda_graph=False,units='ms',observations_sha256=digest(checks/'b1_inputs.npz'),
                 pairs=ABBA,sequence='F3_42 repeatA wave 0 slots 0..3 cyclic')
    with np.load(checks/'b1_inputs.npz',allow_pickle=False) as inputs:
        reference=read(checks/'repeat/F3_42/repeatA/wave_000.json')['rows']
        for marker,left,right in zip(reference,inputs['agentview'],inputs['wrist'],strict=True):
            assert marker['first_frame_sha256']==hashlib.sha256(left.tobytes()+right.tobytes()).hexdigest()
    assert set(b1['models'])==set(weights) and len(b1['blocks'])==40
    labels=[]
    totals=Counter()
    index=0
    for p,order in enumerate(ABBA):
        labels.extend('prewarm_'+m for m in order[:2])
        for cycle in range(5):
            for j,m in enumerate(order):
                labels.append(f'pair_{p}_cycle_{cycle}_block_{j}')
                block=b1['blocks'][index]
                first=totals[m]
                check_fields(block,pair=p,cycle=cycle,block=j,model=m,first_index=first,
                            iterations=10,slots=[i%4 for i in range(first,first+10)])
                totals[m]+=10
                index+=1
        labels.append('post_pair_'+str(p))
    assert [x['label'] for x in b1['occupancy_samples']]==labels
    for m,n in totals.items():
        v=b1['models'][m]
        check_fields(v,model_sha256=weights[m],iterations=100,warmup=20)
        commands=v['command_sha256']
        assert len(commands)==n==100
        assert all(re.fullmatch('[0-9a-f]{64}',c) and c==commands[i%4] for i,c in enumerate(commands))
    return b1


def check_static(root):
    design=read(root/'plans/design.json')
    check_fields(design,formal=list(NEW),noise=[42,43],env_seed=42,episodes=2000,H=8,E=8,N=5,d=.2,Kv=4,Ka=4,
                 primary='F5-F3 at 42',test='exact two-sided McNemar',alpha=.05,comparisons=list(COMPARISONS),
                 lines=[1950,1970],flip_pair=['F5-F3','F5-C5','F5-C3'])
    check_fields(design['bootstrap'],seed=42,draws=10000,per_task=50,percentiles=[2.5,97.5],common_indices=True)
    plan=read(root/'plans/waves.json')
    schedule=check_plan(plan)
    p=plan['protocol']
    assert p['tasks_sha256']==digest(root/'checks/eval_tasks.json')
    for file,sha in p['code'].items():
        assert digest(root/'src'/(file+'.py'))==sha,file
    static={k:plan[k] for k in ('protocol_sha256','topology_sha256')}
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    eval_plan=read(root/'plans/evalf.json')
    check_fields(eval_plan,raw_plan_sha256=digest(root/'plans/waves.json'),**static)
    assert eval_plan['raw_plan_sha256']==digest(R09/'plans/waves.json')==digest(R10/'plans/waves.json')
    check_fields(eval_plan,adapter_sha256=canonical(eval_plan['code']),cases=list(CASES),environment='easywam',
                 actual_calls=TRACE,real_repeat_waves=p['repeat'],new_order=list(NEW),b1_pairs=ABBA,
                 b1_cycles=5,b1_block=10,b1_warmup=20)
    assert set(eval_plan['ignored_timing'])==TIMING
    for rel,sha in eval_plan['code'].items():
        assert digest(root/rel)==sha,rel
    assert {'src/evalf.py','src/workerf.py','src/protocolf.py','src/monitor09.py','env.sh'}<=eval_plan['code'].keys()
    return static,schedule,eval_plan


def audit_durations(root,d,times=None):
    """Independent endpoint sweep using raw stage logs and manager receipts."""
    check_fields(d,unit='s',generator_sha256=digest(root/'src/durationsf.py'))
    complete=times is not None
    if complete:
        check_fields(d,status='PASS')
    def utc(s):
        return datetime.fromisoformat(s).timestamp()
    def lines(name):
        with (root/'logs'/name).open() as f:
            return [json.loads(row) for row in f if row.strip()]
    def equal(field,expected,owner=d):
        assert math.isclose(float(owner[field]),expected,rel_tol=1e-10,abs_tol=1.e-5),(field,owner[field],expected)
    events=[]
    def interval(kind,a,b):
        assert math.isfinite(a) and math.isfinite(b) and b>=a
        events.extend([(a,kind,1),(b,kind,-1)])
    raw=lines('stages.jsonl')
    pending=[(a['stage'],a['utc'],b['utc']) for a,b in zip(raw,raw[1:]) if a['stage'].startswith('WAIT_')]
    assert [(x['stage'],x['start'],x['end']) for x in d['intervals']]==pending
    for _,a,b in pending:
        interval('wait',utc(a),utc(b))
    execution=lines('execution.jsonl')
    train_commands=[r for r in lines('commands.jsonl') if r['label']=='TRAIN']
    training=[r for r in execution if r['label']=='TRAIN']
    for r in execution:
        if r['label'] in ('TRAIN','DEPLOY','B1','B1_EARLY') or r['label'].startswith('G3_'):
            interval('other',utc(r['started']),utc(r['ended']))
    equal('g3_s',sum(r['elapsed'] for r in execution if r['label'].startswith('G3_')))
    train_wall=utc(training[-1]['ended'])-utc(train_commands[0]['started'])
    train_run=sum(r['elapsed'] for r in training)
    equal('train_wall_s',train_wall)
    equal('train_execute_s',train_run)
    equal('train_interruption_s',max(0.,train_wall-train_run))
    code={}
    def version(filename,sha):
        assert re.fullmatch('[0-9a-f]{64}',sha)
        current=root/'src'/filename
        archived=root/f'review/dyn_versions/{sha}.txt'
        selected=archived if archived.exists() else current
        assert digest(selected)==sha,(filename,sha)
        code[str(selected.relative_to(root))]=sha
        return selected
    files={str(p.relative_to(root)):p for p in (root/'logs/eval').glob('*/*/*/execution.json')}
    if complete:
        assert d['attempts'].keys()==files.keys()
    sums=Counter()
    per_case=Counter()
    families=Counter()
    for path,obs in d['attempts'].items():
        p=files[path]
        assert digest(p)==obs['sha256']
        rec=read(p)
        case,stage,attempt=p.parts[-4:-1]
        role='g4' if stage in ('repeatA','repeatB') else stage
        assert role in ('g4','formal','transfer')
        check_fields(rec,case=case,stage=stage,attempt=attempt)
        check_fields(obs,case=case,stage=stage,attempt=attempt,start=rec['utc'],
                     status=rec['status'],elapsed=rec['elapsed'],process_count=len(rec['processes']))
        versions={}
        if 'dynamic_sha256' in rec:
            assert rec['dynamic_sha256']==read(root/'plans/dynamic.json')['dynamic_sha256']
            family='transfer' if role=='transfer' else 'dynamic'
            if role!='transfer':
                source=version('dynpool.py',rec['launcher_sha256'])
                versions['dynpool']=rec['launcher_sha256']
                assert ('queue_sha256' in rec)==('queue_sha256' in source.read_text())
                if 'queue_sha256' in rec:
                    version('wavequeue.py',rec['queue_sha256'])
                    versions['wavequeue']=rec['queue_sha256']
                logged=[(v['worker'],v['wave']) for v in rec['assignments']]
                assert Counter(logged)==Counter((worker,w) for worker,ww in rec['planned'].items() for w in ww)
                for k,proc in rec['processes'].items():
                    assert rec['transfer_sha256'][k]==digest(root/f"checks/transfer_gpu{proc['gpu']}.json")
        elif 'launcher_sha256' in rec:
            family='rolling'
            assert rec['launcher_sha256']==digest(root/'src/rollingf.py')
            assert rec['gate_sha256']==digest(root/f'checks/restart_{case}.json')
            versions['rollingf']=rec['launcher_sha256']
        else:
            family='fixed'
        check_fields(obs,family=family,versions=versions)
        families[family]+=1
        a=utc(rec['utc'])
        b=a+rec['elapsed']
        interval(role,a,b)
        if role=='g4':
            interval('signed_'+case,a,b)
        sums[role]+=rec['elapsed']
        per_case[case,role]+=rec['elapsed']
    assert dict(families)==d['attempt_counts']
    counters=Counter()
    elapsed=Counter()
    previous=min(t for t,_,_ in events)
    for t,category,n in sorted(events):
        diff=t-previous
        if diff:
            for kind,active in counters.items():
                if active:
                    elapsed[kind]+=diff
            ev=counters['g4'] or counters['formal'] or counters['transfer']
            if ev:
                elapsed['any']+=diff
            if counters['transfer'] and (counters['g4'] or counters['formal']):
                elapsed['overlap']+=diff
            if counters['transfer'] and counters['formal']:
                elapsed['inside_formal']+=diff
            if counters['wait'] and not (ev or counters['other']):
                elapsed['idle']+=diff
        counters[category]+=n
        previous=t
    assert not any(counters.values())
    for key,kind in [('transfer_s','transfer'),('g4_union_s','g4'),('formal_union_s','formal'),
                     ('eval_active_union_s','any'),('transfer_overlap_s','overlap'),
                     ('transfer_overlap_formal_s','inside_formal'),('raw_wait_s','wait'),('resource_wait_s','idle')]:
        equal(key,elapsed[kind])
    for key,kind in [('transfer_attempt_s','transfer'),('g4_s','g4'),('formal_execution_s','formal')]:
        equal(key,sums[kind])
    if complete:
        assert times.keys()==d['cases'].keys()
        for case,v in times.items():
            item=d['cases'][case]
            equal('g4_s',per_case[case,'g4'],item)
            equal('g4_union_s',elapsed['signed_'+case],item)
            equal('net_execution_s',per_case[case,'formal'],item)
            equal('net_execution_s',v['formal_new_s'],item)
            equal('full_elapsed_s',v['formal_elapsed_new_s'],item)
            equal('interruption_s',max(0.,v['formal_elapsed_new_s']-v['formal_new_s']),item)
            assert item['reused']==read(root/f'results/{case}/run.json')['reused']
        equal('formal_full_s',sum(r['formal_elapsed_new_s'] for r in times.values()))
        equal('eval_interruption_s',sum(max(0.,r['formal_elapsed_new_s']-r['formal_new_s']) for r in times.values()))
    return code


def audit_failures(root,d,complete=True):
    """Check failed process journals separately. Only the accepted worker contributes batch and request statistics."""
    plan=read(root/'plans/waves.json')['protocol']
    out=[]
    files={}
    for rel,obs in sorted(d['attempts'].items()):
        path=root/rel
        receipt=read(path)
        case,stage=obs['case'],obs['stage']
        if not receipt.get('faults') or stage=='transfer':
            continue
        assert receipt['infrastructure_failure'] is True
        for key,fault in receipt['faults'].items():
            job=receipt['processes'][key]
            w=fault['wave']
            log=path.parent/f'gpu{key}.log'
            events=path.parent/f'gpu{key}_events.jsonl'
            for file in (path,log,events):
                if file.exists():
                    files[str(file.relative_to(root))]=digest(file)
            text=fault.get('reason','')
            cause='CUDA OOM' if 'out of memory' in text.lower() or 'OutOfMemoryError' in text else 'infrastructure'
            if cause=='CUDA OOM' and 'wan_video_vae.py' in text:
                cause+=' (VAE)'
            record=dict(case=case,stage=stage,wave=w,attempt=receipt['attempt'],failed_gpu=job['gpu'],
                  failed_worker=key,failed_pid=job['pid'],cause=cause,code=fault['code'],receipt=rel,
                  events=str(events.relative_to(root)) if events.exists() else None,
                  log=str(log.relative_to(root)) if log.exists() else None,discarded_batches=0)
            out.append(record)
            if type(w)!=int:
                record['resolution']='outside_wave'
                continue
            assert w in receipt['planned'][key]
            selected=[]
            if events.exists():
                with events.open() as stream:
                    for line in stream:
                        if not line.endswith('\n'):
                            break
                        e=json.loads(line)
                        if e.get('wave')==w and e['pid']==job['pid']:
                            selected.append(e)
                            if e['phase']=='wave_start':
                                assert e['slots']==plan['waves'][w]['slots']
            candidate=(root/'recordings'/case if stage=='formal' else root/'checks/repeat'/case/stage)/f'wave_{w:03d}.json'
            if not complete and not candidate.exists():
                record['resolution']='pending'
                continue
            entry=read(candidate)
            actual=layout(entry)
            run=entry['execution']
            accepted=run['attempt']==receipt['attempt'] and run['worker_pid']==job['pid']
            # A process can lose contact after the atomic commit but before the manager acknowledges it.
            if not accepted:
                assert not any(e['phase']=='committed' for e in selected)
                record['discarded_batches']=sum(e['phase']=='dispatched' for e in selected)
            assert canonical(entry['rows'])==entry['sha256'] and all(r['wave']==w for r in entry['rows'])
            assert run['signature']['case']==case
            files[str(candidate.relative_to(root))]=digest(candidate)
            record.update(resolution='already_committed' if accepted else 'recovered',accepted_gpu=actual['gpu'],
                accepted_worker=actual['worker'],accepted_attempt=run['attempt'],accepted_pid=run['worker_pid'],
                committed_sha256=digest(candidate))
    return out,files


def verify(root=OUT,pending_b1=False):
    checks=root/'checks'
    analysis=read(checks/'analysis.json')
    assert analysis['pending_b1'] is pending_b1
    assert analysis['generator_sha256']==digest(root/'src/statsf.py')
    check_fields(analysis['bootstrap'],seed=42,repeats=10000,suites=list(SUITES))
    check_fields(analysis['primary'],noise_seed=42,comparison='F5-F3',scope='all',alpha=.05)
    static,schedule,eval_plan=check_static(root)
    dynamic=root/'plans/dynamic.json'
    migration=dynamic_plan(root) if dynamic.exists() else None
    assert analysis['dynamic_plan_sha256']==(digest(dynamic) if migration else None)
    check_fields(analysis,**static)
    weights=deployment(root,eval_plan)
    labels={(r['suite'],r['task']):r['language'] for r in read(checks/'eval_tasks.json')['tasks']}
    assert set(labels)==set(itertools.product(SUITES,range(10)))
    b1=None if pending_b1 else check_b1(root,static,weights)
    assert analysis['b1_sha256']==(digest(root/'results/b1.json') if b1 else None)
    records,diagnostics,latency,common={},{},{},{}
    sources,reuse,reference={},{},{}
    assert set((root/'results').glob('*/episodes.jsonl'))=={root/'results'/case/'episodes.jsonl' for case in CASES}
    gates={}
    times={}
    spans={}
    for case in CASES:
        g=read(checks/f'G4_{case}.json')
        check_fields(g,status='PASS',model=case.split('_')[0],real_selfcheck_per_seed=64,excluded_from_formal=64,
                adapter_sha256=eval_plan['adapter_sha256'],**static)
        assert set(g['cases'])=={case}
        gates[case]=g['cases'][case]
    check_fields(read(checks/'G4.json'),status='PASS',cases={k:digest(checks/f'G4_{k}.json') for k in gates},**static)
    for case in CASES:
        model,seed=case.split('_')
        path=root/f'results/{case}'
        run=read(path/'run.json')
        signatures=dict(**static,model_sha256=weights[model],noise_sha256=NOISE[int(seed)])
        records[case],diagnostics[case],latency[case]=check_case(root,case,common,schedule,signatures,b1,pending_b1)
        sources[case]=digest(path/'episodes.jsonl')
        reuse[case]=run['reused']
        check_fields(gates[case],reused=reuse[case],run_sha256=digest(path/'run.json'),
                     repeat_sha256=digest(checks/f'repeat_{case}.json'),restart_sha256=digest(checks/f'restart_{case}.json'),
                     episodes_sha256=sources[case])
        if not reuse[case]:
            spans[case]=[int(Path(p).parent.name) for p in run['attempts']]
            check_fields(run,net_execution_s=run['wall_s'])
            assert math.isclose(run['full_elapsed_s'],run['net_execution_s']+run['interruption_s'],abs_tol=1.e-6)
        if case in HISTORY:
            count=sum(v[0] for v in records[case].values())
            original=read(checks/f'candidate_{case}.json')
            if reuse[case]:
                assert count==original['success']
                assert sum(v[0] for k,v in records[case].items() if k[0]==SUITES[-1])==original['long_success']
            reference[case]=dict(historical_success=original.get('success'),current_success=count,reused=reuse[case],
                    historical_sha256=original.get('episode_sha256'))
        receipts=[]
        for stage in ('repeatA','repeatB'):
            receipts.extend(read(fp)['elapsed'] for fp in (root/f'logs/eval/{case}/{stage}').glob('*/execution.json'))
        assert math.isclose(gates[case]['selfcheck_execution_s'],math.fsum(receipts),rel_tol=1e-12)
        times[case]=dict(selfcheck_execution_s=gates[case]['selfcheck_execution_s'],
                         formal_new_s=0 if reuse[case] else run['wall_s'],
                         formal_elapsed_new_s=0 if reuse[case] else run['full_elapsed_s'])
    for x,y in zip(NEW,NEW[1:]):
        assert max(spans[x])<min(spans[y])
    assert sources==analysis['episodes_sha256'] and set(common)==EXPECTED and reuse==analysis['reused']
    tables=derive(records,common,schedule,labels,diagnostics,latency)
    lengths={name:compare_table(root,name,*data) for name,data in tables.items()}
    assert {k:digest(root/'results'/(k+'.csv')) for k in tables}==analysis['tables']
    provenance=[root/'plans/design.json',root/'plans/waves.json',root/'plans/evalf.json',checks/'analysis.json',checks/'eval_tasks.json',checks/'G4.json',
                checks/'C5_lineage.json',root/'src/statsf.py',root/'src/verifyf.py',root/'src/reportf.py']
    for m in MODELS:
        provenance.append(checks/f'deploy_{m}_matrices.json')
        if m!='C3':
            provenance.append(checks/f'merge_{m}.json')
    for case in CASES:
        if case in HISTORY:
            provenance.extend([checks/f'reuse_{case}.json',checks/f'candidate_{case}.json'])
        provenance.extend([root/f'results/{case}/spec.json',root/f'results/{case}/run.json',
                           checks/f'repeat_{case}.json',checks/f'restart_{case}.json',checks/f'G4_{case}.json'])
    transport=dict(dynamic_sha256=None,prior_repeat_files=0,transfer_gpus=[],repeat_migrated=0,repeat_dynamic=0)
    if migration:
        provenance.extend([dynamic,root/'plans/dynamic_request.md',*[root/f for f in migration['code']]])
        transport.update(dynamic_sha256=migration['dynamic_sha256'],prior_repeat_files=len(migration['prior_files']))
        devices=set()
        for case in CASES:
            for phase in ('repeatA','repeatB'):
                for w in eval_plan['real_repeat_waves']:
                    file=checks/f'repeat/{case}/{phase}/wave_{w:03d}.json'
                    run=read(file)['execution']
                    fixed=str(file.relative_to(root)) in migration['prior_files']
                    assert fixed==('physical' not in run)
                    if 'physical' in run:
                        transport['repeat_dynamic']+=1
                        devices.add(run['physical']['gpu'])
                        transport['repeat_migrated']+=int(run['physical']['gpu']!=run['topology']['gpu'])
        for row in tables['wave_devices'][0]:
            if row['mode']=='dynamic':
                devices.add(row['physical_gpu'])
        cache=dict(executable=read(root/'plans/waves.json')['protocol']['version']['executable'],
                   adapter_sha256=eval_plan['adapter_sha256'],dynamic=migration)
        for g in sorted(devices):
            check_transfer(root,g,cache)
            provenance.extend([checks/f'transfer_gpu{g}.json',
               *[checks/f'transfer/F3_42/gpu{g}/wave_{w:03d}.json' for w in (0,62)]])
        transport['transfer_gpus']=sorted(devices)
    transport['formal']={}
    for case in CASES:
        rows=[d for d in tables['wave_devices'][0] if d['case']==case]
        assert len(rows)==500
        transport['formal'][case]=dict(dynamic=sum(r['mode']=='dynamic' for r in rows),
            migrated=sum(r['migrated'] for r in rows),
            physical_gpus=sorted({r['physical_gpu'] for r in rows}),
            workers=sorted({str(r['physical_worker']) for r in rows}))
    duration=read(checks/'durations.json')
    queue_files=audit_durations(root,duration,times)
    provenance.extend([root/'src/durationsf.py',checks/'durations.json',*[root/f for f in queue_files]])
    failures,fault_sources=audit_failures(root,duration)
    provenance.extend(root/f for f in fault_sources)
    verified=dict(infrastructure_failures=failures,durations_sha256=digest(checks/'durations.json'),queue_versions=queue_files,transport=transport,status='PASS',pending_b1=pending_b1,cases=list(CASES),episodes=sum(map(len,records.values())),
                  new_episodes=sum(len(records[c]) for c in CASES if not reuse[c]),reused=reuse,reference=reference,
                  expected_per_case=2000,unique_keys=len(common),waves=4000,mismatched_state_or_frame=0,
                  boot_repeats=10000,boot_seed=42,mcnemar='exact binomial integer coefficients',primary='F5-F3_42',
                  tables=analysis['tables'],checked_rows=lengths,**static,episodes_sha256=sources,weights=weights,
                  actual_dispatches=sum(r['batches'] for r in latency.values()),
                  physical_traces_checked=sum(r['requests'] for r in latency.values() if not r['reused']),
                  missing_reference_episode_times=[case for case in HISTORY if reuse[case]],time_s=times,
                  noise_sha256=NOISE,b1_sha256=analysis['b1_sha256'],exclusive_b1=None if pending_b1 else b1['exclusive'],
                  provenance={str(path.relative_to(root)):digest(path) for path in provenance})
    assert verified['episodes']==16000 and verified['new_episodes'] in range(8000,16001,2000)
    save(checks/'stats_validation.json',verified)
    print('Independent replay PASS',lengths,flush=True)
    return verified


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    verify(pending_b1=parser.parse_args().pending_b1)
