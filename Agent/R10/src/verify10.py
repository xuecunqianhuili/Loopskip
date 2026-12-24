"""Second analysis implementation. Reads wave commits and raw episodes, never imports stats10."""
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

import numpy as np
from common import (OUT, R05, R08, BASE, BASE_SHA, COMMIT, OFFICIAL_STATS_SHA, STATS, SUITES,
                    canonical, digest, read, save)

LABELS = ('Spatial', 'Object', 'Goal', 'Long')
CASES = ('C3_42','C3_43','C6_42','C6_43')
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
    return canonical({k:v for k,v in row.items() if k not in ('request_ms','batch_ms','wall_s')})


def check_worker(root, case, stage, execution, wave, cache, historical=False):
    source = R09 if historical else root
    key = 'C_'+case.split('_')[1] if historical else case
    attempt = str(execution['attempt'])
    assert attempt.isdigit()
    log = f'logs/eval/{key}/{stage}/{attempt}/execution.json'
    if source/log not in cache:
        cache[source/log]=read(source/log)
    receipt=cache[source/log]
    if not historical: assert receipt['adapter_sha256']==cache['adapter_sha256']
    check_fields(receipt,case=key,stage=stage,attempt=attempt)
    device = str(execution['topology']['gpu'])
    job = receipt['processes'][device]
    assert job['pid']==execution['worker_pid'] and wave in receipt['planned'][device]
    command = 'src/worker09.py' if historical else 'src/worker10.py'
    expected = [cache['executable'],command,key,stage,attempt,str(receipt['manager'])]
    assert job['cmd']==expected,(job['cmd'],expected)
    return log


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
            run = wave['execution']
            assert len(set(run['clients']))==4
            log=check_worker(root,case,stage,run,i,cache)
            item=summary['waves'][pos]
            j=int(stage=='repeatB')
            assert item['files'][j]==digest(path) and item['workers'][j]==run['worker_pid'] and item['attempts'][j]==run['attempt']
            assert item['gpu']==run['topology']['gpu']
            assert item['sha256']==canonical([{k:v for k,v in r.items() if k not in ('wall_s','request_ms','batch_ms')} for r in wave['rows']])
            if not j:
                check_fields(receipts[pos],attempt=run['attempt'],worker=run['worker_pid'],manager=cache[root/log]['manager'],sha256=digest(path))
            assert sum(r['slot'] for r in wave['rows'])==6
            procs[i] = run
            assert wave['execution']['signature']==spec
            for r in wave['rows']:
                k = ident(r)
                check_fields(r,**schedule[k],**spec)
                assert k not in data and r['wave']==i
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
    assert type(run['reused']) is bool and (not run['reused'] or model=='C3')
    prior = run['reused']
    owner = R09 if prior else root
    original_case = f'C_{seed}' if prior else case
    attempts = [read(owner/x) for x in run['attempts']]
    assert attempts and len(run['attempts'])==len(set(run['attempts']))
    assert all(at['case']==original_case and at['stage']=='formal' for at in attempts)
    if model=='C3':
        reuse_file=root/f'checks/reuse_{case}.json'
        candidate_file=root/f'checks/candidate_{case}.json'
        reuse=read(reuse_file)
        check_fields(reuse,case=case,source_case='C_'+seed,spec=spec,reused=prior,candidate_sha256=digest(candidate_file),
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
        check_fields(base_run, case=original_case, model='C', env_seed=42, noise_seed=int(seed), **signatures)
        for name in ('wall_s','full_elapsed_s','peak_GiB','episodes_per_hour','episodes','waves','attempts'):
            assert base_run[name]==run[name]
        with (original/'episodes.jsonl').open() as f:
            prior_rows={}
            for line in f:
                row=json.loads(line)
                assert row['case']==original_case and row['model']=='C'
                k=ident(row)
                assert k not in prior_rows
                row.update(case=case,model='C3')
                prior_rows[k]=canonical(row)
        assert set(prior_rows)==EXPECTED
    assert run['full_elapsed_s']>0 and math.isfinite(run['full_elapsed_s'])
    assert math.isclose(run['wall_s'],math.fsum(a['elapsed'] for a in attempts),rel_tol=1e-12)
    assert math.isclose(run['episodes_per_hour'],7200000/run['wall_s'],rel_tol=1e-12)
    protocol=read(root/'plans/waves.json')['protocol']
    cache=dict(executable=protocol['version']['executable'],adapter_sha256=read(root/'plans/eval10.json')['adapter_sha256'])
    repeated = check_repeat(root,case,schedule,spec,protocol['repeat'],cache)
    waves = root/'recordings'/case
    assert set(waves.glob('wave_*.json')) == {waves/f'wave_{i:03d}.json' for i in range(500)}
    committed = {}
    peaks=[]
    for i in range(500):
        commit = read(waves/f'wave_{i:03d}.json')
        assert len(commit['rows'])==4 and commit['sha256']==canonical(commit['rows'])
        assert commit['execution']['signature']==spec
        assert check_worker(root,case,'formal',commit['execution'],i,cache,prior) in run['attempts']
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
            request.extend(r['request_ms'])
            wave_depth[r['wave']] = max(wave_depth[r['wave']], req)
            for j, elapsed in enumerate(r['batch_ms']):
                assert batch.setdefault((r['wave'],j),elapsed)==elapsed
            rows[k] = (int(r['success']), r['action_sha256'])
            if k[0]==SUITES[-1]:
                diagnostics[k] = movement(commands)
    assert set(rows)==EXPECTED, (case, sorted(EXPECTED-rows.keys()),sorted(rows.keys()-EXPECTED))
    assert len(diagnostics)==500 and len(batch)==sum(wave_depth.values()) and len(wave_depth)==500
    assert len(request)<=4*len(batch) and 0<run['peak_GiB']<81 and run['wall_s']>0
    latency = dict(case=case, reused=prior, wall_s=run['wall_s'], episodes_per_hour=2000/(run['wall_s']/3600),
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
                latency[f'B1_{part}_{stat}_ms']=''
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


def intervals(rows):
    # Resampling represented as multinomial frequency vectors instead of advanced indexing.
    rng = np.random.Generator(np.random.PCG64(42))
    counts = {}
    for s,t in itertools.product(SUITES,range(10)):
        picks = rng.integers(0,50,(10000,50),dtype=np.int64)
        offsets = np.arange(10000)[:,None]*50
        freq = np.bincount((picks+offsets).flatten(),minlength=500000).reshape(10000,50)
        assert (freq.sum(1)==50).all()
        binary = np.array([[rows[case][s,t,i][0] for case in CASES] for i in range(50)],dtype=np.int64)
        totals = freq @ binary
        counts[s,t] = dict(zip(CASES,totals.T))
    return counts


def pair_metrics(a,b,keys,rows,counts):
    pairs = Counter((rows[a][k][0],rows[b][k][0]) for k in keys)
    w,l,both,neither = (pairs[k] for k in ((1,0),(0,1),(1,1),(0,0)))
    n = len(keys)
    assert w+l+both+neither==n
    per_task = set(k[:2] for k in keys)
    delta = sum(counts[t][a]-counts[t][b] for t in per_task)
    delta.sort()
    lo,hi = [100*order_statistic(delta,q)/n for q in (.025,.975)]
    return dict(n=n, success_X=both+w, success_Y=both+l, both_success=both, both_failure=neither,
                W=w, L=l, discordant=w+l, net=w-l, delta_pp=100*(w-l)/n, mcnemar_p=mcnemar(w,l),
                ci95_lo_pp=lo, ci95_hi_pp=hi)


def derive(rows, agreement, positions, labels, behavior, latency):
    scopes = {'all':EXPECTED, 'first_three':{k for k in EXPECTED if k[0]!=SUITES[-1]},
              'Long_2_4_6_8':{k for k in EXPECTED if k[0]==SUITES[-1] and k[1] in (2,4,6,8)}}
    for label,s in zip(LABELS,SUITES):
        scopes[label] = {k for k in EXPECTED if k[0]==s}
    summary, long_rows, paired, tasks, transitions, index = [], [], [], [], [], []
    for case in CASES:
        model,seed = case.split('_')
        wins = {k for k,r in rows[case].items() if r[0]}
        score = len(wins)
        ls = behavior[case]
        summary.append(dict(case=case,model=model,noise_seed=seed,reused=latency[case]['reused'],n=2000,successes=score,
                            success_pct=100*score/2000,gap_1950=1950-score,gap_1970=1970-score,
                            **{s:len(wins&keys) for s,keys in scopes.items() if s!='all'},
                            long_short=sum(x['observed']<100 for x in ls.values()),
                            **{'long_'+key:math.fsum(x[key] for x in ls.values())/500
                                for key in ['boundary_mse','inside_mse','switches']}))
        long_rows.extend(dict(case=case,task_id=k[1],episode=k[2],**v) for k,v in ls.items())
    counts = intervals(rows)
    for seed in (42,43):
        for pair in ('C6-C3',):
            a,b = [f'{m}_{seed}' for m in pair.split('-')]
            base = dict(noise_seed=seed,comparison=pair)
            for label,keys in scopes.items():
                paired.append(dict(**base,scope=label,**pair_metrics(a,b,keys,rows,counts)))
            for s,t in itertools.product(SUITES,range(10)):
                task_keys = {(s,t,i) for i in range(50)}
                tasks.append(dict(**base,suite=s,task_id=t,instruction=labels[s,t],
                                  **pair_metrics(a,b,task_keys,rows,counts)))
    states = {(0,0):'both_failure',(1,0):'C6_only',(0,1):'C3_only',(1,1):'both_success'}
    def classify(i,j):
        before,after = i[0]-i[1],j[0]-j[1]
        if before and after:
            return 'same_direction' if before*after==1 else 'reversed'
        if before:
            return 'flattened'
        return 'new_disagreement' if after else 'tied_both_seeds'
    sensitivities = {(0,0):'both_failure',(1,0):'42_only',(0,1):'43_only',(1,1):'both_success'}
    noise = []
    group = {}
    for k in EXPECTED:
        i,j = ((rows[f'C6_{s}'][k][0],rows[f'C3_{s}'][k][0]) for s in [42,43])
        group[k] = i,j
        record = dict(suite=k[0], task_id=k[1], episode=k[2], state_42=states[i], state_43=states[j],
                      transition=classify(i,j), initial_state_sha256=hashlib.sha256(agreement[k][0]).hexdigest(),
                      first_frame_sha256=agreement[k][1], **{f:positions[k][f] for f in ('wave','slot','gpu','worker')})
        x,y=(i[1],j[1]),(i[0],j[0])
        record.update(noise_C3=sensitivities[x],noise_C6=sensitivities[y],noise_transition=classify(x,y))
        for case in CASES:
            record[case], record[case+'_action_sha256'] = rows[case][k]
        index.append(record)
    for name, keys in scopes.items():
        totals = Counter(group[k] for k in keys)
        for i,j in itertools.product(states,repeat=2):
            transitions.append(dict(scope=name,state_42=states[i],state_43=states[j],
                                    transition=classify(i,j),n=totals[i,j]))
    for name, keys in scopes.items():
        totals=Counter(((rows['C3_42'][k][0],rows['C3_43'][k][0]),(rows['C6_42'][k][0],rows['C6_43'][k][0])) for k in keys)
        for i,j in itertools.product(sensitivities,repeat=2):
            noise.append(dict(scope=name,C3=sensitivities[i],C6=sensitivities[j],transition=classify(i,j),n=totals[i,j]))
    return dict(summary=(summary,['case']), noise_transition=(noise,['scope','C3','C6']), long_first100=(long_rows,['case','task_id','episode']),
                latency=(list(latency.values()),['case']), index=(index,['suite','task_id','episode']),
                paired=(paired,['noise_seed','comparison','scope']),
                per_task=(tasks,['noise_seed','comparison','suite','task_id']),
                transition=(transitions,['scope','state_42','state_43']))


def verify(root=OUT, pending_b1=False):
    checks=root/'checks'
    analysis=read(checks/'analysis.json')
    assert analysis['pending_b1'] is pending_b1
    assert analysis['generator_sha256']==digest(root/'src/stats10.py')
    check_fields(analysis['bootstrap'],seed=42,repeats=10000,suites=list(SUITES))
    check_fields(analysis['primary'],noise_seed=42,comparison='C6-C3',scope='all',alpha=.05)
    plan=read(root/'plans/waves.json')
    schedule=check_plan(plan)
    p=plan['protocol']
    assert p['tasks_sha256']==digest(checks/'eval_tasks.json')
    for file,sha in p['code'].items():
        assert digest(root/'src'/(file+'.py'))==sha, file
    static={k:plan[k] for k in ('protocol_sha256','topology_sha256')}
    check_fields(analysis,**static)
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    eval_plan=read(root/'plans/eval10.json')
    check_fields(eval_plan,raw_plan_sha256=digest(root/'plans/waves.json'),**static)
    assert eval_plan['raw_plan_sha256']==digest(R09/'plans/waves.json')
    check_fields(eval_plan,adapter_sha256=canonical(eval_plan['code']),cases=list(CASES),environment='easywam',
                 real_repeat_waves=p['repeat'])
    for rel,sha in eval_plan['code'].items(): assert digest(root/rel)==sha,rel
    assert {'src/eval10.py','src/worker10.py','src/protocol10.py'}<=eval_plan['code'].keys()
    weights={'C3':digest(R09/'weights/C_ep3_merged.pt'),'C6':digest(root/'weights/C6_ep6_merged.pt')}
    check_fields(eval_plan,models={'C3':str(R09/'weights/C_ep3_merged.pt'),'C6':str(root/'weights/C6_ep6_merged.pt')},C3_sha256=weights['C3'])
    assert weights['C3']==read(R09/'checks/merge_C.json')['sha256'] and len(set(weights.values()))==2
    for m,name,step in [('C3','G1',6510),('C6','merge_C6',13020)]:
        record=read(checks/(name+'.json'))
        check_fields(record,status='PASS',sha256=weights[m],step=step,online_distinct=True,bitwise=True,same_device=True,changed=24)
        source=R09/'checkpoints/C/step_06510.pt' if m=='C3' else root/'checkpoints/step_13020.pt'
        assert record['checkpoint_sha256']==digest(source)
    labels={(r['suite'],r['task']):r['language'] for r in read(checks/'eval_tasks.json')['tasks']}
    assert set(labels)==set(itertools.product(SUITES,range(10)))
    path_b1=root/'results/b1.json'
    b1=None
    if not pending_b1:
        b1=read(path_b1)
        check_fields(b1,**static)
        assert b1['uuid']==read(R05/'raw/devices.json')[str(b1['gpu'])]['visible']
        assert type(b1['exclusive']) is bool and b1['occupancy_samples']
        for o in b1['occupancy_samples']:
            if b1['exclusive']:
                assert o['exclusive'] and set(o['pids'])=={b1['process']}
        check_fields(b1,status='PASS',seed=42,cuda_graph=False,units='ms',observations_sha256=digest(checks/'b1_inputs.npz'))
        with np.load(checks/'b1_inputs.npz',allow_pickle=False) as inputs:
            reference=read(checks/'repeat/C3_42/repeatA/wave_000.json')['rows']
            for marker,left,right in zip(reference,inputs['agentview'],inputs['wrist'],strict=True):
                assert marker['first_frame_sha256']==hashlib.sha256(left.tobytes()+right.tobytes()).hexdigest()
        assert set(b1['models'])==set(weights)
    assert analysis['b1_sha256']==(digest(path_b1) if b1 else None)
    records, diagnostics, latency, common = {}, {}, {}, {}
    sources,reuse,reference={},{},{}
    assert set((root/'results').glob('*/episodes.jsonl')) == {root/'results'/case/'episodes.jsonl' for case in CASES}
    gates={}
    for model in ('C3','C6'):
        g=read(checks/f'G4_{model}.json')
        check_fields(g,status='PASS',model=model,real_selfcheck_per_seed=64,excluded_from_formal=128,adapter_sha256=eval_plan['adapter_sha256'],**static)
        assert set(g['cases'])=={f'{model}_{sd}' for sd in [42,43]}
        gates[model]=g
    check_fields(read(checks/'G4.json'),status='PASS',models={k:digest(checks/f'G4_{k}.json') for k in gates},**static)
    for case in CASES:
        model,seed=case.split('_')
        path=root/f'results/{case}'
        run=read(path/'run.json')
        signatures=dict(**static, model_sha256=weights[model], noise_sha256=NOISE[int(seed)])
        records[case],diagnostics[case],latency[case]=check_case(
            root,case,common,schedule,signatures,b1,pending_b1)
        sources[case]=digest(path/'episodes.jsonl')
        reuse[case]=run['reused']
        verify_gate=gates[model]['cases'][case]
        check_fields(verify_gate,reused=reuse[case],run_sha256=digest(path/'run.json'),
                     repeat_sha256=digest(checks/f'repeat_{case}.json'),restart_sha256=digest(checks/f'restart_{case}.json'),
                     episodes_sha256=sources[case])
        if model=='C3':
            count=sum(v[0] for v in records[case].values())
            source=R09/f'results/C_{seed}/episodes.jsonl'
            historical=None
            sha=digest(source) if source.exists() else None
            archive=R09/'checks/final_validation.json'
            if sha and archive.exists() and sha==read(archive)['episodes_sha256']['C_'+seed]:
                with source.open() as f:
                    hist=[json.loads(line)['success'] for line in f]
                # These references validate the source; only the verified current files drive the scores.
                if len(hist)==2000 and sum(hist)=={42:1946,43:1935}[int(seed)]:historical=sum(hist)
            if reuse[case]: assert count==historical
            reference[case]=dict(historical_success=historical,current_success=count,reused=reuse[case],
                                 historical_sha256=sha)
    assert sources==analysis['episodes_sha256'] and set(common)==EXPECTED and reuse==analysis['reused']
    tables=derive(records,common,schedule,labels,diagnostics,latency)
    lengths={name:compare_table(root,name,*data) for name,data in tables.items()}
    assert {k:digest(root/'results'/(k+'.csv')) for k in tables}==analysis['tables']
    provenance=[root/'plans/waves.json',root/'plans/eval10.json',checks/'analysis.json',checks/'eval_tasks.json',
                checks/'G1.json',checks/'merge_C6.json',checks/'G4.json',checks/'G4_C3.json',checks/'G4_C6.json',
                root/'src/stats10.py',root/'src/verify10.py',root/'src/report10.py']
    for case in CASES:
        if case.startswith('C3_'):
            provenance.extend([checks/f'reuse_{case}.json',checks/f'candidate_{case}.json'])
        provenance.extend([root/f'results/{case}/spec.json',root/f'results/{case}/run.json',
                           checks/f'repeat_{case}.json',checks/f'restart_{case}.json'])
    verified=dict(status='PASS',pending_b1=pending_b1,cases=list(CASES),episodes=sum(map(len,records.values())),
                  new_episodes=sum(len(records[c]) for c in CASES if not reuse[c]),reused=reuse,reference=reference,
                  expected_per_case=2000,unique_keys=len(common),waves=2000,mismatched_state_or_frame=0,
                  boot_repeats=10000,boot_seed=42,mcnemar='exact binomial integer coefficients',primary='C6-C3_42',
                  tables=analysis['tables'],checked_rows=lengths,**static,episodes_sha256=sources,weights=weights,
                  noise_sha256=NOISE,b1_sha256=analysis['b1_sha256'],exclusive_b1=None if pending_b1 else b1['exclusive'],
                  provenance={str(path.relative_to(root)):digest(path) for path in provenance})
    assert verified['episodes']==8000 and verified['new_episodes'] in (4000,6000,8000)
    save(checks/'stats_validation.json',verified)
    print('Independent replay PASS', lengths,flush=True)
    return verified


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    verify(pending_b1=parser.parse_args().pending_b1)
