"""Second analysis implementation. Reads wave commits and raw episodes, never imports stats09."""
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
CASES = ('B0_42','C_42','F_42','B0_43','C_43','F_43')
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
    assert len({v['worker'] for v in topology.values()}) == len(topology) > 0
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


def check_repeat(root,case,schedule,spec,repeat):
    old = None
    for stage in ('repeatA','repeatB'):
        data = {}
        procs = {}
        padded = set()
        for i in repeat:
            wave = read(root/f'checks/repeat/{case}/{stage}/wave_{i:03d}.json')
            assert len(wave['rows'])==4 and wave['sha256']==canonical(wave['rows'])
            run = wave['execution']
            assert len(set(run['clients']))==4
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
    attempts = [read(root/x) for x in run['attempts']]
    assert attempts and all(at['case']==case and at['stage']=='formal' for at in attempts)
    assert math.isclose(run['wall_s'],math.fsum(a['elapsed'] for a in attempts),rel_tol=1e-12)
    assert math.isclose(run['episodes_per_hour'],7200000/run['wall_s'],rel_tol=1e-12)
    repeated = check_repeat(root,case,schedule,spec,read(root/'plans/waves.json')['protocol']['repeat'])
    waves = root/'recordings'/case
    assert set(waves.glob('wave_*.json')) == {waves/f'wave_{i:03d}.json' for i in range(500)}
    committed = {}
    peaks=[]
    for i in range(500):
        commit = read(waves/f'wave_{i:03d}.json')
        assert len(commit['rows'])==4 and commit['sha256']==canonical(commit['rows'])
        assert commit['execution']['signature']==spec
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
    latency = dict(case=case, wall_s=run['wall_s'], episodes_per_hour=2000/(run['wall_s']/3600),
                   batches=len(batch), requests=len(request), mean_requests=len(request)/2000,
                   padding_fraction=(4*len(batch)-len(request))/(4*len(batch)), peak_GiB=run['peak_GiB'],
                   **moments('batch', batch.values()), **moments('request', request))
    latency['B1_status'] = 'PENDING' if pending_b1 else 'MEASURED'
    latency['B1_samples'] = 0 if pending_b1 else len(b1['models'][model]['total_ms'])
    if not pending_b1:
        got = b1['models'][model]
        assert got['model_sha256']==signatures['model_sha256'] and got['warmup']==20 and latency['B1_samples']>=100
    for part in ('total','preprocess','vae','vision','action','postprocess'):
        if pending_b1:
            for stat in ('mean','p50','p95'):
                latency[f'B1_{part}_{stat}_ms']=''
        else:
            seq = got[part+'_ms']
            assert len(seq)==latency['B1_samples']
            latency.update(moments('B1_'+part, seq))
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
        summary.append(dict(case=case,model=model,noise_seed=seed,n=2000,successes=score,
                            success_pct=100*score/2000,gap_1950=1950-score,gap_1970=1970-score,
                            **{s:len(wins&keys) for s,keys in scopes.items() if s!='all'},
                            long_short=sum(x['observed']<100 for x in ls.values()),
                            **{'long_'+key:math.fsum(x[key] for x in ls.values())/500
                                for key in ['boundary_mse','inside_mse','switches']}))
        long_rows.extend(dict(case=case,task_id=k[1],episode=k[2],**v) for k,v in ls.items())
    counts = intervals(rows)
    for seed in (42,43):
        for pair in ('F-C','F-B0','C-B0'):
            a,b = [f'{m}_{seed}' for m in pair.split('-')]
            base = dict(noise_seed=seed,comparison=pair)
            for label,keys in scopes.items():
                paired.append(dict(**base,scope=label,**pair_metrics(a,b,keys,rows,counts)))
            for s,t in itertools.product(SUITES,range(10)):
                task_keys = {(s,t,i) for i in range(50)}
                tasks.append(dict(**base,suite=s,task_id=t,instruction=labels[s,t],
                                  **pair_metrics(a,b,task_keys,rows,counts)))
    states = {(0,0):'both_failure',(1,0):'F_only',(0,1):'C_only',(1,1):'both_success'}
    def classify(i,j):
        before,after = i[0]-i[1],j[0]-j[1]
        if before and after:
            return 'same_direction' if before*after==1 else 'reversed'
        if before:
            return 'flattened'
        return 'new_disagreement' if after else 'tied_both_seeds'
    group = {}
    for k in EXPECTED:
        i,j = ((rows[f'F_{s}'][k][0],rows[f'C_{s}'][k][0]) for s in [42,43])
        group[k] = i,j
        record = dict(suite=k[0], task_id=k[1], episode=k[2], state_42=states[i], state_43=states[j],
                      transition=classify(i,j), initial_state_sha256=hashlib.sha256(agreement[k][0]).hexdigest(),
                      first_frame_sha256=agreement[k][1], **{f:positions[k][f] for f in ('wave','slot','gpu','worker')})
        for case in CASES:
            record[case], record[case+'_action_sha256'] = rows[case][k]
        index.append(record)
    for name, keys in scopes.items():
        totals = Counter(group[k] for k in keys)
        for i,j in itertools.product(states,repeat=2):
            transitions.append(dict(scope=name,state_42=states[i],state_43=states[j],
                                    transition=classify(i,j),n=totals[i,j]))
    return dict(summary=(summary,['case']), long_first100=(long_rows,['case','task_id','episode']),
                latency=(list(latency.values()),['case']), index=(index,['suite','task_id','episode']),
                paired=(paired,['noise_seed','comparison','scope']),
                per_task=(tasks,['noise_seed','comparison','suite','task_id']),
                transition=(transitions,['scope','state_42','state_43']))


HIST_FIELDS=('initial_state_sha256','first_frame_sha256','rgb_sha256','action_sha256',
             'steps','requests','terminal','success')


def historical_reference(audit):
    # Verify the historical protocol and reconstruct the observable record from the R08 task and trace files.
    case='H8_ep30_N5'
    plan_path=R08/f'plans/{case}.json'
    pl=read(plan_path)
    assert canonical(pl['config'])==pl['id']==audit['r08_protocol'] and digest(plan_path)==audit['plan_sha256']
    check_fields(pl['config'],sha256=BASE_SHA,stats=OFFICIAL_STATS_SHA,commit=COMMIT,noise_sha256=NOISE[42],
                 H=8,E=8,N=5,K=4,settling=30,seed=42,batch=4,mujoco_offsamples=0,gpu_graph=False,
                 weights='fp32',amp='bf16',horizon_limits=LIMIT)
    batches=defaultdict(set)
    old={}
    for j in pl['jobs']:
        suite,t=j['suite'],j['task']
        task=read(R08/f'results/{case}/{suite}/task{t:02d}.json')
        check_fields(task,suite=suite,task_id=t,trials=50,errors=0,plan_id=pl['id'])
        for r in task['episodes']:
            k=(suite,t,r['episode'])
            assert k not in old
            path=R08/f"recordings/{case}/{suite}/task{t:02d}/traces/{r['eid']}.jsonl"
            with path.open() as f:
                events=[json.loads(line) for line in f]
            assert [ev['physical_step'] for ev in events]==list(range(0,r['steps'],8))
            for ev in events:
                check_fields(ev,physical=j['gpu'],slot=j['slot'],plan_id=pl['id'],episode=r['episode'],inference_batch=4)
                batches[ev['physical'],ev['worker'],ev['batch_call']].add(ev['physical_step'])
            old[k]=dict(suite=suite,task_id=t,episode=k[2],gpu=j['gpu'],slot=j['slot'],
                        first_frame_sha256=events[0]['rgb_sha256'],rgb_sha256=[e['rgb_sha256'] for e in events],
                        terminal='success' if r['success'] else 'timeout',requests=len(events),
                        **{n:r[n] for n in ('steps','action_sha256','success','initial_state_sha256')})
    assert set(old)==EXPECTED
    assert canonical(list(old.values()))==audit['episode_digest']
    assert [sum(v['success'] for k,v in old.items() if k[0]==s) for s in SUITES]==[491,490,485,467]
    mixed=sum(len(steps)>1 for steps in batches.values())
    assert mixed==audit['counts']['mixed_step_batches'] and len(batches)==audit['batches']
    return old,mixed


def verify_history(root,plan):
    hist=read(root/'checks/history_42.json')
    audit=read(root/'checks/r08_eval_audit.json')
    check_fields(hist,status='PASS',episodes=2000,historical=audit,current_protocol=plan['protocol_sha256'])
    old,mixed=historical_reference(audit)
    details={ident(r):r for r in hist['details']}
    assert len(hist['details'])==2000 and details.keys()==old.keys()==EXPECTED
    moved,fields,by_suite=Counter(),Counter(),Counter()
    causes=Counter()
    with (root/'results/B0_42/episodes.jsonl').open() as f:
        for line in f:
            cur=json.loads(line)
            k=ident(cur)
            before=old[k]
            entry=details.pop(k)
            assert before['initial_state_sha256']==cur['initial_state_sha256']
            assert before['first_frame_sha256']==cur['first_frame_sha256']
            gpu,slot=(cur[n]!=before[n] for n in ('gpu','slot'))
            moved.update(dict(changed_gpu=int(gpu),changed_slot=int(slot),changed_either=int(gpu or slot)))
            diffs={n:dict(r08=before[n],r09=cur[n]) for n in HIST_FIELDS if cur[n]!=before[n]}
            check_fields(entry,assignment_r08=[before['gpu'],before['slot']],
                         assignment_r09=[cur['gpu'],cur['slot']],differences=diffs)
            if diffs:
                fields.update(diffs.keys())
                by_suite[k[0]]+=1
                diagnostic=entry['diagnosis']
                assert diagnostic['initial_state_equal']
                first=diagnostic['first_changed_event']
                assert first in ('command','rgb','terminal_only')
                causes[first]+=1
    assert not details
    assert dict(moved)==hist['assignment_changes'] and dict(fields)==hist['differences']
    changed=sum(by_suite.values())
    assert changed==hist['changed_episodes'] and dict(causes)==hist['trajectory_diagnosis']
    assert all(hist['changed_by_suite'].get(s,0)==by_suite[s] for s in SUITES)
    assert hist['mode']==('NEW_BASELINE' if changed else 'EXACT')
    checks=hist['rebase_checks']
    check_fields(checks,initial_states_equal=True,first_frames_equal=True,repeat_verified=True)
    if changed:
        # The synchronized four-slot waves have already been verified independently, including real repeats.
        assert hist['identical_protocol'] is False and checks['schedule_changed'] is True
        assert plan['protocol_sha256']!=audit['r08_protocol'] and mixed>0
        assert checks['repeat_verified'] and hist['status']=='PASS'
    return dict(mode=hist['mode'],episodes=2000,changed_episodes=changed,differences=dict(fields),
                assignment_changes=dict(moved),historical_mixed_batches=mixed,trajectory_diagnosis=dict(causes),
                initial_states_equal=True,first_frames_equal=True)


def verify(root=OUT, pending_b1=False):
    analysis = read(root/'checks/analysis.json')
    assert analysis['pending_b1'] == pending_b1
    check_fields(analysis['bootstrap'],seed=42,repeats=10000,suites=list(SUITES))
    check_fields(analysis['primary'],noise_seed=42,comparison='F-C',scope='all',alpha=.05)
    plan = read(root/'plans/waves.json')
    schedule = check_plan(plan)
    p = plan['protocol']
    assert p['tasks_sha256']==digest(root/'checks/eval_tasks.json')
    for file,sha in p['code'].items():
        assert digest(root/'src'/(file+'.py'))==sha, file
    assert len(p['repeat'])==len(set(p['repeat']))>0
    static = {k:plan[k] for k in ('protocol_sha256','topology_sha256')}
    assert analysis['protocol_sha256']==static['protocol_sha256']
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    weights = {'B0':BASE_SHA}
    for model in ('C','F'):
        weights[model]=digest(root/f'weights/{model}_ep3_merged.pt')
        check_fields(read(root/f'checks/merge_{model}.json'),status='PASS',sha256=weights[model])
    assert len(set(weights.values()))==3
    labels = {(r['suite'],r['task']):r['language'] for r in read(root/'checks/eval_tasks.json')['tasks']}
    assert set(labels)==set(itertools.product(SUITES, range(10)))
    path_b1 = root/'results/b1.json'
    b1 = None
    if not pending_b1:
        b1 = read(path_b1)
        check_fields(b1,**static)
        assert b1['uuid']==read(R05/'raw/devices.json')[str(b1['gpu'])]['visible']
        check_fields(b1, status='PASS', seed=42, cuda_graph=False, units='ms',
                     observations_sha256=digest(root/'checks/b1_inputs.npz'))
        with np.load(root/'checks/b1_inputs.npz',allow_pickle=False) as inputs:
            reference=read(root/'checks/repeat/B0_42/repeatA/wave_000.json')['rows']
            for marker,left,right in zip(reference,inputs['agentview'],inputs['wrist'],strict=True):
                assert marker['first_frame_sha256']==hashlib.sha256(left.tobytes()+right.tobytes()).hexdigest()
        assert set(b1['models'])==set(weights)
    records, diagnostics, latency, common = {}, {}, {}, {}
    sources = {}
    assert set((root/'results').glob('*/episodes.jsonl')) == {root/'results'/case/'episodes.jsonl' for case in CASES}
    previous=0
    for case in CASES:
        attempts=read(root/f'results/{case}/run.json')['attempts']
        launched=[int(Path(attempt).parent.name) for attempt in attempts]
        assert min(launched)>previous and len(set(launched))==len(launched)
        previous=max(launched)
        model,seed = case.split('_')
        signatures = dict(**static, model_sha256=weights[model], noise_sha256=NOISE[int(seed)])
        records[case], diagnostics[case], latency[case] = check_case(
            root,case,common,schedule,signatures,b1,pending_b1)
        sources[case] = digest(root/'results'/case/'episodes.jsonl')
    assert sources==analysis['episodes_sha256'] and set(common)==EXPECTED
    history = verify_history(root,plan)
    tables = derive(records,common,schedule,labels,diagnostics,latency)
    lengths = {name:compare_table(root,name,*data) for name,data in tables.items()}
    assert {k:digest(root/'results'/(k+'.csv')) for k in tables}==analysis['tables']
    output = dict(status='PASS', pending_b1=pending_b1, cases=list(CASES), episodes=sum(map(len,records.values())),
                  expected_per_case=2000, unique_keys=len(common), waves=3000, mismatched_state_or_frame=0,
                  boot_repeats=10000, boot_seed=42, mcnemar='exact binomial integer coefficients',
                  primary='F-C_42', history=history, tables=analysis['tables'], checked_rows=lengths, **static,
                  episodes_sha256=sources, weights=weights, noise_sha256=NOISE,
                  b1_sha256=None if pending_b1 else digest(path_b1),
                  provenance={str(path.relative_to(root)):digest(path) for path in
                              [root/'plans/waves.json',root/'checks/analysis.json',root/'checks/eval_tasks.json',
                               root/'checks/history_42.json', root/'checks/r08_eval_audit.json', *[root/f'results/{case}/spec.json' for case in CASES],
                               *[root/f'checks/repeat_{case}.json' for case in CASES],
                               *[root/f'results/{case}/run.json' for case in CASES]]})
    assert output['episodes']==12000
    save(root/'checks/stats_validation.json',output)
    print('Independent replay PASS', lengths)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    verify(pending_b1=parser.parse_args().pending_b1)
