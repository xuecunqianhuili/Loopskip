"""R10F complete-case paired analysis. Reads all eight sets of episode-level records."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from common import OUT, SUITES, read, digest, save, canonical

MODELS = ('F3', 'F5', 'C3', 'C5')
PAIRS = (('F5','F3'),('F5','C5'),('C5','C3'),('F5','C3'),('F3','C3'))
SEEDS = (42, 43)
GROUPS = ('Spatial', 'Object', 'Goal', 'Long')
CONDITIONS = ('X_only', 'Y_only', 'both_success', 'both_failure')
TASKS = tuple(itertools.product(SUITES, range(10)))
KEYS = tuple((s, t, i) for s, t in TASKS for i in range(50))
SCOPES = dict(all=list(range(40)), first_three=list(range(30)),
              **{s: list(range(i * 10, i * 10 + 10)) for i, s in enumerate(GROUPS)},
              Long_2_4_6_8=[32, 34, 36, 38])
B1_FIELDS = ('total', 'model', 'preprocess', 'vae', 'vision', 'action', 'postprocess')


def save_table(path, rows):
    assert rows, path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            assert set(row) == set(rows[0])
            writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def percentiles(name, numbers):
    a = np.asarray(numbers, dtype=np.float64)
    assert a.ndim == 1 and len(a) > 0 and np.isfinite(a).all() and (a >= 0).all()
    p50, p95 = np.percentile(a, [50, 95], method='linear')
    return {name+'_mean_ms': a.mean(), name+'_p50_ms': p50, name+'_p95_ms': p95}


def long_metrics(commands):
    arr = np.asarray(commands[:100], dtype='<f4').astype(np.float64)
    assert arr.ndim == 2 and arr.shape[1] == 7 and len(arr) >= 9 and np.isfinite(arr).all()
    boundary = np.arange(1, len(arr)) % 8 == 0
    squared = np.square(np.diff(arr[:, :6], axis=0))
    return dict(observed=len(arr), boundary_mse=squared[boundary].mean(),
                inside_mse=squared[~boundary].mean(), switches=int(np.count_nonzero(np.diff(arr[:, 6]))))


def collect(root, case, seed, model, plan, anchors, behavior, device_rows):
    devices={t['gpu']:t for t in plan['protocol']['topology']}
    schedule=plan['protocol']['waves']
    seen={}
    path = root / 'results' / case
    run = read(path/'run.json')
    assert (run['protocol_sha256'], run['topology_sha256']) == (plan['protocol_sha256'], plan['topology_sha256'])
    assert run['episodes']==2000 and run['waves']==500 and run['episodes_sha256']==digest(path/'episodes.jsonl')
    assert type(run['reused']) is bool and (model.endswith('3') or not run['reused'])
    assert run['model']==model and run['noise_seed']==seed and run['case']==case and run['env_seed']==42
    records, requests, batches, positions = {}, [], {}, set()
    with (path/'episodes.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            k = (r['suite'], r['task_id'], r['episode'])
            assert k not in records, (case, 'duplicate', k)
            assert (r['case'], r['noise_seed'], r['env_seed'], r['model']) == (case, seed, 42, model)
            assert all(r[x] == run[x] for x in ('protocol_sha256','topology_sha256','noise_sha256','model_sha256'))
            wave=schedule[r['wave']]
            assert (r['gpu'],r['worker'])==(wave['gpu'],wave['worker'])
            logical=devices[r['gpu']]
            assert all(r[f]==v for f,v in logical.items())
            physical=r.get('physical',logical)
            number=physical['gpu']
            assert type(number)==int and number in devices
            key=physical['worker']
            assert type(key)==int and key==number or isinstance(key,str) and re.fullmatch(str(number)+r'\.[1-9][0-9]*',key)
            assert physical==dict(devices[number],worker=key)
            assert not run['reused'] or 'physical' not in r
            receipt=dict(case=case,wave=r['wave'],mode='dynamic' if 'physical' in r else 'fixed',
                migrated=logical['gpu']!=physical['gpu'],**{'logical_'+k:v for k,v in logical.items()},
                **{'physical_'+k:v for k,v in physical.items()})
            assert seen.setdefault(r['wave'],receipt)==receipt
            state = np.asarray(r['initial_state'], dtype='<f8').tobytes()
            assert hashlib.sha256(state).hexdigest() == r['initial_state_sha256']
            assert r['first_frame_sha256'] == r['rgb_sha256'][0]
            anchor = (state, r['first_frame_sha256'], r['gpu'], r['worker'], r['slot'], r['wave'])
            assert anchors.setdefault(k, anchor) == anchor, (case, k, 'initial state/frame/topology')
            assert type(r['success']) is bool and r['terminal'] == ('success' if r['success'] else 'timeout')
            assert len(r['request_ms']) == len(r['batch_ms']) == r['requests'] == math.ceil(r['steps']/8)
            assert (r['wave'],r['slot']) not in positions
            positions.add((r['wave'], r['slot']))
            requests.extend(r['request_ms'])
            for j, t in enumerate(r['batch_ms']):
                assert batches.setdefault((r['wave'], j), t) == t
            times = dict(episode_s=None, planning_s=math.fsum(r['request_ms'])*.001, requests=r['requests'],
                         steps=r['steps'], calls=None)
            if not run['reused']:
                times.update(episode_s=r['episode_s'], planning_s=r['planning_s'])
                assert len(r['call_trace'])==r['requests'] and r['episode_s']>=r['planning_s']>0
                times['calls']={field:sum(p[field] for p in r['call_trace'])
                    for field in ('video_rounds','action_rounds','velocity_calls','video_depth','action_blocks')}
            times['physical_gpu']=physical['gpu']
            records[k] = (int(r['success']), r['action_sha256'], times)
            if k[0] == SUITES[-1]:
                behavior.append(dict(case=case, task_id=k[1], episode=k[2], **long_metrics(r['commands'])))
    missing, extra = set(KEYS) - records.keys(), records.keys() - set(KEYS)
    assert not missing and not extra, (case, 'missing', sorted(missing), 'extra', sorted(extra))
    assert positions == set(itertools.product(range(500), range(4)))
    assert set(seen)==set(range(500))
    device_rows.extend(seen[i] for i in sorted(seen))
    wall = float(run['wall_s'])
    elapsed = float(run['full_elapsed_s'])
    assert elapsed > 0 and wall > 0 and len(requests) <= 4 * len(batches)
    latency = dict(case=case, reused=run['reused'], wall_s=wall,
                   downtime_s=max(0.,elapsed-wall),
                   episode_mean_s='NA' if run['reused'] else np.mean([r[2]['episode_s'] for r in records.values()]),
                   planning_mean_s=np.mean([r[2]['planning_s'] for r in records.values()]), episodes_per_hour=7200000 / wall, batches=len(batches),
                   full_elapsed_s=elapsed, full_episodes_per_hour=7200000 / elapsed,
                   requests=len(requests), mean_requests=len(requests)/2000,
                   padding_fraction=1-len(requests)/(4*len(batches)), peak_GiB=run['peak_GiB'],
                   **percentiles('batch', list(batches.values())), **percentiles('request', requests))
    return records, latency


def bootstrap(values):
    """Use identical resampled keys for all policy outcomes AND cross-noise flip indicators."""
    rng = np.random.default_rng(42)
    replicas = {k:np.empty((40,10000), dtype=np.int16) for k in values}
    for t in range(40):
        draw = rng.integers(0,50,size=(10000,50))
        for k,v in values.items():
            replicas[k][t] = v[t,draw].sum(axis=1)
    return replicas


def contrast(data, boot_delta, tasks):
    n = len(tasks)*50
    lo, hi = np.percentile(boot_delta[tasks].sum(axis=0)*100./n, [2.5,97.5],method='linear')
    net = int(data[tasks].sum())
    return dict(n=n,net=net,delta_pp=100*net/n,ci95_lo_pp=lo,ci95_hi_pp=hi)


def compare(x,y,boot_delta,tasks,flip=False):
    change = contrast(x-y,boot_delta,tasks)
    a,b=x[tasks].astype(bool),y[tasks].astype(bool)
    w,l=int((a & ~b).sum()),int((b & ~a).sum())
    p=binomtest(w,w+l,p=.5,alternative='two-sided').pvalue if w+l else 1.
    event='flip' if flip else 'success'
    other='no_flip' if flip else 'failure'
    return dict(**{event+'_X':int(a.sum()),event+'_Y':int(b.sum()),'both_'+event:int((a & b).sum()),
                  'both_'+other:int((~a & ~b).sum())}, W=w,L=l,discordant=w+l,mcnemar_p=p,**change)


def task_time(case,model,seed,reused,t,desc,v):
    suite,task=TASKS[t]
    n=len(v)
    assert n==50
    successes=int(sum(r[0] for r in v))
    seconds=np.array([r[2]['episode_s'] for r in v])
    plan=np.array([r[2]['planning_s'] for r in v])
    request_count=sum(r[2]['requests'] for r in v)
    calls={f:sum(r[2]['calls'][f] for r in v) for f in v[0][2]['calls']} if not reused else {}
    return dict(case=case, model=model, noise_seed=seed, reused=reused, suite=suite,task_id=task,instruction=desc,
            n=n,successes=successes,success_pct=successes*100/n,
            episode_mean_s='NA' if reused else seconds.mean(),
            episode_p50_s='NA' if reused else np.percentile(seconds,50),
            episode_p95_s='NA' if reused else np.percentile(seconds,95),
            planning_mean_s=plan.mean(),request_mean_ms=plan.sum()*1000/request_count,
            success_episode_mean_s='NA' if reused or not successes else np.mean([r[2]['episode_s'] for r in v if r[0]]),
            success_n=successes,steps_mean=np.mean([r[2]['steps'] for r in v]),requests_mean=request_count/n,
            Kv_mean='NA' if reused else calls['video_rounds']/request_count,
            Ka_mean='NA' if reused else calls['action_rounds']/calls['velocity_calls'],
            N_mean='NA' if reused else calls['velocity_calls']/request_count,
            **{f+'_per_episode':'NA' if reused else calls[f]/n for f in
               ('video_rounds','action_rounds','velocity_calls','video_depth','action_blocks')})


def paired_time(keys, x, y):
    both=[k for k in keys if x[k][0] and y[k][0]]
    time=dict(n=len(keys),both_success=len(both))
    for metric in ('episode','planning'):
        a,b=([v[k][2][metric+'_s'] for k in both] for v in (x,y))
        time[metric+'_X_mean_s']=np.mean(a) if a and None not in a else 'NA'
        time[metric+'_Y_mean_s']=np.mean(b) if b and None not in b else 'NA'
        time[metric+'_paired_delta_s']=np.mean(np.subtract(a,b)) if a and None not in a+b else 'NA'
    return time


def outcome(x,y):
    return ('both_success' if y else 'X_only') if x else ('Y_only' if y else 'both_failure')


def transition_label(a,b):
    if a in CONDITIONS[:2]:
        return ('same_direction' if a==b else 'reversed') if b in CONDITIONS[:2] else 'flattened'
    return 'new_disagreement' if b in CONDITIONS[:2] else 'tied_both_seeds'


def generate(root=OUT,pending_b1=False):
    plan=read(root/'plans/waves.json')
    assert canonical(plan['protocol'])==plan['protocol_sha256']
    assert canonical(plan['protocol']['topology'])==plan['topology_sha256']
    labels={(r['suite'],r['task']):r['language'] for r in read(root/'checks/eval_tasks.json')['tasks']}
    assert set(labels)==set(TASKS)
    results=root/'results'
    b1=None if pending_b1 else read(results/'b1.json')
    tables={name:[] for name in ('summary','paired','per_task','per_task_time','historical_per_task_time',
        'paired_time','transition','noise_stability','flip_comparison','interaction','latency','index','long_first100','wave_devices')}
    anchors, rows, values, files = {}, {}, {}, {}
    for seed,model in itertools.product(SEEDS,MODELS):
        case=f'{model}_{seed}'
        files[case]=digest(results/case/'episodes.jsonl')
        current,latency=collect(root,case,seed,model,plan,anchors,tables['long_first100'],tables['wave_devices'])
        rows[case]=current
        scores=values[case]=np.array([current[k][0] for k in KEYS], dtype=np.int8).reshape(40,50)
        long=[r for r in tables['long_first100'] if r['case']==case]
        assert len(long)==500
        score=int(scores.sum())
        tables['summary'].append(dict(case=case,model=model,noise_seed=seed,reused=latency['reused'],n=2000,
            successes=score,success_pct=score/20.,gap_1950=1950-score,gap_1970=1970-score,
            **{g:int(scores[ix].sum()) for g,ix in SCOPES.items() if g!='all'},
            long_short=sum(r['observed']<100 for r in long),
            **{'long_'+f:np.mean([r[f] for r in long]) for f in ('boundary_mse','inside_mse','switches')}))
        latency['B1_status']='PENDING' if pending_b1 else ('EXCLUSIVE' if b1['exclusive'] else 'SHARED')
        latency['B1_samples']=0 if pending_b1 else len(b1['models'][model]['total_ms'])
        for component in B1_FIELDS:
            prefix='B1_'+component
            if pending_b1:
                latency.update({prefix+'_'+p+'_ms':'NA' for p in ('mean','p50','p95')})
            else:
                latency.update(percentiles(prefix,b1['models'][model][component+'_ms']))
        tables['latency'].append(latency)
        for t,task in enumerate(TASKS):
            v=[current[k] for k in KEYS[t*50:t*50+50]]
            table='per_task_time' if model.endswith('5') else 'historical_per_task_time'
            tables[table].append(task_time(case,model,seed,latency['reused'],t,labels[task],v))
    for m in MODELS:
        values[m+'_flip']=values[m+'_42'] ^ values[m+'_43']
    boot=bootstrap(values)
    scopes={name:dict(scope=name,suite='ALL',task_id='ALL',instruction='ALL') for name in SCOPES}
    scope_ix=dict(SCOPES)
    for i,(suite,t) in enumerate(TASKS):
        scopes[i]=dict(scope='task',suite=suite,task_id=t,instruction=labels[suite,t])
        scope_ix[i]=[i]
    for seed in SEEDS:
        def effect(v):
            return (v[f'F5_{seed}']-v[f'F3_{seed}'])-(v[f'C5_{seed}']-v[f'C3_{seed}'])
        data_D,boot_D=effect(values),effect(boot)
        for name,ix in scope_ix.items():
            tables['interaction'].append(dict(noise_seed=seed,**scopes[name],**contrast(data_D,boot_D,ix)))
        for x,y in PAIRS:
            a,b=f'{x}_{seed}',f'{y}_{seed}'
            delta=boot[a]-boot[b]
            pair=dict(noise_seed=seed,comparison=x+'-'+y)
            for name,ix in scope_ix.items():
                result=compare(values[a],values[b],delta,ix)
                if name in SCOPES:
                    tables['paired'].append(dict(**pair,scope=name,**result))
                else:
                    tables['per_task'].append(dict(**pair,**scopes[name],**result))
                keys=[k for i in ix for k in KEYS[i*50:i*50+50]]
                tables['paired_time'].append(dict(**pair,**scopes[name],**paired_time(keys,rows[a],rows[b])))
    for scope,ix in SCOPES.items():
        both={}
        for m in MODELS:
            x,y=(values[f'{m}_{s}'][ix] for s in SEEDS)
            flips=int((x ^ y).sum())
            both[m]=int((x & y).sum())
            tables['noise_stability'].append(dict(scope=scope, model=m, n=x.size,
                abs_score_gap=abs(int(x.sum()-y.sum())),both_success=both[m],only_42=int((x>y).sum()),
                only_43=int((y>x).sum()),both_failure=int(((x+y)==0).sum()),flips=flips,flip_pct=100*flips/x.size))
        for y in ('F3','C5','C3'):
            a,b='F5_flip',y+'_flip'
            tables['flip_comparison'].append(dict(scope=scope,comparison='F5-'+y,dual_success_X=both['F5'],
                dual_success_Y=both[y],dual_success_net=both['F5']-both[y],
                **compare(values[a],values[b],boot[a]-boot[b],ix,flip=True)))
    for k in KEYS:
        state,frame,gpu,worker,slot,wave=anchors[k]
        row=dict(suite=k[0],task_id=k[1],episode=k[2],initial_state_sha256=hashlib.sha256(state).hexdigest(),
            first_frame_sha256=frame,gpu=gpu,worker=worker,wave=wave,slot=slot)
        for case,r in rows.items():
            row[case],row[case+'_action_sha256']=r[k][:2]
            row[case+'_physical_gpu']=r[k][2]['physical_gpu']
        for m in MODELS:
            row[m+'_flip']=row[m+'_42'] ^ row[m+'_43']
        for seed in SEEDS:
            row[f'D_{seed}']=row[f'F5_{seed}']-row[f'F3_{seed}']-row[f'C5_{seed}']+row[f'C3_{seed}']
        for x,y in PAIRS[:2]:
            prefix=x+'-'+y
            a,b=(outcome(row[f'{x}_{n}'],row[f'{y}_{n}']) for n in SEEDS)
            row[prefix+'_42'],row[prefix+'_43'],row[prefix+'_transition']=a,b,transition_label(a,b)
        tables['index'].append(row)
    for x,y in PAIRS[:2]:
        prefix=x+'-'+y
        for scope,ix in SCOPES.items():
            counts=Counter((r[prefix+'_42'],r[prefix+'_43']) for i,r in enumerate(tables['index']) if i//50 in ix)
            for a,b in itertools.product(CONDITIONS,repeat=2):
                tables['transition'].append(dict(comparison=prefix,scope=scope,state_42=a,state_43=b,
                    transition=transition_label(a,b),n=counts[a,b]))
    tables['long_first100'].sort(key=lambda r:(r['case'],r['task_id'],r['episode']))
    for name,records in tables.items():
        save_table(results/(name+'.csv'),records)
    record=dict(episodes_sha256=files,protocol_sha256=plan['protocol_sha256'],
            bootstrap=dict(statistic='percentage point differences, including D and flip indicators',
                repeats=10000,seed=42,draws='PCG64 per task in suite order, then task ID, 10000x50 int64, common to all models and seeds',
                interval='percentile 2.5,97.5, linear',suites=list(SUITES)),
            primary=dict(noise_seed=42,comparison='F5-F3',scope='all',alpha=.05,test='two-sided exact McNemar'),
            pending_b1=pending_b1,tables={k:digest(results/(k+'.csv')) for k in tables})
    device_plan=root/'plans/dynamic.json'
    record.update(dynamic_plan_sha256=digest(device_plan) if device_plan.exists() else None,
                  generator_sha256=digest(__file__),topology_sha256=plan['topology_sha256'],
            b1_sha256=None if pending_b1 else digest(results/'b1.json'),reused={r['case']:r['reused'] for r in tables['summary']})
    save(root/'checks/analysis.json',record)
    print('R10F complete-case analysis',{k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pending-b1',action='store_true')
    generate(pending_b1=parser.parse_args().pending_b1)
