"""Compare the published tables with the independent formal wave audit and B1 clocks.

Run after histb, aggregateb and verify_waves --stage formal --seal. This checker
does not call a worker or open any raw simulator wave, and never writes results.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import itertools
import math
from pathlib import Path

import numpy as np

from common import canonical, digest, read
from protocol09 import atomic

D = Path(__file__).resolve().parents[1]
if not __debug__ or D.name != 'R21B' or Path.cwd() != D:
    raise RuntimeError('Run in R21B with assertions enabled')
OUT = D/'results'
CASES = ('Adaptive','Shuffle')
HISTORY = ('R17','BS2-42','R21','F60')
TIERS = (39,42,45)
LONG = 'libero_10'
COUNTS = ('n39','n42','n45')
FREQ = ('p39','p42','p45')
TABLES = {'episodes','requests','batches','tasks','by_suite','paired','pairs_by_episode'}


def records(name):
    with (OUT/(name+'.csv')).open(newline='', encoding='utf-8') as f:
        yield from csv.DictReader(f)


def same(a,b):
    assert math.isfinite(float(a)) and math.isfinite(float(b))
    assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-11), (a,b)


def check_lock():
    deploy = read(D/'plans/deployment.json')
    run = read(D/'plans/run.json')
    assert deploy == read(D/'weights/router.json')
    assert deploy['signature'] == canonical({k:v for k,v in deploy.items() if k!='signature'})
    assert deploy['router_sha256'] == digest(D/'weights/router.pt')
    assert run['signature'] == canonical(run['spec']) and run['spec']['deployment'] == deploy['signature']
    assert run['spec']['evidence'] == canonical(read(D/'checks/reload.json'))
    assert set(run['spec']['inference']) == set(CASES)
    for name,meta in run['spec']['inference'].items():
        assert meta['signature_sha256'] == canonical({k:v for k,v in meta.items() if k!='signature_sha256'})
        assert meta['case']==name and meta['split_name']=='formal'
        assert meta['deployment_sha256'] == canonical(deploy)
        assert meta['deployment']==deploy['signature']
        assert all(meta[k]==deploy[k] for k in ('counts','eta','router_sha256'))
    counts = deploy['dev_counts']
    assert len(counts)==3 and sum(counts)>0 and min(counts)>=0
    same(sum(n*b for n,b in zip(counts,TIERS))/sum(counts), deploy['dev_mean'])
    ideal = [Fraction(n*10000,sum(counts)) for n in counts]
    deck = list(map(int,ideal))
    for i in sorted(range(3),key=lambda i:(deck[i]-ideal[i],i))[:10000-sum(deck)]:
        deck[i]+=1
    assert deck==deploy['counts']
    return deploy,run['spec']['inference']


def check_cost(z,name):
    n = z['requests']
    episodes = z['verified'] if name in HISTORY else z['episodes']
    assert 0 <= z['long'] <= z['success'] <= episodes <= 2000
    if not n:
        assert name in HISTORY and not episodes and z['gaps']
        return
    counts = [z[k] for k in COUNTS]
    assert n>=episodes>0
    if name=='F60':
        assert sum(counts)==0 and z['logical_calls']==60*n
    else:
        assert sum(counts)==n and z['logical_calls']==42*n+3*(counts[-1]-counts[0])
        if name in ('R17','BS2-42'):
            assert counts==[0,n,0]
    for freq,count in zip(FREQ,counts):
        same(z[freq],count/n)
    same(z['mean_cost'],z['logical_calls']/n)
    same(z['mean_episode_calls'],z['logical_calls']/episodes)
    same(z['mean_batch_calls'],z['physical_calls']/z['batches'])
    same(z['slot_utilization'],n/(4*z['batches']))
    assert z['batches']<=n<=4*z['batches']


def check_margin(summary):
    a,b = (summary[k] for k in CASES)
    x,y = [Fraction(z['logical_calls'],z['requests'])-42 for z in (a,b)]
    freqs = [Fraction(a[k],a['requests'])-Fraction(b[k],b['requests']) for k in COUNTS]
    ok = [abs(v)<=Fraction(1,10) for v in (x,y,x-y)]
    ok.append(all(abs(f)<=Fraction(1,50) for f in freqs))
    match = summary['budget_match']
    for k,expected in zip(('adaptive_R17_ok','shuffle_R17_ok','mean_diff_ok','tier_diff_ok'),ok):
        assert match[k] == expected
    assert match['adaptive_shuffle_ok']==all(ok)
    for k,v in zip(('delta_R17','shuffle_delta_R17','delta_Shuffle'),(x,y,x-y)):
        same(match[k],v)
    for actual,f in zip(match['tier_delta_Shuffle_pp'],freqs,strict=True):
        same(actual,100*f)


def group_check(rows,z):
    n = len(rows)
    requests = sum(int(r['requests']) for r in rows)
    calls = sum(int(r['logical_calls']) for r in rows)
    switches = sum(int(r['switches']) for r in rows)
    steps = sum(int(r['steps']) for r in rows)
    wins = sum(r['success']=='True' for r in rows)
    elapsed = [float(r['episode_s']) for r in rows]
    planning = math.fsum(float(r['planning_s']) for r in rows)
    counts = [sum(int(r[k]) for r in rows) for k in COUNTS]
    assert sum(counts)==requests and calls==sum(b*x for b,x in zip(TIERS,counts))
    expected = dict(n=n,success=wins,success_rate=wins/n,timeout=n-wins,
        requests=requests,mean_requests=requests/n,control_steps=steps,mean_steps=steps/n,
        planning_s=planning,mean_planning_s=planning/n,mean_episode_s=math.fsum(elapsed)/n,
        p95_episode_s=float(np.quantile(elapsed,.95)),
        wall_with_reset_s=math.fsum(float(r['wall_s']) for r in rows)/n,
        logical_calls=calls,mean_cost=calls/requests,mean_episode_calls=calls/n,
        switches=switches,adjacent=requests-n,switch_rate=switches/max(requests-n,1),
        switch_episodes=sum(int(r['switches'])>0 for r in rows),distinct_tiers=sum(x>0 for x in counts))
    expected.update(zip(COUNTS,counts))
    expected.update(zip(FREQ,[x/requests for x in counts]))
    for k,v in expected.items():
        same(z[k],v)


def check_tables(summary,independent,proof,meta):
    tasks = {(r['suite'],int(r['task_id'])):r for r in records('tasks')}
    assert len(tasks)==40 and sum(1 for _ in records('tasks'))==40
    suites = {(r['case'],r['suite']):r for r in summary['by_suite']}
    assert len(suites)==len(summary['by_suite'])==8
    assert list(records('by_suite'))==[{k:str(v) for k,v in r.items()} for r in summary['by_suite']]
    episodes = defaultdict(list)
    for r in records('episodes'):
        c = r['case']
        assert c in CASES and r['signature_sha256']==meta[c]['signature_sha256']
        assert r['deployment_sha256']==meta[c]['deployment_sha256']
        seq = list(map(int,r['tier_sequence'].split()))
        assert len(seq)==int(r['requests'])==(int(r['steps'])+7)//8
        assert sum(seq)==int(r['logical_calls']) and set(seq)<=set(TIERS)
        assert all(seq.count(k)==int(r[f'n{k}']) for k in TIERS)
        assert int(r['switches'])==sum(a!=b for a,b in zip(seq,seq[1:]))
        same(r['mean_cost'],sum(seq)/len(seq))
        assert r['success'] in ('True','False')
        assert r['terminal']==('success' if r['success']=='True' else 'timeout')
        episodes[c].append(r)
    assert set(episodes)==set(CASES)
    for c in CASES:
        z = summary[c]
        check_cost(z,c)
        observed = independent['cases'][c]
        receipt = proof['cases'][c]
        assert observed['wave_ids']==list(range(500)) and observed['waves']==500
        assert observed['signature_sha256']==meta[c]['signature_sha256']
        assert observed['deployment']==meta[c]['deployment'] and receipt['signature']==meta[c]
        assert receipt['per_wave_sha256']==observed['per_wave_sha256']
        assert len(receipt['per_wave_sha256'])==500
        assert z['n']==z['episodes']==len(episodes[c])==2000 and z['long_n']==500
        assert z['long']==sum(r['success']=='True' for r in episodes[c] if r['suite']==LONG)
        for k,v in observed.items():
            if k in z and v is not None:
                same(z[k],v)
        for k,v in receipt.items():
            if k not in ('per_wave_sha256','signature'):
                assert z[k]==v
        assert z['control_steps']==observed['steps']
        assert {k:v for k,v in observed['batch_hist'].items() if v}==z['physical_histogram']
        assert sum(int(k)*n for k,n in z['physical_histogram'].items())==z['physical_calls']
        assert sum(int(k)*n for k,n in z['active_histogram'].items())==z['requests']
        group_check(episodes[c],z)
        by_task = defaultdict(list)
        by_suite = defaultdict(list)
        for row in episodes[c]:
            by_task[row['suite'],int(row['task_id'])].append(row)
            by_suite[row['suite']].append(row)
        assert set(by_task)==set(tasks) and len(by_suite)==4
        for suite,rows in by_suite.items():
            assert len(rows)==500
            group_check(rows,suites[c,suite])
        varying = switching = 0
        for (suite,task),rows in by_task.items():
            assert sorted(int(r['episode']) for r in rows)==list(range(50))
            t = {k[len(c)+1:]:v for k,v in tasks[suite,task].items() if k.startswith(c+'_')}
            group_check(rows,t)
            expected = observed['tasks'][f'{suite}/{task}']
            for k,v in expected.items():
                field = {'steps':'control_steps','episodes':'n'}.get(k,k)
                if field in t and v is not None:
                    same(t[field],v)
            varies = int(t['distinct_tiers'])>1
            assert t['varies']==str(varies)
            varying+=varies
            switching+=int(t['switches'])>0
        assert z['varying_tasks']==varying and z['switching_tasks']==switching


def check_pairs(summary,independent):
    observed = {(r['baseline'],r['scope']):r for r in independent['pairs']}
    assert set(observed)==set(itertools.product((*HISTORY,'Shuffle'),('all','Long')))
    assert len(observed)==len(independent['pairs'])==10
    reported = {(r['baseline'],r['scope']):r for r in summary['pairs']}
    assert len(reported)==len(summary['pairs']) and set(reported)<=set(observed)
    assert list(records('paired'))==[{k:str(v) for k,v in r.items()} for r in summary['pairs']]
    gaps = Counter()
    for gap in summary['pair_gaps']:
        name = gap['baseline']
        gaps[name,'all']+=1
        if gap['episode_key'][0]==LONG:
            gaps[name,'Long']+=1
    covered = []
    for (name,scope),r in observed.items():
        n = 2000 if scope=='all' else 500
        assert r['case']=='Adaptive' and r['case_n']==n
        assert n-r['n']==gaps[name,scope]==r['case_only']+len(r['mismatches'])
        if r['n']!=n:
            assert (name,scope) not in reported
            continue
        z = reported[name,scope]
        for k,v in z.items():
            if k in ('baseline','scope'):
                assert v==r[k]
            else:
                same(v,r[k])
        base = summary[name] if name in CASES else summary['history'][name]
        field = 'success' if scope=='all' else 'long'
        assert z['net']==z['W']-z['L']==summary['Adaptive'][field]-base[field]
        assert z['n']==z['common_success']+z['common_failure']+z['W']+z['L']
        covered.append(z)
    return covered


def check_timing(deploy):
    path = OUT/'latency.json'
    if not path.exists():
        return None
    lat = read(path)
    proto = lat['protocol']
    assert lat['status']=='PASS' and proto['stage']=='formal' and canonical(proto)==lat['signature']
    assert (proto['rounds'],proto['warmup'],proto['seed'],proto['bootstrap'])==(120,20,42,20000)
    assert set(proto['cases'])==set(lat['cases'])==set(CASES+HISTORY)
    for c in CASES:
        config = proto['configs'][c]
        assert config=={k:deploy[k] for k in ('signature','router_sha256','eta','counts')}
    for name,h in lat['tables'].items():
        assert digest(OUT/name)==h
    samples = defaultdict(dict)
    inputs = defaultdict(set)
    order = defaultdict(list)
    for row in records('b1_samples'):
        case = row['case']
        j = int(row['round'])
        assert case in lat['cases'] and j not in samples[case]
        assert int(row['gpu'])==lat['gpu'] and row['uuid']==lat['uuid']
        assert row['noise_sha256']==proto['noise']
        elapsed = (int(row['end_ns'])-int(row['start_ns']))/1_000_000.
        assert elapsed>0
        same(row['ms'],elapsed)
        samples[case][j]=elapsed
        inputs[j].add((row['suite'],int(row['task_id']),int(row['episode']),row['input_sha256']))
        order[j].append(case)
    assert set(samples)==set(lat['cases']) and set(inputs)==set(range(120))
    assert all(len(v)==1 for v in inputs.values())
    keys = {next(iter(v))[:3] for v in inputs.values()}
    assert len(keys)==120 and {k[2] for k in keys}=={0,17,34}
    assert Counter(k[:2] for k in keys)=={k[:2]:3 for k in keys}
    assert all(order[j]==order[j-1][::-1] for j in range(1,120,2))
    times = {c:np.array([d[j] for j in range(120)]) for c,d in samples.items()}
    for c,x in times.items():
        z = lat['cases'][c]
        assert z['n']==120
        same(z['mean_ms'],x.mean())
        same(z['p50_ms'],np.median(x))
        same(z['p95_ms'],np.quantile(x,.95))
        for ref,y in times.items():
            if c!=ref:
                pair = lat['extra'][c][ref]
                same(pair['mean_ms'],(x-y).mean())
                same(pair['ratio'],y.mean()/x.mean())
                same(pair['saving_pct'],100*(1-x.mean()/y.mean()))
    return lat


def check(readonly=False):
    deploy,meta = check_lock()
    independent = read(D/'checks/independent_formal.json')
    proof = read(D/'checks/waves_audit.json')
    summary = read(OUT/'summary.json')
    history = read(D/'checks/history.json')
    assert independent['status']==proof['status']=='PASS' and independent['stage']=='formal'
    assert independent['verifier_sha256']==digest(D/'src/verify_waves.py')
    assert independent['schedule_sha256']==meta['Adaptive']['protocol_sha256']
    assert set(proof['cases'])==set(independent['cases'])==set(CASES)
    assert proof['episodes']==4000 and proof['waves']==1000
    assert proof['history']==digest(D/'checks/history.json')
    assert proof['repeat']==digest(D/'checks/repeat.json')
    assert proof['pair_gaps']==len(summary['pair_gaps'])
    assert set(proof['outputs'])==TABLES
    for k,h in proof['outputs'].items():
        assert digest(OUT/(k+'.csv'))==h
    assert summary['deployment_sha256']==digest(D/'plans/deployment.json')
    assert set(history)==set(summary['history'])==set(independent['references'])==set(HISTORY)
    for c,details in history.items():
        z = summary['history'][c]
        assert z=={k:v for k,v in details.items() if k!='raw'}
        assert z['rows_sha256']==digest(D/f'review/{c}.json')
        assert all(z[k]==v for k,v in independent['references'][c].items())
        assert z['verified']+4*len(z['gaps'])==2000
        check_cost(z,c)
    check_tables(summary,independent,proof,meta)
    check_margin(summary)
    pairs = check_pairs(summary,independent)
    lat = check_timing(deploy)
    names = ('plans/deployment.json','plans/run.json','checks/history.json',
             'checks/independent_formal.json','checks/waves_audit.json','results/summary.json',
             'src/aggregateb.py','src/verify_waves.py','src/crosscheck.py')
    if lat is not None:
        names+=('results/latency.json',)
    rows = {}
    for c in CASES+HISTORY:
        z = summary[c] if c in CASES else summary['history'][c]
        row = {k:z[k] for k in ('success','long','requests','logical_calls','mean_cost',
                                  'mean_episode_calls','batches','physical_calls',
                                  'mean_batch_calls','slot_utilization',*COUNTS,*FREQ)}
        row.update(episodes=z['episodes'] if c in CASES else z['verified'],
                   b1_ms=lat['cases'][c]['mean_ms'] if lat else None)
        rows[c]=row
    result = dict(status='PASS',timing='PASS' if lat else 'B1_PENDING',cases=rows,
                  pairs=pairs,pair_gaps=len(summary['pair_gaps']),budget_match=summary['budget_match'],
                  deployment=deploy['signature'],files={k:digest(D/k) for k in names})
    # The pending proof and completed proof are distinct immutable artifacts.
    path = D/'checks'/('crosscheck.json' if lat else 'crosscheck_pending.json')
    if not readonly:
        atomic(path,result)
    assert read(path)==result,path
    print('PASS',path,result['timing'],len(pairs),'full-scope paired comparisons',flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readonly',action='store_true')
    check(parser.parse_args().readonly)
