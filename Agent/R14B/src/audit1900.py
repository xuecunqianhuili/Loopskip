"""Independent CPU audit of the closed-loop subset admitted by the signed R14B report."""
import argparse
import csv
import fcntl
import hashlib
import io
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1]
R, C, P = D/'results', D/'checks', D/'plans'
A, F = D.parent/'R14A_F5', D.parent/'R10F'
REUSED = {'F150':(F,'F5_42'), 'F36':(A,'F36'), 'L30':(A,'L30')}
COMPARE = [('P90-B','U90'), ('P90-B','F150'), ('U90','F150'), ('F60','F150')]
LABELS = ['Spatial','Object','Goal','Long']
SUITES = ['libero_spatial','libero_object','libero_goal','libero_10']
TASKS = list(itertools.product(SUITES, range(10)))
KEYS = [(*t,i) for t in TASKS for i in range(50)]
SCOPES = {'all':list(range(40)), **{s:list(range(i*10,i*10+10)) for i,s in enumerate(LABELS)},
          'Long2468':[32,34,36,38], **{f'{LABELS[i//10]}_{i%10}':[i] for i in range(40)}}
ADMIT, OUT, PAIRS = C/'rev_stats.json', C/'closed_1900.json', R/'paired_1900.csv'
LOCKED = '852e4292ef0db7211d29901270c0008de5a704c7dd7e77653997a13aa8a33138'
SEED, DRAWS = 1420261224, 10000
assert __debug__, 'Enable assertions for this audit'


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    acc = hashlib.sha256()
    with path.open('rb') as fp:
        for b in iter(lambda: fp.read(2**20), b''):
            acc.update(b)
    return acc.hexdigest()


def canonical(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False).encode())


def publish(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('xb') as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    assert temp.read_bytes() == data
    os.replace(temp,path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check(row, **fields):
    for k, value in fields.items():
        v = row[k]
        if isinstance(value, (float, np.floating)):
            assert math.isclose(float(v),value,rel_tol=1e-11,abs_tol=1e-11), (k,v,value)
        elif isinstance(value, Decimal):
            assert abs(Decimal(v)-value) <= value*Decimal('1e-20'), (k,v,value)
        else:
            assert str(v) == str(value), (k,v,value)


def key(row):
    return (row['suite'], int(row['task_id']), int(row['episode']))


def full_mask(name, calls):
    # Slots are absolute within the 30-slot unfolded model.
    slots = []
    for d in calls:
        if name == 'S36' and d == 24:
            keep = [i for i in range(30) if i not in {3,4,11,12,19,20}]
        else:
            keep = [0,1,2] + list(range(33-d,30))
        assert len(keep) == d
        slots.append(keep)
    assert sum(calls) == int(name[1:].split('-')[0])
    return slots


def raw_row(r, idx, spec, trace, active):
    n, steps = r['requests'], r['steps']
    limit = 700 if r['suite'] == 'libero_10' else 400
    assert n == (steps+7)//8 and 0 < steps <= limit
    assert isinstance(r['success'],bool) and (r['success'] or steps == limit)
    assert r['terminal'] == ('success' if r['success'] else 'timeout')
    assert all(r[k] == v for k,v in spec.items())
    assert len(r['call_trace']) == n and all(all(t[k] == v for k,v in trace.items()) for t in r['call_trace'])
    assert r['active_slots'] == active[:n]
    assert r['initial_state_sha256'] == sha(np.asarray(r['initial_state'],dtype='<f8').tobytes())
    assert r['first_frame_sha256'] == r['rgb_sha256'][0]
    plan = np.asarray(r['plans'],dtype='<f4')
    cmd = np.asarray(r['commands'],dtype='<f4')
    assert plan.shape == (n,8,7) and cmd.shape == (steps,7) and np.isfinite(plan).all()
    assert plan.reshape(-1,7)[:steps].tobytes() == cmd.tobytes() and sha(cmd.tobytes()) == r['action_sha256']
    assert r['plan_sha256'] == [sha(x.tobytes()) for x in plan]
    for field in ('raw_plan_sha256','rgb_sha256','input_sha256','normalized_sha256','proprio_sha256'):
        if field in r:
            assert len(r[field]) == n
    assert len(r['request_start_ns']) == len(r['request_end_ns']) == n
    prev = r['start_ns']
    total = 0
    for j,(start,end) in enumerate(zip(r['request_start_ns'], r['request_end_ns'])):
        assert prev <= start < end <= r['end_ns']
        assert r['request_ms'][j] == (end-start)*1e-6
        if 'service_start_ns' in r:
            assert start <= r['service_start_ns'][j] < r['service_end_ns'][j] <= end
        total += end-start
        prev = end
    ep, planning = (r['end_ns']-r['start_ns'])/1e9, total/1e9
    assert ep >= planning > 0
    check(r,episode_s=ep,planning_s=planning)
    align = ('suite','task_id','episode','wave','slot','steps','requests','terminal','initial_state_sha256',
             'action_sha256','first_frame_sha256','env_seed','noise_sha256','model_sha256','protocol_sha256','topology_sha256')
    trajkeys = ('initial_state_sha256','rgb_sha256','input_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256',
                'plan_sha256','active_slots','steps','requests','action_sha256','success','terminal')
    check(idx, **{k:r[k] for k in align}, success=int(r['success']), episode_s=ep, planning_s=planning,
          request_mean_ms=planning*1000/n, queue_ipc_s=planning-sum(r['batch_ms'])/1000,
          input0_sha256=r.get('input_sha256',['NA'])[0], proprio0_sha256=r.get('proprio_sha256',['NA'])[0],
          trajectory_sha256=canonical({k:r[k] for k in trajkeys if k in r}),
          plan_sequence_sha256=canonical(r['plan_sha256']), raw_action_sequence_sha256=canonical(r['raw_plan_sha256']),
          rgb_sequence_sha256=canonical(r['rgb_sha256']),
          input_sequence_sha256=canonical(r['input_sha256']) if 'input_sha256' in r else 'NA',
          normalized_sequence_sha256=canonical(r['normalized_sha256']) if 'normalized_sha256' in r else 'NA')


def stamps(paths):
    return canonical([(p.name,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for p in paths for s in [p.stat()]])


def audit_case(args):
    name, rows, receipt, old = args
    root, route = REUSED.get(name,(D,name))
    base = root/'results'/route
    paths = sorted((root/'recordings'/route).glob('wave_*.json'))
    assert [f.name for f in paths] == [f'wave_{w:03d}.json' for w in range(500)]
    raw = C/f'rev_raw_{name}.json'
    assert digest(raw) == receipt['sources'][name]
    hdr = read(raw)
    check(hdr,status='PASS',case=name,episodes=2000,waves=500)
    sources = hdr['sources']
    spec, run = read(base/'spec.json'), read(base/'run.json')
    for tag in ('spec','run'):
        assert digest(base/f'{tag}.json') == sources[tag]
    check(run, episodes=2000, waves=500, episodes_sha256=sources['episodes'])
    assert all(run[k] == v for k,v in spec.items())
    design = read(P/'comparisons.json')
    proto = read(P/'waves.json')['protocol']
    orig = read(C/'protocol.json')['spec']
    check(spec, case=route, model='F5', noise_seed=42, env_seed=42, model_sha256=design['weight'],
          protocol_sha256=design['protocol_sha256'], topology_sha256=design['topology_sha256'], noise_sha256=orig['noise_sha256'])
    calls = design['calls'][name]
    steps = full_mask(name,calls)
    assert hdr['design']['steps_slots'] == steps
    physical = [0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
    trace = dict(Kv=4,N=len(calls),d=1/len(calls),H=8,E=8,batch=4,video_depth=30,
                 video_prefills=1,velocity_calls=len(calls),action_blocks=sum(calls),
                 video_order=physical, action_order=[[physical[j] for j in slot] for slot in steps])
    if name != 'F150':
        trace['steps_slots'] = steps
        assert spec['steps_slots'] == steps and spec['signature_sha256'] == canonical({k:v for k,v in spec.items() if k!='signature_sha256'})
        assert canonical(spec['code']) == spec['code_sha256']
        for rel,h in spec['code'].items():
            assert digest((D.parent if rel.startswith('R10F/') else root)/rel) == h
    if name in REUSED:
        proof = C/f'replay_{name}.json'
        assert digest(proof) == hdr['replay'] and digest(C/f'rev_archive_{name}.json') == hdr['archive']
        gate = read(proof)
        check(gate,status='PASS',episodes=32)
        assert [x['wave'] for x in gate['evidence']] == proto['repeat'] and gate.get('differences',0) == 0
        if name != 'F150':
            assert gate['history_spec'] == spec
        else:
            assert gate['spec'] == spec == orig
    else:
        proof = C/f'repeat_{name}.json'
        assert digest(proof) == sources['check']
        gate = read(proof)
        check(gate,status='PASS',excluded=64,differences=0)
        assert gate['spec'] == spec and [x['wave'] for x in gate['waves']] == proto['repeat']
        assert spec['signature_sha256'] == read(P/'frozen.json')['signatures'][name]
        check(spec, comparisons_sha256=LOCKED,lock_sha256=digest(P/'paths.json'))
    evidence = dict(raw_receipt=digest(raw), gate=digest(proof), index=canonical([rows[k] for k in KEYS]),
                    metadata=stamps(paths+[base/'episodes.jsonl']), audit=digest(Path(__file__)),
                    waves_sha256=sources['wave_files'], episodes_sha256=sources['episodes'])
    if old.get('signature') == canonical(evidence) and old.get('evidence') == evidence:
        print('Signed wave audit cached',name,flush=True)
        return old
    print('Checking 500 signed waves',name,flush=True)
    assert digest(base/'episodes.jsonl') == sources['episodes']
    wave_hashes = {}
    seen = set()
    for w,path in enumerate(paths):
        rawbytes = path.read_bytes()
        wave_hashes[path.name] = h = sha(rawbytes)
        wave = json.loads(rawbytes)
        assert wave['execution']['signature'] == spec
        assert len(wave['rows']) == 4 and canonical(wave['rows']) == wave['sha256']
        logical = proto['waves'][w]
        assert logical['wave'] == w and wave['execution']['topology'] == proto['topology'][logical['worker']]
        active = [[i for i,r in enumerate(wave['rows']) if r['requests']>j] for j in range(max(r['requests'] for r in wave['rows']))]
        for slot,r in enumerate(wave['rows']):
            assert all(r[k] == v for k,v in logical['slots'][slot].items())
            assert key(r) not in seen
            seen.add(key(r))
            idx = rows[key(r)]
            check(idx,case=name,slot=slot,wave=w,raw_wave=str(path),wave_sha256=h)
            raw_row(r,idx,spec,trace,active)
    assert seen == set(KEYS) and canonical(wave_hashes) == sources['wave_files']
    assert stamps(paths+[base/'episodes.jsonl']) == evidence['metadata']
    return dict(signature=canonical(evidence), evidence=evidence, waves=500, episodes=2000)


def timings(row, records):
    n = len(records)
    ok = [r for r in records if r['terminal']=='success']
    ep = [float(r['episode_s']) for r in records]
    plan = [float(r['planning_s']) for r in records]
    requests = sum(int(r['requests']) for r in records)
    steps = sum(int(r['steps']) for r in records)
    check(row,episodes=n,success=len(ok),success_n=len(ok),failure=n-len(ok),timeouts=n-len(ok),success_pct=100*len(ok)/n,
          episode_mean_s=math.fsum(ep)/n,episode_p50_s=np.median(ep),episode_p95_s=np.quantile(ep,.95),
          planning_mean_s=math.fsum(plan)/n,planning_p50_s=np.median(plan),planning_p95_s=np.quantile(plan,.95),
          request_mean_ms=1000*math.fsum(plan)/requests,requests=requests,control_steps=steps,
          control_steps_mean=steps/n, requests_per_episode=requests/n,
          success_episode_mean_s=math.fsum(float(r['episode_s']) for r in ok)/len(ok) if ok else 'NA')


def match(tables, cases, by):
    tasks = {(x['case'],x['suite'],int(x['task_id'])):x for x in tables['per_task_time']}
    summaries = {x['case']:x for x in tables['summary']}
    assert len(tasks) == len(tables['per_task_time']) == 40*len(cases)
    assert len(summaries) == len(tables['summary']) == len(cases)
    language = {(t['suite'],t['task']):t['language'] for t in read(F/'checks/eval_tasks.json')['tasks']}
    identity = {}
    outcomes = {}
    for c in cases:
        rows = by[c]
        assert set(rows) == set(KEYS)
        for k, r in rows.items():
            frozen = tuple(r[j] for j in ('initial_state_sha256','first_frame_sha256','wave','slot','noise_sha256',
                                          'protocol_sha256','topology_sha256','model_sha256','env_seed','verified_proprio0_sha256'))
            assert identity.setdefault(k,frozen) == frozen
            proprio = r['verified_proprio0_sha256']
            if c not in REUSED:
                assert proprio == r['proprio0_sha256'] != 'NA'
            if c != 'F150' and proprio != 'NA':
                assert canonical([r['first_frame_sha256'],proprio,language[k[:2]],0,0.]) == r['input0_sha256']
            assert int(r['success']) == int(r['terminal']=='success')
        for t in TASKS:
            task = tasks[(c,*t)]
            assert task['task_name'] == language[t]
            timings(task,[rows[(*t,i)] for i in range(50)])
        timings(summaries[c],list(rows.values()))
        outcomes[c] = arr = np.array([int(rows[k]['success']) for k in KEYS],dtype=np.int16).reshape(40,50)
        for label in LABELS+['Long2468']:
            assert int(summaries[c][label]) == int(arr[SCOPES[label]].sum())
    physical = [(*k,identity[k][0]) for k in KEYS]
    assert len(set(physical)) == len(physical) == 2000
    return outcomes, canonical(physical)


def exact(w,l):
    m = w+l
    tail = sum(math.comb(m,k) for k in range(min(w,l)+1))
    with localcontext() as ctx:
        ctx.prec = 28
        return min(Decimal(1),Decimal(2*tail)/Decimal(1<<m))


def compare_pairs(tables, design, outcomes, by):
    eligible = [(a,b) for a,b in design['contrasts_ordered'] if a in outcomes and b in outcomes]
    selected = [(a,b) for a,b in COMPARE if a in outcomes and b in outcomes]
    assert set(selected) <= set(eligible)
    rng = np.random.Generator(np.random.PCG64(SEED))
    rep = {c:np.zeros((40,DRAWS),dtype=np.int16) for c in outcomes}
    for j in range(40):
        draw = rng.integers(0,50,(DRAWS,50))
        multiplicity = np.bincount((draw+50*np.arange(DRAWS)[:,None]).ravel(),minlength=DRAWS*50).reshape(DRAWS,50).astype(np.int16)
        for c,data in outcomes.items():
            rep[c][j] = multiplicity @ data[j]
    paired = {(x['left'],x['right'],x['scope']):x for x in tables['paired']}
    ptime = {(x['left'],x['right'],x['scope']):x for x in tables['paired_time']}
    assert len(paired) == len(ptime) == len(tables['paired']) == len(tables['paired_time']) == len(eligible)*len(SCOPES)
    results = {}
    for a,b in eligible:
        for scope, ids in SCOPES.items():
            left,right = outcomes[a][ids],outcomes[b][ids]
            n = left.size
            ss,w,l,ff = (int(np.count_nonzero((left==x)&(right==y))) for x,y in [(1,1),(1,0),(0,1),(0,0)])
            net = w-l
            assert n == ss+w+l+ff == len(ids)*50 and net == int(left.sum())-int(right.sum())
            ci = np.quantile((rep[a][ids].sum(axis=0)-rep[b][ids].sum(axis=0))*100/n, [.025,.975])
            record = dict(comparison=a+'-'+b,left=a,right=b,scope=scope,n=n,left_success=w+ss,right_success=l+ss,
                          W=w,L=l,net=net,common_success=ss,common_failure=ff,delta_pp=net*100/n,mcnemar_p=exact(w,l),
                          ci_low_pp=ci[0],ci_high_pp=ci[1])
            check(paired[a,b,scope], **record)
            clock = ptime[a,b,scope]
            check(clock,n=n,common_success=ss)
            keys = [k for i in ids for k in KEYS[50*i:50*(i+1)]]
            common = [k for k in keys if by[a][k]['success']==by[b][k]['success']=='1']
            assert len(common) == ss
            for tag,sample in (('all',keys),('common',common)):
                for val in ('episode_s','planning_s','requests'):
                    expected = 'NA'
                    if sample:
                        expected = math.fsum(float(by[a][k][val])-float(by[b][k][val]) for k in sample)/len(sample)
                    suffix = '_s' if val.endswith('_s') else ''
                    check(clock, **{tag+'_'+val.split('_')[0]+'_delta'+suffix:expected})
            if (a,b) in selected:
                assert paired[a,b,scope]['role'] == 'exploratory'
                record.update(role='exploratory',discordant=w+l,discordant_pct=100*(w+l)/n,
                              union_success=n-ff,union_pct=100*(n-ff)/n,union_gain_over_best=min(w,l),
                              union_gain_over_best_pp=100*min(w,l)/n,union_interpretation='post_hoc_episode_oracle_only')
                results[a,b,scope] = record
    return [results[a,b,s] for a,b in selected for s in SCOPES],len(eligible)


def run(fresh):
    stamp = digest(ADMIT)
    report = read(ADMIT)
    check(report,status='PASS',comparison_sha256=LOCKED)
    assert LOCKED == digest(P/'comparisons.json') == (P/'comparisons.sha256').read_text().split()[0]
    assert digest(P/'frozen.json') == (P/'frozen.sha256').read_text().split()[0]
    frozen = read(P/'frozen.json')
    design = read(P/'comparisons.json')
    check(frozen,status='FROZEN',step=10850,sha256=design['weight'])
    assert design['bootstrap'] == report['bootstrap']
    check(report['bootstrap'],seed=SEED,draws=DRAWS,rng='numpy.PCG64')
    assert digest(P/'waves.json') == read(C/'protocol.json')['waves_sha256']
    proto = read(P/'waves.json')['protocol']
    assert canonical(proto) == design['protocol_sha256'] and canonical(proto['topology']) == design['topology_sha256']
    assert digest(F/'checks/eval_tasks.json') == proto['tasks_sha256']
    cases = report['cases']
    assert cases and len(set(cases)) == len(cases) and cases == report['verified']['complete_cases']
    assert set(cases) == set(report['sources']) <= set(design['calls'])
    assert report['verified']['rows']['per_task_time'] == len(cases)*40
    assert report['verified']['rows']['index'] == len(cases)*2000
    for f,h in report['code'].items():
        assert digest(D/'src'/f) == h
    tables = {}
    for table,h in report['tables'].items():
        payload = (R/(table+'.csv')).read_bytes()
        assert sha(payload) == h
        rows = list(csv.DictReader(io.StringIO(payload.decode())))
        assert len(rows) == report['verified']['rows'][table]
        tables[table] = rows
    by = {c:{} for c in cases}
    for r in tables['index']:
        rows = by[r['case']]
        assert key(r) not in rows
        rows[key(r)] = r
    cached = read(OUT) if OUT.exists() and not fresh else {}
    checks = cached.get('groups',{}) if cached.get('status') == 'PASS' else {}
    args = [(c,by[c],report,checks.get(c,{})) for c in cases]
    with ProcessPoolExecutor(max_workers=min(3,len(cases))) as pool:
        groups = dict(zip(cases,pool.map(audit_case,args),strict=True))
    outcomes, matched = match(tables,cases,by)
    rows,count = compare_pairs(tables,design,outcomes,by)
    assert report['verified']['matched_pairs'] == 2000*count
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['comparison','left','right','scope','n'])
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    assert digest(ADMIT) == stamp
    result = dict(status='PASS', cases=cases, rev_stats_sha256=stamp, groups=groups,
                  audit_sha256=digest(Path(__file__)), comparisons_sha256=LOCKED, frozen_sha256=digest(P/'frozen.json'),
                  episodes=len(cases)*2000, waves=len(cases)*500, per_task_rows=len(cases)*40, per_task_n=50,
                  matched_keys=2000, matched_keys_sha256=matched, pairs_rechecked=count, paired_rows=len(rows),
                  paired_sha256=sha(data),tables={'paired_1900':sha(data)},bootstrap=report['bootstrap'],
                  contrasts=[r['comparison'] for r in rows if r['scope']=='all'], role='exploratory',
                  missing=[a+'-'+b for a,b in COMPARE if a not in outcomes or b not in outcomes],
                  coverage='Only complete cases signed in rev_stats.json. PASS applies to this subset.',
                  historical_proprio={'F150':'R14A stable state + RGB equivalence only','F36':'combined input digest','L30':'combined input digest'},
                  interpretation='Success union is a post-hoc episode oracle upper bound. No routing score or training labels.')
    publish(PAIRS,data)
    publish(OUT,(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print('PASS',cases,'tasks',result['per_task_rows'],'exploratory comparisons',result['contrasts'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fresh',action='store_true',help='recheck raw waves even when signed file identity is unchanged')
    options = parser.parse_args()
    with (D/'runtime/review.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(options.fresh)
