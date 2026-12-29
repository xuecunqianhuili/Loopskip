"""Rebuild R21B wave statistics independently from packed raw records.

The worker and its validators are never imported. A quick scan has no output files.
Use --seal only after the requested set has stopped growing. --readonly repeats
all checks and compares the resulting content with the sealed artifact.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

from bundle import spec
from protocol09 import atomic


ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == 'R21B' and ROOT == Path.cwd() and __debug__
HISTORY = ('R17', 'BS2-42', 'F60', 'R21')
FORMAL = ('Adaptive', 'Shuffle')
TIERS = (39, 42, 45)
LONG = 'libero_10'
TRIPLES = [()] + list(itertools.combinations(range(1, 7), 3))
COMMON = ('suite', 'task_id', 'episode', 'wave', 'slot', 'initial_state_sha256',
          'noise_seed', 'noise_sha256', 'env_seed', 'first_frame_sha256',
          'input_sha256', 'proprio_sha256')
NATIVE = ('root_key', 'root_index', 'initial_seed', 'split', 'source_wave',
          'initial_canonical_sha256', 'initial_camera_sha256')
CODE = """
R21B/src/evalb.py R21B/src/simb.py R21B/src/evalproto.py R21B/src/paths21.py
R21B/src/dynamicb.py R21B/src/budget21.py R21B/src/dynamic21.py R21B/env.sh
R17/src/eval17.py R17/src/env17.py R17/src/rootutil17.py R17/src/collect17.py
R17/src/dynamic17.py R16/src/model16.py R16/src/dynamic16.py R15/src/labels_features.py
R14A_F5/src/paths14.py R14C/src/paths14b.py R10F/src/inference.py R10F/src/protocol09.py
R10F/src/fullbench.py R10F/src/adapter/harness.py R10F/src/adapter/eval_libero.py
R10F/src/adapter/rendering.py
""".split()
HEX = re.compile('[0-9a-f]{64}')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(Path(path).read_bytes())


def canonical(x):
    return sha(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode())


def geometry(index):
    # Derive 61 slot plans starting with P42, using original K/V indices.
    u = {k+2 for k in TRIPLES[(index-1) % 20 + 1]} if index else set()
    left = set(range(3)) | set(range(21, 30))
    right = set(range(30))
    if index <= 20 or index > 40:
        left.update(u)
    if index <= 40:
        right.difference_update(u)
    return [sorted(left), sorted(right)]


PLANS = list(map(geometry, range(61)))
assert len(set(map(canonical, PLANS))) == 61


def schedule(stage):
    protocol = read(ROOT/'plans/protocol.json')
    registered = protocol['spec']
    assert canonical(registered) == protocol['signature']
    assert registered['plans'] == PLANS
    prior = registered['reference']
    assert prior == read(ROOT.parent/'R17/plans/eval.json')
    assert prior['signature_sha256'] == canonical({k:v for k, v in prior.items() if k != 'signature_sha256'})
    w = read(ROOT.parent/'R14C/plans/waves.json')
    p = w['protocol']
    assert canonical(p) == w['protocol_sha256'] == prior['protocol_sha256']
    assert canonical(p['topology']) == w['topology_sha256'] == prior['topology_sha256']
    assert p['commit'] == 'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8' and p['settling'] == 30
    if stage == 'formal':
        # A signed deployment and completed cold checks must precede any official reads.
        releases = {c:spec(c)['signature'] for c in FORMAL}
        repeat = read(ROOT/'checks/repeat.json')
        assert len(set(releases.values())) == 1 and repeat['status'] == 'PASS'
        assert repeat['deployment'] == releases
        waves = p['waves']
        assert len(waves) == 500
        keyset = {(r['suite'], r['task_id'], r['episode']) for b in waves for r in b['slots']}
        assert keyset == set(itertools.product(p['horizon_limits'], range(10), range(50)))
        sig = w['protocol_sha256']
    else:
        path = ROOT/f'plans/{stage}.json'
        audit = read(ROOT/f'checks/{stage}_roots.json')
        assert digest(path) == audit['plan_sha256'] and audit['status'] == 'PASS'
        plan = read(path)
        sig = plan.pop('signature')
        assert sig == canonical(plan)
        if stage == 'dev':
            assert digest(path) == registered['split']['dev_schedule']
        else:
            assert stage == 'independent' and plan['seed'] == 21272
        waves = plan['waves']
        assert len(waves) == 160 and plan['roots'] == 640
        keys = [r['root_key'] for b in waves for r in b['slots']]
        assert len(set(keys)) == len(keys) == 640
    return p, waves, prior, sig


def signature(stage, case, prior, sig):
    package = spec(case)
    counts = list(package['counts'])
    assert len(counts) == 3 and min(counts) >= 0 and sum(counts) == 10000
    eta = float(package['eta'])
    assert math.isfinite(eta) and eta == float(np.float32(eta))
    result = dict(prior)
    del result['signature_sha256']
    result.update(case=case, action_blocks=list(TIERS), router_sha256=package['router_sha256'],
                  code_sha256=canonical({name:digest(ROOT.parent/name) for name in CODE}),
                  parent_router_sha256=prior['router_sha256'], slots_sha256=canonical(PLANS),
                  eta=eta, counts=counts, deployment=package['signature'],
                  deployment_sha256=canonical(package), schedule_sha256=sig, split_name=stage,
                  env_seed=(42 if stage == 'formal' else 'native_root.seed'))
    return dict(result, signature_sha256=canonical(result))


def random_tiers(row):
    key = row.get('root_key') or '/'.join(str(row[k]) for k in ('suite','task_id','episode'))
    payload = json.dumps([21042,key], separators=(',', ':')).encode()
    rng = np.random.default_rng(int(sha(payload), 16))
    return rng.permutation(np.repeat(TIERS, row['counts']))


def trace_budget(t, case, eta, override):
    assert all(math.isfinite(t[k]) for k in ('score', 'gap', 'gate', 'q39', 'q42', 'q45'))
    accept = t['gate'] > 0
    proposal = t['proposal']
    assert t['accepted'] == accept and 1 <= proposal <= 20 and TRIPLES[proposal] == tuple(t['U'])
    if case == 'R17':
        assert t['q39'] == t['q45'] == -1 and t['q42'] == 0
    if case == 'R21':
        assert t['q42'] == max(0, t['gate'])
    f = np.float32(t['q39']) + eta
    m = np.float32(t['q42'])
    s = np.float32(t['q45']) - eta
    assert math.isfinite(f) and math.isfinite(m) and math.isfinite(s)
    choice = 42 if m >= f and m >= s else 39 if f >= s else 45
    budget = choice if override is None else int(override)
    assert t['adaptive'] == choice and t['budget'] == budget == t['logical_calls']
    route = {39:20+proposal, 42:proposal if accept else 0, 45:40+proposal}[budget]
    assert route == t['id'] and PLANS[route] == t['steps_slots']
    assert sum(map(len, PLANS[route])) == budget and t['last_depth'] == len(PLANS[route][1])
    return budget


def verify_row(r, limit):
    native = r['split_name'] != 'formal'
    n, steps = r['requests'], r['steps']
    assert type(steps) is int and 1 <= steps <= limit and n == (steps+7)//8
    assert type(r['success']) is bool and r['terminal'] == ('success' if r['success'] else 'timeout')
    assert r['success'] or steps == limit
    assert r['initial_state_sha256'] == sha(np.asarray(r['initial_state'], '<f8').tobytes())
    assert r['first_frame_sha256'] == r['rgb_sha256'][0]
    if native:
        root = r['native_root']
        assert r['split_name'] == r['split'] == root['split']
        assert r['root_key'] == root['root_key'] and r['initial_seed'] == root['seed']
        assert r['root_index'] == root['root_index'] == r['episode']
        assert root['slot'] == r['slot'] and r['initial_state_sha256'] == root['stable_sha256']
        assert HEX.fullmatch(r['initial_canonical_sha256']) and HEX.fullmatch(r['end_state'])
        assert len(r['initial_camera_sha256']) == 2 and all(map(HEX.fullmatch, r['initial_camera_sha256']))
        if r['split'] == 'dev':
            first = dict(state=r['initial_canonical_sha256'], cameras=r['initial_camera_sha256'],
                         rgb_sha256=r['first_frame_sha256'], input_sha256=r['input_sha256'][0],
                         proprio_sha256=r['proprio_sha256'][0], noise_sha256=r['noise_sha256'])
            assert first == r['first_reference']
    assert 0 < r['reset_start_ns'] < r['start_ns'] < r['end_ns']
    assert r['episode_s'] == (r['end_ns']-r['start_ns'])*1.e-9
    assert r['wall_s']+1.e-6 >= r['episode_s'] >= r['planning_s'] > 0
    assert math.isclose(r['planning_s'], sum(r['request_ms'])*.001, abs_tol=1e-10)
    for field in ('input_sha256','rgb_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256'):
        assert len(r[field]) == n and all(map(HEX.fullmatch, r[field]))
    plans = np.asarray(r['plans'], dtype='<f4')
    assert plans.shape == (n,8,7) and np.isfinite(plans).all() and np.isin(plans[:,:,6], [-1,0,1]).all()
    assert [sha(a.tobytes()) for a in plans] == r['plan_sha256']
    commands = np.asarray(r['commands'], dtype='<f4')
    assert commands.shape == (steps,7)
    assert r['action_sha256'] == sha(commands.tobytes()) == sha(plans.reshape(-1,7)[:steps].tobytes())
    for field in ('request_start_ns','request_end_ns','service_start_ns','service_end_ns','request_ms',
                  'batch_ms','call_trace','active_slots'):
        assert len(r[field]) == n
    override = random_tiers(r) if r['case'] == 'Shuffle' else None
    last = r['start_ns']
    tiers = []
    for j, t in enumerate(r['call_trace']):
        start, begin, end, stop = (r[k][j] for k in ('request_start_ns','service_start_ns',
                                                     'service_end_ns','request_end_ns'))
        assert last <= start <= begin < end <= stop <= r['end_ns']
        assert r['request_ms'][j] == (stop-start)*1.e-6 and r['batch_ms'][j] == (end-begin)*1.e-6
        last = stop
        tiers.append(trace_budget(t, r['case'], np.float32(r['eta']),
                                  None if override is None else override[j]))
    slim = {k:r[k] for k in COMMON + (NATIVE if native else ())}
    for k in ('input_sha256', 'proprio_sha256'):
        slim[k] = slim[k][0]
    slim.update(success=r['success'], steps=steps, requests=n, logical_calls=sum(tiers),
                switches=sum(a!=b for a,b in zip(tiers, tiers[1:])),
                **{'n'+str(k):tiers.count(k) for k in TIERS})
    return slim


def verify_wave(x, p, wave, meta):
    rows = x['rows']
    assert len(rows) == 4 and canonical(rows) == x['sha256']
    assert 0 < x['wave_s'] == (x['end_unix_ns']-x['start_unix_ns'])*1.e-9
    run = x['execution']
    assert run['signature'] == meta and run['stage'] == meta['split_name']
    physical = run['physical']
    gpu = physical['gpu']
    assert physical == p['topology'][gpu]
    assert run['topology'] == p['topology'][wave['worker']]
    assert len(run['render_cards']) == 4 and all(t == p['topology'][t['gpu']] for t in run['render_cards'])
    checks = ROOT/'checks'/meta['case']
    card = checks/f'gpu{gpu}.json'
    cert = read(card)
    assert digest(card) == run['cross_sha256'] and cert['status'] == 'PASS'
    assert cert['device'] == physical and cert['uuid'] == physical['uuid']
    assert cert['case'] == meta['case'] and cert['signature'] == meta['deployment']
    assert cert['anchor_sha256'] == digest(checks/'anchor.json')
    episodes = []
    for i, (r, task) in enumerate(zip(rows, wave['slots'], strict=True)):
        assert r['slot'] == i and r['gpu'] == wave['gpu']
        expected = {**meta, **task, **run['topology'], 'physical':physical, 'wave':wave['wave']}
        assert all(r[k] == v for k, v in expected.items())
        episodes.append(verify_row(r, p['horizon_limits'][r['suite']]))
    counts = Counter()
    for j in range(max(r['requests'] for r in rows)):
        active = [i for i,r in enumerate(rows) if r['requests'] > j]
        batch = [rows[i] for i in active]
        assert len({(r['service_start_ns'][j], r['service_end_ns'][j]) for r in batch}) == 1
        traces = [r['call_trace'][j] for r in batch]
        union = [sorted({k for t in traces for k in t['steps_slots'][step]}) for step in (0,1)]
        calls = 36 + sum(3 <= k <= 8 for step in union for k in step)
        assert 39 <= calls <= 48 and calls == sum(map(len, union))
        assert all(r['active_slots'][j] == active for r in batch)
        assert all(t['batch_slots'] == union and t['physical_calls'] == calls for t in traces)
        counts[calls] += 1
    return episodes, counts


def key(r):
    return (r['suite'], r['task_id'], r.get('root_key', r['episode']))


def summary(rows):
    n = len(rows)
    requests = sum(r['requests'] for r in rows)
    successes = sum(r['success'] for r in rows)
    calls = sum(r['logical_calls'] for r in rows)
    n39, n42, n45 = [sum(r['n'+str(b)] for r in rows) for b in TIERS]
    assert n39 + n42 + n45 == requests and calls == 42*requests + 3*(n45-n39)
    changes = sum(r['switches'] for r in rows)
    assert 0 <= changes <= requests-n
    return dict(episodes=n, success=successes, long=sum(r['success'] for r in rows if r['suite']==LONG),
                long_n=sum(r['suite']==LONG for r in rows), steps=sum(r['steps'] for r in rows),
                requests=requests, logical_calls=calls, mean_cost=calls/requests if requests else None,
                mean_episode_calls=calls/n if n else None, switches=changes,
                switch_rate=changes/(requests-n) if requests>n else None,
                n39=n39, n42=n42, n45=n45, p39=n39/requests if requests else None,
                p42=n42/requests if requests else None, p45=n45/requests if requests else None)


def case_records(stage, case, directory, p, waves, prior, schedule_hash):
    paths = sorted((directory/case).glob('wave_*.json'))
    if not paths:
        return {}, dict(summary([]), waves=0, wave_ids=[], batches=0, physical_calls=0)
    meta = signature(stage, case, prior, schedule_hash)
    hist = Counter()
    rows, files, ids = {}, {}, []
    for path in paths:
        assert re.fullmatch(r'wave_[0-9]{3}\.json', path.name)
        w = int(path.stem[5:])
        assert waves[w]['wave'] == w
        payload = path.read_bytes()
        try:
            result, cnt = verify_wave(json.loads(payload), p, waves[w], meta)
        except Exception as e:
            raise ValueError(f'Invalid wave {path}') from e
        ids.append(w)
        hist.update(cnt)
        files[path.name] = sha(payload)
        for row in result:
            k = key(row)
            assert k not in rows
            rows[k] = row
    batches = sum(hist.values())
    physical = sum(calls*n for calls,n in hist.items())
    vals = list(rows.values())
    metrics = summary(vals)
    assert len(vals) == 4*len(paths) and batches <= metrics['requests'] <= batches*4
    tasks = defaultdict(list)
    for r in vals:
        tasks[f"{r['suite']}/{r['task_id']}"].append(r)
    metrics.update(waves=len(paths), wave_ids=ids, deployment=meta['deployment'],
                   signature_sha256=meta['signature_sha256'], per_wave_sha256=files,
                   batches=batches, physical_calls=physical, mean_batch_calls=physical/batches,
                   batch_hist={str(k):hist[k] for k in range(39,49)},
                   slot_utilization=metrics['requests']/(batches*4),
                   tasks={k:summary(v) for k,v in sorted(tasks.items())})
    return rows, metrics


def historical_rows():
    proof = read(ROOT/'checks/history.json')
    sets, info = {}, {}
    for name in HISTORY:
        path = ROOT/f'review/{name}.json'
        assert proof[name]['rows_sha256'] == digest(path)
        rows = read(path)
        sets[name] = {key(r):r for r in rows}
        assert len(sets[name]) == len(rows) == proof[name]['verified']
        n = sum(r['requests'] for r in rows)
        calls = sum(r['logical_calls'] for r in rows)
        assert n == proof[name]['requests'] and calls == proof[name]['logical_calls']
        if name == 'F60':
            assert all(r['logical_calls'] == 60*r['requests'] for r in rows)
        else:
            assert summary(rows)['mean_cost'] == proof[name]['mean_cost']
        assert sum(r['success'] for r in rows) == proof[name]['success']
        assert sum(r['success'] for r in rows if r['suite']==LONG) == proof[name]['long']
        info[name] = {k:proof[name][k] for k in ('verified','success','long','rows_sha256',
                                                 'mean_cost','requests','physical_calls','batches')}
    return sets, info


def exact(w, l):
    k = w+l
    tail = sum(math.comb(k,i) for i in range(min(w,l)+1))
    return min(1., (2*tail)/(1 << k))


def paired(case, base, a, b, scope):
    keep = lambda k: scope == 'all' or k[0] == LONG
    left = set(filter(keep, a))
    right = set(filter(keep, b))
    gaps = []
    cells = defaultdict(Counter)
    matches = []
    for k in sorted(left & right):
        x,y = a[k], b[k]
        fields = COMMON + (NATIVE if 'root_key' in x else ())
        bad = [f for f in fields if x[f] != y[f]]
        if bad:
            gaps.append([list(k),bad])
            continue
        matches.append({f:x[f] for f in fields})
        cells[k[:2]][int(x['success'])-int(y['success'])] += 1
    n = len(matches)
    assert n == len(left & right) - len(gaps)
    res = dict(case=case, baseline=base, scope=scope, n=n, case_n=len(left), baseline_n=len(right),
               case_only=len(left-right), baseline_only=len(right-left), mismatches=gaps,
               matched_sha256=canonical(matches))
    if not n:
        return dict(res, W=0, L=0, net=0, pp=None, low95_pp=None, high95_pp=None, p_exact=None)
    rng = np.random.default_rng(42)
    sample = np.zeros(20000, dtype=np.int64)
    W = L = 0
    for task in sorted(cells):
        counts = cells[task]
        w,l,t = counts[1], counts[-1], counts[0]
        m = w+l+t
        draws = rng.multinomial(m, [w/m,l/m,t/m], size=len(sample))
        sample += draws[:,0]-draws[:,1]
        W += w
        L += l
    low, high = np.percentile(100.0*sample/n, [2.5,97.5])
    win = sum(a[key(r)]['success'] for r in matches)
    ref = sum(b[key(r)]['success'] for r in matches)
    assert win-ref == W-L
    return dict(res, W=W, L=L, net=W-L, pp=100*(W-L)/n, low95_pp=float(low), high95_pp=float(high),
                p_exact=exact(W,L), success=win, baseline_success=ref, common_success=win-W,
                common_failure=n-win-L, task_count=len(cells))


def audit(stage, cases=None, seal=False, readonly=False):
    assert stage in ('dev','independent','formal') and not (seal and readonly)
    p, waves, prior, sig = schedule(stage)
    formal = stage == 'formal'
    directory = ROOT/('recordings' if formal else stage)
    found = sorted({path.parent.name for path in directory.glob('*/wave_*.json')})
    cases = sorted(set(cases)) if cases else found
    if formal:
        assert set(cases) <= set(FORMAL)
    if seal or readonly:
        assert set(cases) == set(found) and cases, ('seal all committed cases', cases, found)
        assert (set(cases)==set(FORMAL) if formal else 'R17' in cases)
    sets, metrics = {}, {}
    for case in cases:
        assert re.fullmatch('[A-Za-z0-9_-]+',case)
        data, info = case_records(stage, case, directory, p, waves, prior, sig)
        if formal and (seal or readonly):
            assert info['wave_ids'] == list(range(500)) and len(data)==2000
        sets[case], metrics[case] = data, info
        print(stage, case, info['waves'], 'waves', info['episodes'], 'episodes', info['requests'],
              'requests', info['mean_cost'], 'mean calls', info['physical_calls'], 'B4 calls', flush=True)
    refs = {}
    if formal:
        history = ROOT/'checks/history.json'
        if history.is_file() or seal or readonly:
            archives, refs = historical_rows()
            sets.update(archives)
        comparisons = [('Adaptive',base) for base in (*HISTORY, 'Shuffle')
                       if 'Adaptive' in sets and base in sets]
    else:
        comparisons = [(case,'R17') for case in cases if case != 'R17' and 'R17' in sets]
    pairs = [paired(case,base,sets[case],sets[base],scope)
             for case,base in comparisons for scope in ('all','Long')]
    if not formal:
        assert all(not r['mismatches'] for r in pairs)
    if seal or readonly:
        # An overlapping writer would invalidate the coverage snapshot.
        expected = {str(directory/case/f'wave_{w:03d}.json') for case in cases
                    for w in metrics[case]['wave_ids']}
        assert expected == {str(x) for x in directory.glob('*/wave_*.json')}
    result = dict(stage=stage, status='PASS', schedule_sha256=sig,
                  verifier_sha256=digest(__file__), cases=metrics, references=refs,
                  pairs=pairs, bootstrap=dict(seed=42,repeats=20000,method='task-wise multinomial W,L,ties'))
    path = ROOT/f'checks/independent_{stage}.json'
    if seal:
        atomic(path,result)
    if readonly or seal:
        assert read(path) == result, path
    print('PASS',stage,'verified',sum(r['episodes'] for r in metrics.values()),'episodes,',
          len(pairs),'paired summaries,',('sealed' if seal else 'readback' if readonly else 'progress'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['dev','independent','formal'], required=True)
    parser.add_argument('--case', dest='cases', action='append')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--readonly', action='store_true')
    mode.add_argument('--seal', action='store_true')
    audit(**vars(parser.parse_args()))
