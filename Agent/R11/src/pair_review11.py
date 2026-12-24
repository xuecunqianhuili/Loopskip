"""R11 CPU-only reconstruction of all matched comparisons and seed transitions."""
from collections import Counter
import csv
from functools import lru_cache
from itertools import product
import io
import json
import math
from statistics import fmean
import numpy as np

from raw_review11 import (ROOT, RESULT, REVIEW, CHECK, EXPECTED, TASKS, encode, key, key_index,
                          load, publish, sha, file_sha, pairing_record, inspect_placement, TOPOLOGY)

ROUTES = 'SCAB'
CONTRASTS = ('C-S', 'A-C', 'B-A', 'A-S', 'B-S')
STATES = ('neither', 'slow_only', 'fast_only', 'both')
SEEDS = (42, 43)
ORDER = [(s, t, i) for s, t in TASKS for i in range(50)]
SCOPES = dict(all=list(range(40)), first_three=list(range(30)), Spatial=list(range(10)),
              Object=list(range(10, 20)), Goal=list(range(20, 30)), Long=list(range(30, 40)),
              Long_2_4_6_8=[32, 34, 36, 38], Long_2=[32], Long_4=[34], Long_6=[36], Long_8=[38])
PAIR = ('model', 'noise_seed', 'comparison')
FIELDS = {'paired': PAIR + ('scope',), 'per_task': PAIR + ('suite', 'task_id'),
          'paired_time': PAIR + ('scope', 'suite', 'task_id'),
          'transition': ('model', 'fast', 'scope', 'state_42', 'state_43'),
          'noise': ('model', 'path', 'scope'),
          'complementarity': ('model', 'fast', 'scope', 'noise_seed'),
          'pair_index': ('model', 'suite', 'task_id', 'episode'),
          'long_first100': ('model', 'path', 'noise_seed', 'task_id', 'episode'),
          'summary': ('case',), 'latency': ('case',),
          'per_task_time': ('model', 'path', 'noise_seed', 'suite', 'task_id')}


def command_metrics(commands):
    # Physical commands, including gripper sign, exactly as sent to the simulator.
    a = commands[:100]
    err = [[], []]
    switches = 0
    for j in range(1, len(a)):
        err[int(j % 8 == 0)].extend((a[j][k]-a[j-1][k])**2 for k in range(6))
        switches += a[j][6] != a[j-1][6]
    return dict(observed=len(a), boundary_mse=fmean(err[1]), inside_mse=fmean(err[0]), switches=switches)


def placement():
    protocol = inspect_placement()['protocol']
    expected = {}
    for wave in protocol['waves']:
        top = protocol['topology'][wave['worker']]
        for slot in wave['slots']:
            ident = key(slot)
            assert ident not in expected
            expected[ident] = dict(**top, wave=wave['wave'], slot=slot['slot'])
    assert set(expected) == EXPECTED
    return expected


def collect(case, out, expected):
    status = load(CHECK/f'raw_{case}.json')
    evidence = REVIEW/case/'pairing.jsonl'
    episodes = RESULT/case/'episodes.jsonl'
    assert status['status'] == 'PASS' and status['topology_sha256'] == TOPOLOGY
    assert status['manifest_sha256'] == file_sha(ROOT/'plans/manifest.json')
    assert file_sha(evidence) == status['pairing_sha256']
    assert file_sha(episodes) == status['episodes_sha256']
    assert file_sha(RESULT/case/'run.json') == status['run_sha256']
    with evidence.open('rb') as f:
        anchors = key_index(json.loads(line) for line in f)
    values = {}
    base = dict(model=case[:2], path=case[3], noise_seed=int(case[-2:]))
    metrics = []
    with episodes.open('rb') as f:
        for line in f:
            r = json.loads(line)
            k = key(r)
            assert k not in values and k in EXPECTED and r['case'] == case
            assert pairing_record(r) == anchors[k]
            assert r['topology_sha256'] == TOPOLOGY and all(r[f] == v for f, v in expected[k].items())
            assert sha(np.asarray(r['initial_state'], dtype='<f8').tobytes()) == anchors[k]['initial_state_sha256']
            start, stop = r['episode_ns']
            planning = sum(t1-t0 for t0, t1 in r['request_ns'])
            assert stop > start and 0 < planning <= stop-start
            values[k] = int(r['success']), stop-start, planning
            if k[0] == 'libero_10':
                metrics.append(dict(**base, task_id=k[1], episode=k[2], **command_metrics(r['commands'])))
    assert set(values) == set(anchors) == EXPECTED
    table = np.array([values[k] for k in ORDER], dtype=np.int64).reshape(40, 50, 3)
    assert int(table[..., 0].sum()) == status['success']
    assert int(table[30:, :, 0].sum()) == status['long_success']
    assert len(metrics) == 500
    out['long_first100'].extend(metrics)
    group(case, base, status, table, metrics, out)
    return anchors, table


def group(case, base, status, table, metrics, out):
    b1 = RESULT/f'b1_{base["model"]}_{base["noise_seed"]}.json'
    bench = load(b1)
    assert bench['status'] == 'PASS' and bench['csv_sha256'] == file_sha(b1.with_suffix('.csv'))
    placement_plan = inspect_placement()
    physical_zero = placement_plan['protocol']['topology'][0]
    if base['model'] == 'C3' and base['noise_seed'] == 42:
        assert bench['protocol']['manifest_sha256'] == placement_plan['prior_manifest']
        assert file_sha(b1) == file_sha(REVIEW/'eight_gpu/results'/b1.name)
    else:
        assert bench['protocol']['manifest_sha256'] == status['manifest_sha256']
    assert bench['gpu'] == 0 and bench['uuid'] == physical_zero['uuid']
    assert bench['protocol']['model_sha256'] == status['model_sha256']
    samples = rows_of(b1.with_suffix('.csv'))
    def aggregate(route, field):
        vals = [(int(r['t3_ns'])-int(r['t0_ns']))/1e6 if field == 'wall_ms' else float(r[field])
                for r in samples if r['route'] == route]
        assert len(vals) == 100
        return {'mean': fmean(vals), 'p50': float(np.median(vals)), 'p95': float(np.percentile(vals, 95))}
    wall = aggregate(base['path'], 'wall_ms')
    speedup = aggregate('S', 'wall_ms')['mean']/wall['mean']
    score = table[..., 0]
    summary = dict(case=case, **base, n=2000, success=status['success'], success_pct=status['success']/20,
                   **{scope:int(score[idx].sum()) for scope,idx in SCOPES.items() if scope != 'all'},
                   mean_wall_s=status['mean_wall_s'], mean_planning_s=status['mean_planning_s'],
                   B1_mean_ms=wall['mean'], B1_p95_ms=wall['p95'], speedup=speedup, shared=bench['shared'], reused=False,
                   **{'long_'+f:fmean(x[f] for x in metrics) for f in ('boundary_mse','inside_mse','switches')},
                   long_short=sum(x['observed'] < 100 for x in metrics))
    out['summary'].append(summary)
    latency = dict(case=case, **base, net_s=status['net_s'], full_elapsed_s=status['elapsed_s'],
                   within_1h=status['elapsed_s'] <= 3600, episodes_per_hour=status['episodes_per_hour'],
                   full_episodes_per_hour=status['full_episodes_per_hour'], batches=status['batches'],
                   requests=status['requests'], mean_requests=status['requests']/2000, padding_rate=status['padding_rate'],
                   peak_GiB=status['max_allocated_GiB'], reserved_GiB=status['max_reserved_GiB'],
                   nvml_peak_MiB=status['nvml_peak_MiB'], b1_shared=bench['shared'], B1_n=100, speedup_vs_S=speedup)
    for prefix in ('batch','request'):
        for f, value in status[prefix+'_ms'].items():
            latency[prefix+'_'+f+'_ms'] = value
    for field in ('wall_ms','vae_event_ms','prefill_event_ms','action_event_ms','denorm_event_ms','model_event_ms'):
        for f, value in aggregate(base['path'], field).items():
            latency['B1_'+field+'_'+f] = value
    out['latency'].append(latency)


def multiplicities():
    """Independent stratified bootstrap using integer counts per initial state."""
    rng = np.random.default_rng(42)
    counts = np.empty((40, 10000, 50), dtype=np.int16)
    offsets = np.arange(10000, dtype=np.int64)[:, None] * 50
    for t in range(40):
        sample = rng.integers(0, 50, (10000, 50))
        counts[t] = np.bincount((offsets + sample).ravel(), minlength=500000).reshape(10000, 50)
    assert np.all(counts.sum(2) == 50)
    return counts


@lru_cache(maxsize=None)
def exact(w, l):
    """Two-sided exact McNemar via integer binomial coefficients."""
    if w == l:
        return 1.0
    n = w+l
    tail, coefficient = 1, 1
    for i in range(1, min(w, l) + 1):
        coefficient = coefficient * (n-i+1) // i
        tail += coefficient
    return (2*tail)/(1 << n)


def bounds(totals, n):
    # Linear percentiles of 10,000 order statistics at .025 and .975.
    assert len(totals) == 10000
    ranked = np.sort(totals)
    def at(p):
        j, rem = divmod(9999*p, 1000)
        return ((1000-rem)*int(ranked[j]) + rem*int(ranked[j+1])) / (10*n)
    return at(25), at(975)


def matched(first, second, boot, tasks):
    indices = list(tasks)
    x = first[indices].reshape(-1, 3)
    y = second[indices].reshape(-1, 3)
    n = len(x)
    cells = np.bincount(2*x[:, 0]+y[:, 0], minlength=4)
    failed, l, w, both = map(int, cells)
    assert failed+l+w+both == n
    lo, hi = bounds(boot[indices].sum(0, dtype=np.int64), n)
    result = dict(n=n, success_X=w+both, success_Y=l+both, both_success=both, both_failure=failed,
                  W=w, L=l, discordant=w+l, net=w-l, delta_pp=100*(w-l)/n,
                  mcnemar_p=exact(w, l), ci95_lo_pp=lo, ci95_hi_pp=hi)
    shared = x[:, 0] + y[:, 0] == 2
    assert int(np.count_nonzero(shared)) == both
    timing = dict(n_both_success=both)
    for i, name in ((1, 'wall_s'), (2, 'planning_s')):
        num_x, num_y = int(x[shared, i].sum()), int(y[shared, i].sum())
        for prefix, numerator in (('x_', num_x), ('y_', num_y), ('delta_', num_x-num_y)):
            timing[prefix+name] = numerator/(both*1e9) if both else 'NA'
    return result, timing


def states(data, fast, seed, tasks):
    return (2*data[fast, seed][tasks, :, 0] + data['S', seed][tasks, :, 0]).ravel()


def compute(model, data, counts, instructions, out):
    for seed, comparison in product(SEEDS, CONTRASTS):
        first, second = (data[r, seed] for r in comparison.split('-'))
        delta = (first[..., 0]-second[..., 0]).astype(np.int16)
        bootstrap = (counts @ delta[:, :, None]).squeeze(2)
        pair = dict(model=model, noise_seed=seed, comparison=comparison)
        for scope, indices in SCOPES.items():
            score, timing = matched(first, second, bootstrap, indices)
            out['paired'].append(dict(**pair, scope=scope, **score))
            out['paired_time'].append(dict(**pair, scope=scope, suite='', task_id='', instruction='', **timing))
        for t, (suite, task) in enumerate(TASKS):
            score, timing = matched(first, second, bootstrap, [t])
            task_pair = dict(**pair, suite=suite, task_id=task)
            out['per_task'].append(dict(**task_pair, instruction=instructions[suite, task], **score))
            out['paired_time'].append(dict(**task_pair, scope='task', instruction=instructions[suite, task], **timing))
    for scope, indices in SCOPES.items():
        for fast in 'AB':
            a, b = (states(data, fast, seed, indices) for seed in SEEDS)
            matrix = Counter(zip(a, b))
            assert sum(matrix.values()) == len(indices)*50
            for i, j in product(range(4), repeat=2):
                out['transition'].append(dict(model=model, fast=fast, scope=scope, state_42=STATES[i],
                                              state_43=STATES[j], n=matrix[i, j]))
            discord_a = (a == 1) | (a == 2)
            discord_b = (b == 1) | (b == 2)
            change = dict(same_direction=int((discord_a & (a == b)).sum()),
                          reversed=int((discord_a & discord_b & (a != b)).sum()),
                          flattened=int((discord_a & ~discord_b).sum()),
                          new_disagreement=int((~discord_a & discord_b).sum()),
                          slow_only_both=int(((a == 1) & (b == 1)).sum()))
            for seed, z in zip(SEEDS, (a, b), strict=True):
                fast_only, slow_only, union = [int(test.sum()) for test in (z == 2, z == 1, z != 0)]
                out['complementarity'].append(dict(model=model, fast=fast, scope=scope, noise_seed=seed, n=len(z),
                     fast_only=fast_only, slow_only=slow_only, fast_only_rate=fast_only/len(z),
                     slow_only_rate=slow_only/len(z), union=union, union_rate=union/len(z), **change))
        for path in ROUTES:
            hits = data[path, 42][indices, :, 0] + data[path, 43][indices, :, 0]
            flips = int((hits == 1).sum())
            out['noise'].append(dict(model=model, path=path, scope=scope, n=hits.size,
                                     both_success=int((hits == 2).sum()), flips=flips, flip_rate=flips/hits.size,
                                     only42=int((data[path, 42][indices,:,0] == 1)[hits == 1].sum()),
                                     only43=int((data[path, 43][indices,:,0] == 1)[hits == 1].sum())))


def rows_of(path):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        return list(reader)


def row_key(name, r):
    return tuple(str(r[k]) for k in FIELDS[name])


def same(name, field, a, b):
    if isinstance(a, bool) or field == 'instruction' or str(a) in ('NA', ''):
        return str(a) == b
    if isinstance(a, str) and name != 'per_task_time':
        return a == b
    if name == 'per_task_time' and field in ('model', 'path', 'suite'):
        return a == b
    if field == 'mcnemar_p':
        return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=5e-324)
    return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-11)


def compare(name, expected):
    path = RESULT/f'{name}.csv'
    got = rows_of(path)
    ref = {row_key(name, r): r for r in expected}
    actual = {row_key(name, r): r for r in got}
    assert len(ref) == len(expected) == len(got) == len(actual) and ref.keys() == actual.keys(), (
        name, len(expected), len(actual), list(ref.keys()-actual.keys())[:2], list(actual.keys()-ref.keys())[:2])
    for k, row in ref.items():
        for field, a in row.items():
            b = actual[k][field]
            assert same(name, field, a, b), (name, k, field, a, b)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(expected[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(expected)
    publish(REVIEW/'stats'/path.name, out.getvalue().encode())
    return file_sha(path)


def main():
    decision = ROOT/'plans/decision_42.json'
    assert file_sha(decision) == decision.with_suffix('.sha256').read_text().split()[0]
    models = ('C3', 'M1') if load(decision)['trigger'] else ('C3',)
    instructions = {(r['suite'], r['task']): r['language'] for r in load(CHECK/'eval_tasks.json')['tasks']}
    assert set(instructions) == set(TASKS)
    counts = multiplicities()
    tables = {name: [] for name in FIELDS}
    reference = None
    raw_cases = {}
    expected = placement()
    for model in models:
        data = {}
        for route, seed in product(ROUTES, SEEDS):
            case = f'{model}_{route}{seed}'
            anchors, data[route, seed] = collect(case, tables, expected)
            if reference is None:
                reference = anchors
            assert anchors.keys() == reference.keys() and anchors == reference, case
            task_file = REVIEW/case/'per_task_time.csv'
            raw = CHECK/f'raw_{case}.json'
            raw_cases[case] = file_sha(raw)
            assert file_sha(task_file) == load(raw)['per_task_time_sha256']
            tables['per_task_time'].extend(rows_of(task_file))
        compute(model, data, counts, instructions, tables)
        for j, k in enumerate(ORDER):
            idx = dict(model=model, **{n:reference[k][n] for n in ('suite','task_id','episode','initial_state_sha256',
                       'first_frame_sha256','gpu','worker','wave','slot')})
            for r, seed in product(ROUTES, SEEDS):
                idx[f'{r}{seed}'] = int(data[r,seed][j//50,j%50,0])
            tables['pair_index'].append(idx)
    hashes = {f'{name}.csv': compare(name, table) for name, table in tables.items()}
    rows = {f'{name}.csv': len(table) for name, table in tables.items()}
    report = dict(status='PASS', tables=hashes, rows=rows, raw=raw_cases, topology_sha256=TOPOLOGY,
                  independent={file: file_sha(REVIEW/'stats'/file) for file in hashes},
                  paired_per_case=len(reference), bootstrap=10000, seed=42, disagreements=0)
    publish(CHECK/'pair_review.json', encode(report) + b'\n')
    print('Independent pair review PASS', rows)


if __name__ == '__main__':
    main()
