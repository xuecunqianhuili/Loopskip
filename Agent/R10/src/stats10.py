"""R10: paired continuation analysis of two policies at two independent inference-noise seeds."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from common import OUT, SUITES, read, digest, save, canonical

MODELS = ('C3', 'C6')
PAIRS = (('C6', 'C3'),)
SEEDS = (42, 43)
GROUPS = ('Spatial', 'Object', 'Goal', 'Long')
CONDITIONS = ('C6_only', 'C3_only', 'both_success', 'both_failure')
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


def collect(root, case, seed, model, plan, anchors, behavior):
    path = root / 'results' / case
    run = read(path/'run.json')
    assert (run['protocol_sha256'], run['topology_sha256']) == (plan['protocol_sha256'], plan['topology_sha256'])
    assert run['episodes']==2000 and run['waves']==500 and run['episodes_sha256']==digest(path/'episodes.jsonl')
    assert type(run['reused']) is bool and (model=='C3' or not run['reused'])
    assert run['model']==model and run['noise_seed']==seed and run['case']==case and run['env_seed']==42
    records, requests, batches, positions = {}, [], {}, set()
    with (path/'episodes.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            k = (r['suite'], r['task_id'], r['episode'])
            assert k not in records, (case, 'duplicate', k)
            assert (r['case'], r['noise_seed'], r['env_seed'], r['model']) == (case, seed, 42, model)
            assert all(r[x] == run[x] for x in ('protocol_sha256','topology_sha256','noise_sha256','model_sha256'))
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
            records[k] = (int(r['success']), r['action_sha256'])
            if k[0] == SUITES[-1]:
                behavior.append(dict(case=case, task_id=k[1], episode=k[2], **long_metrics(r['commands'])))
    missing, extra = set(KEYS) - records.keys(), records.keys() - set(KEYS)
    assert not missing and not extra, (case, 'missing', sorted(missing), 'extra', sorted(extra))
    assert positions == set(itertools.product(range(500), range(4)))
    wall = float(run['wall_s'])
    elapsed = float(run['full_elapsed_s'])
    assert elapsed > 0 and wall > 0 and len(requests) <= 4 * len(batches)
    latency = dict(case=case, reused=run['reused'], wall_s=wall, episodes_per_hour=7200000 / wall, batches=len(batches),
                   full_elapsed_s=elapsed, full_episodes_per_hour=7200000 / elapsed,
                   requests=len(requests), mean_requests=len(requests)/2000,
                   padding_fraction=1-len(requests)/(4*len(batches)), peak_GiB=run['peak_GiB'],
                   **percentiles('batch', list(batches.values())), **percentiles('request', requests))
    return records, latency


def bootstrap(wins):
    # Common, task-stratified draws preserve the two-model pairing of every initial state.
    rng = np.random.default_rng(42)
    resamples = np.empty((2, 2, 40, 10000), dtype=np.int16)
    for task in range(40):
        indices = rng.integers(0, 50, size=(10000, 50))
        for s in range(2):
            for m in range(2):
                resamples[s, m, task] = wins[s, m, task][indices].sum(axis=1)
    return resamples


def compare(x, y, boot_delta, tasks):
    x, y = x[tasks].astype(bool), y[tasks].astype(bool)
    n = x.size
    w, l = int((x & ~y).sum()), int((y & ~x).sum())
    p = binomtest(w, w+l, p=0.5, alternative='two-sided').pvalue if w+l else 1.
    lo, hi = np.percentile(boot_delta[tasks].sum(axis=0) * 100. / n, [2.5, 97.5], method='linear')
    return dict(n=n, success_X=int(x.sum()), success_Y=int(y.sum()), both_success=int((x & y).sum()),
                both_failure=int((~x & ~y).sum()), W=w, L=l, discordant=w+l, net=w-l, delta_pp=100*(w-l)/n,
                mcnemar_p=p, ci95_lo_pp=lo, ci95_hi_pp=hi)


def outcome(c6, c3):
    return ('both_success' if c3 else 'C6_only') if c6 else ('C3_only' if c3 else 'both_failure')


def transition_label(a, b, states=CONDITIONS):
    if a in states[:2]:
        if b in states[2:]:
            return 'flattened'
        return 'same_direction' if a == b else 'reversed'
    return 'new_disagreement' if b in states[:2] else 'tied_both_seeds'


def generate(root=OUT, pending_b1=False):
    plan = read(root/'plans/waves.json')
    assert canonical(plan['protocol']) == plan['protocol_sha256']
    assert canonical(plan['protocol']['topology']) == plan['topology_sha256']
    labels = {(r['suite'], r['task']): r['language'] for r in read(root/'checks/eval_tasks.json')['tasks']}
    assert set(labels) == set(TASKS)
    results = root/'results'
    b1 = None if pending_b1 else read(results/'b1.json')
    summaries, latencies, paired, tasks, behavior, index, transitions = [], [], [], [], [], [], []
    anchors = {}
    rows = {}
    wins = np.zeros((2, 2, 40, 50), dtype=np.int8)
    files = {}
    for s, seed in enumerate(SEEDS):
        for m, model in enumerate(MODELS):
            case = f'{model}_{seed}'
            files[case] = digest(results/case/'episodes.jsonl')
            current, latency = collect(root, case, seed, model, plan, anchors, behavior)
            rows[case] = current
            wins[s,m] = np.array([current[k][0] for k in KEYS]).reshape(40,50)
            long = [r for r in behavior if r['case'] == case]
            assert len(long) == 500
            score = int(wins[s,m].sum())
            summaries.append(dict(case=case, model=model, noise_seed=seed, reused=latency['reused'], n=2000, successes=score,
                  success_pct=score/20., gap_1950=1950-score, gap_1970=1970-score,
                  **{g:int(wins[s,m,ix].sum()) for g, ix in SCOPES.items() if g != 'all'},
                  long_short=sum(r['observed']<100 for r in long),
                  **{'long_'+f: np.mean([r[f] for r in long]) for f in ('boundary_mse','inside_mse','switches')}))
            latency['B1_status'] = 'PENDING' if pending_b1 else ('EXCLUSIVE' if b1['exclusive'] else 'SHARED')
            latency['B1_samples'] = 0 if pending_b1 else len(b1['models'][model]['total_ms'])
            for component in B1_FIELDS:
                prefix = 'B1_' + component
                if pending_b1:
                    latency.update({prefix+'_'+p+'_ms':'' for p in ('mean','p50','p95')})
                else:
                    latency.update(percentiles(prefix, b1['models'][model][component+'_ms']))
            latencies.append(latency)
    boot = bootstrap(wins)
    for s, seed in enumerate(SEEDS):
        for x, y in PAIRS:
            i, j = MODELS.index(x), MODELS.index(y)
            delta = boot[s,i] - boot[s,j]
            pair = dict(noise_seed=seed, comparison=x+'-'+y)
            for scope, ix in SCOPES.items():
                paired.append(dict(**pair, scope=scope, **compare(wins[s,i], wins[s,j], delta, ix)))
            for t, (suite, task) in enumerate(TASKS):
                tasks.append(dict(**pair, suite=suite, task_id=task, instruction=labels[suite,task],
                                  **compare(wins[s,i], wins[s,j], delta, [t])))
    for k in KEYS:
        state, frame, gpu, worker, slot, wave = anchors[k]
        record = dict(suite=k[0], task_id=k[1], episode=k[2], initial_state_sha256=hashlib.sha256(state).hexdigest(),
                      first_frame_sha256=frame, gpu=gpu, worker=worker, wave=wave, slot=slot)
        for case, r in rows.items():
            record[case], record[case+'_action_sha256'] = r[k]
        a, b = (outcome(record[f'C6_{n}'], record[f'C3_{n}']) for n in SEEDS)
        index.append(dict(**record, state_42=a, state_43=b, transition=transition_label(a,b)))
    for scope, ix in SCOPES.items():
        counts = Counter((r['state_42'],r['state_43']) for i,r in enumerate(index) if i//50 in ix)
        for a,b in itertools.product(CONDITIONS, repeat=2):
            transitions.append(dict(scope=scope, state_42=a, state_43=b, transition=transition_label(a,b), n=counts[a,b]))
    # The matrix above tracks C6-vs-C3 outcome types. Also track whether seed disagreement
    # within the original C3 itself persists, vanishes, or reverses in C6.
    noise_states = ('42_only', '43_only', 'both_success', 'both_failure')
    def noise_state(row, model):
        i, j = row[model + '_42'], row[model + '_43']
        if i and j: return noise_states[2]
        if not i and not j: return noise_states[3]
        return noise_states[1-i]
    noise = []
    for row in index:
        a,b = (noise_state(row,m) for m in MODELS)
        row.update(noise_C3=a, noise_C6=b, noise_transition=transition_label(a,b,noise_states))
    for scope, ix in SCOPES.items():
        counts = Counter((r['noise_C3'], r['noise_C6']) for i,r in enumerate(index) if i//50 in ix)
        for a,b in itertools.product(noise_states, repeat=2):
            noise.append(dict(scope=scope, C3=a, C6=b, transition=transition_label(a,b,noise_states), n=counts[a,b]))
    tables = dict(summary=summaries, paired=paired, per_task=tasks, transition=transitions, noise_transition=noise, latency=latencies,
                  index=index, long_first100=sorted(behavior, key=lambda r:(r['case'], r['task_id'], r['episode'])))
    for name, records in tables.items():
        save_table(results/(name+'.csv'), records)
    record = dict(episodes_sha256=files, protocol_sha256=plan['protocol_sha256'],
                  bootstrap=dict(statistic='100*(W-L)/n', repeats=10000, seed=42,
                                 draws='PCG64 per task in suite order, then task ID, 10000x50 int64',
                                 interval='percentile 2.5,97.5, linear', suites=list(SUITES)),
                  primary=dict(noise_seed=42, comparison='C6-C3', scope='all', alpha=.05, test='two-sided exact McNemar'),
                  pending_b1=pending_b1, tables={k:digest(results/(k+'.csv')) for k in tables})
    record.update(generator_sha256=digest(__file__), topology_sha256=plan['topology_sha256'],
                  b1_sha256=None if pending_b1 else digest(results/'b1.json'),
                  reused={r['case']:r['reused'] for r in summaries})
    save(root/'checks/analysis.json',record)
    print('R10 complete-case analysis', {k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pending-b1', action='store_true')
    generate(pending_b1=parser.parse_args().pending_b1)
