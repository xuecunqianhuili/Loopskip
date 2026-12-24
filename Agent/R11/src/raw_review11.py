"""Independent CPU review from wave, journal and action evidence, without evaluator imports."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

if not __debug__:
    raise RuntimeError('Disable interpreter optimization for the review')

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / 'checks'
RESULT = ROOT / 'results'
REVIEW = ROOT / 'review'
LIMIT = dict(libero_spatial=400, libero_object=400, libero_goal=400, libero_10=700)
TASKS = [(s, t) for s in LIMIT for t in range(10)]
EXPECTED = {(s, t, i) for s, t in TASKS for i in range(50)}
HISTORICAL = '98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
ORIGINAL_TOPOLOGY = 'ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b'
TOPOLOGY = 'c9948eaef202a37afee28b5c11170a0df6cb38b20528cca30481ea1a9ba53961'
WORKER_GPU = (0, 1, 2, 3, 4, 5, 6, 3)
STATS = 'd5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
C3 = '97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
SKIP = [0, 1, 2, 15, 16, 17, 18, 19, 20, 22, 24, 26, 27, 28, 29]
BLOCK = [0, 1, 2] + [3, 4, 5, 6, 7, 8] * 4 + [9, 10, 11]
SCHEDULE = dict(
    S=(4, 5, [6, 6, 6, 6], list(range(30)), 150),
    C=(4, 2, [6, 6, 6, 6], list(range(30)), 60),
    A=(2, 2, [6, 6], [0, 1, 2, *range(15, 30)], 36),
    B=(2, 2, [6, 3], SKIP, 30))
CLOCKS = {'episode_ns', 'request_ns', 'batch_ns', 'batch_ms', 'request_ms', 'planning_s', 'wall_s'}
HEX64 = re.compile('[0-9a-f]{64}').fullmatch


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    with path.open('rb') as f:
        return json.load(f)


def encode(obj, sort=True):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=sort, separators=(',', ':')).encode()


def signature(obj):
    return sha(encode(obj))


def publish(path, data):
    """A repeat review must reconstruct exactly the same bytes."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert path.read_bytes() == data, path
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    assert tmp.read_bytes() == data
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def trajectory(rows):
    return signature([{k: v for k, v in r.items() if k not in CLOCKS} for r in rows])


def key(row):
    return row['suite'], row['task_id'], row['episode']


def key_index(rows):
    data = {}
    for r in rows:
        ident = key(r)
        assert ident not in data
        data[ident] = r
    assert set(data) == EXPECTED
    return data


def inspect_placement():
    """Only logical worker 7 moves, preserving all 500 waves and their four original slots."""
    manifest = ROOT / 'plans/manifest.json'
    assert manifest.with_suffix('.sha256').read_text().split()[0] == file_sha(manifest)
    m = load(manifest)
    p = m['protocol']
    assert signature(p) == m['protocol_sha256'] != HISTORICAL
    assert m['origin'] == HISTORICAL and m['excluded_gpus'] == [7]
    assert m['prior_manifest'] == file_sha(REVIEW/'eight_gpu/plans/manifest.json')
    assert signature(p['topology']) == m['topology_sha256'] == TOPOLOGY
    assert file_sha(ROOT/'plans/waves.json') == m['waves_source_sha256']
    old = load(ROOT/'plans/waves.json')['protocol']
    assert signature(old) == HISTORICAL
    assert signature(old['topology']) == ORIGINAL_TOPOLOGY
    expected = [dict(old['topology'][gpu], worker=worker) for worker, gpu in enumerate(WORKER_GPU)]
    assert p['topology'] == expected
    assert p['waves'] == [dict(w, gpu=WORKER_GPU[w['worker']]) for w in old['waves']]
    assert len(p['waves']) == 500 and {w['gpu'] for w in p['waves']} == set(range(7))
    assert [w['wave'] for w in p['waves']] == list(range(500))
    assert p['repeat'] == old['repeat'] == list(range(0, 496, 62))
    return m


def inspect_plan(case):
    import torch
    assert re.fullmatch('(C3|M1)_[SCAB]4[23]', case)
    model, path, seed = case[:2], case[3], int(case[-2:])
    m = inspect_placement()
    p = m['protocol']
    for name, h in p['code'].items():
        assert file_sha(ROOT/name) == h, name
    assert p['horizon_limits'] == LIMIT and p['stats'] == STATS
    assert p['commit'] == 'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    assert (p['H'], p['E'], p['Kv'], p['batch'], p['env_seed'], p['settling']) == (8, 8, 4, 4, 42, 30)
    assert p['amp'] == 'bf16' and p['weights'] == 'fp32' and not p['gpu_graph'] and not p['mujoco_offsamples']
    tasks = CHECK/'eval_tasks.json'
    assert p['tasks_sha256'] == file_sha(tasks)
    instructions = {(t['suite'], t['task']): t['language'] for t in load(tasks)['tasks'] if t['count'] == 50}
    assert set(instructions) == set(TASKS)
    k, n, core, slots, blocks = SCHEDULE[path]
    route = dict(K=k, N=n, d=1/n, core=core, slots=slots, action_blocks=blocks)
    assert route == m['paths'][path] and signature(route) == m['path_sha256'][path]
    weight = Path(m['C3']) if model == 'C3' else ROOT/'weights/M1_merged.pt'
    weight_sha = file_sha(weight)
    assert weight_sha == (C3 if model == 'C3' else load(CHECK/'merge_M1.json')['sha256'])
    noise = torch.randn((1, 8, 7), generator=torch.Generator(device='cpu').manual_seed(seed), dtype=torch.float32)
    assert sha(noise.numpy().tobytes()) == m['noise'][str(seed)]
    spec = dict(case=case, model=model, model_sha256=weight_sha, path=path, path_sha256=signature(route),
                env_seed=42, noise_seed=seed, noise_sha256=m['noise'][str(seed)], protocol_sha256=signature(p),
                topology_sha256=TOPOLOGY, K=k, N=n, d=1/n, action_slots=slots, action_blocks=blocks)
    assert spec == load(RESULT/case/'spec.json')
    gate = load(CHECK/f'gates_{model}.json')
    assert gate['sha256'] == weight_sha and gate['status'] == gate['G1'] == gate['G2'] == 'PASS'
    for b in (4, 3, 1):
        trace = gate['traces'][f'{seed}/{b}/{path}']
        assert trace['visual_calls'] == 30 and trace['video_ids'] == BLOCK
        assert trace['action_calls'] == blocks and trace['k_reads'] == trace['v_reads'] == [slots] * n
        assert trace['action_ids'] == trace['ffn_ids'] == [BLOCK[j] for j in slots] * n
        assert trace['d'] == [float(np.float32(1/n))] * n
        assert trace['native_times'] == [1000 - j*(1000/n) for j in range(n)]
        assert trace['bitwise'] and trace['reference'] == trace['deployed']
    if seed == 43:
        sel = ROOT/'plans/selection_42.json'
        assert file_sha(sel) == sel.with_suffix('.sha256').read_text().split()[0]
    return p, spec, instructions


def verify_row(r, spec, identities, instructions):
    assert all(r[k] == v for k, v in {**spec, **identities}.items())
    assert r['instruction'] == instructions[key(r)[:2]]
    state = np.asarray(r['initial_state'], dtype='<f8')
    assert state.ndim == 1 and state.size and np.isfinite(state).all()
    assert sha(state.tobytes()) == r['initial_state_sha256']
    a = np.asarray(r['commands'], dtype='<f4')
    steps = len(a)
    assert a.shape == (steps, 7) and r['steps'] == steps and 1 <= steps <= LIMIT[r['suite']]
    assert type(r['success']) is bool and r['terminal'] == ('success' if r['success'] else 'timeout')
    assert r['success'] or steps == LIMIT[r['suite']]
    assert sha(a.tobytes()) == r['action_sha256']
    q = len(range(0, steps, 8))
    assert r['requests'] == q
    for field in ('plans', 'raw_plans', 'plan_sha256', 'raw_plan_sha256', 'rgb_sha256', 'proprio_sha256',
                  'camera_sha256', 'active_slots', 'batch_ns', 'batch_ms', 'request_ns', 'request_ms'):
        assert len(r[field]) == q, (key(r), field)
    raw = np.asarray(r['raw_plans'], dtype='<f4')
    plans = np.asarray(r['plans'], dtype='<f4')
    assert np.isfinite(raw).all() and raw.shape == plans.shape == (q, 8, 7)
    assert [sha(u.tobytes()) for u in raw] == r['raw_plan_sha256']
    assert [sha(u.tobytes()) for u in plans] == r['plan_sha256']
    raw[..., 6] = np.sign(1 - 2*raw[..., 6])
    assert raw.tobytes() == plans.tobytes() and a.tobytes() == raw.reshape(-1, 7)[:steps].tobytes()
    assert r['first_frame_sha256'] == r['rgb_sha256'][0]
    assert all(HEX64(v) for v in r['rgb_sha256'] + r['proprio_sha256'])
    for cameras in r['camera_sha256']:
        assert {'agentview', 'wrist'} == set(cameras) and all(HEX64(v) for v in cameras.values())
    k, n, core, slots, layers = SCHEDULE[r['path']]
    assert r['visual_slots'] == slots*n and r['physical_ids'] == [BLOCK[j] for j in slots]*n
    assert r['core'] == core and r['loop_calls'] == q*k*n and r['action_calls'] == q*layers
    assert r['vision_calls'] == q*30
    start, end = r['episode_ns']
    elapsed = (end - start)*1e-9
    assert elapsed == r['wall_s'] and 0 < elapsed
    planning = 0
    last = start
    for i in range(q):
        x, y = r['request_ns'][i]
        u, v = r['batch_ns'][i]
        assert last <= x <= u < v <= y <= end
        assert (v-u)*1e-6 == r['batch_ms'][i] and (y-x)*1e-6 == r['request_ms'][i]
        planning += y-x
        last = y
    assert 0 < planning*1e-9 == r['planning_s'] <= elapsed
    return dict(success=int(r['success']), wall_s=elapsed, planning_s=planning*1e-9, steps=steps,
                requests=q, action_calls=layers*q, loop_calls=k*n*q)


@lru_cache(maxsize=16)
def journals(file):
    by_wave = defaultdict(list)
    with file.open('rb') as f:
        for line in f:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # A partial trailing journal line is possible after a killed writer.
                assert not line.endswith(b'\n') and not f.read()
                break
            by_wave[event['wave']].append(event)
    return by_wave


def verify_wave(file, w, phase, p, spec, instructions):
    data = load(file)
    assert data.pop('entry_sha256') == signature(data)
    rows, ex = data['rows'], data['execution']
    assert signature(rows) == data['sha256'] and len(rows) == 4
    wave = p['waves'][w]
    top = p['topology'][wave['worker']]
    assert ex['signature'] == spec and ex['topology'] == top
    assert w == wave['wave'] and top['gpu'] == wave['gpu']
    jobdir = ROOT/'logs/eval'/spec['case']/phase/ex['attempt']
    job = load(jobdir/'execution.json')
    worker, gpu = top['worker'], top['gpu']
    assert worker == wave['worker'] and gpu == WORKER_GPU[worker]
    proc = job['processes'][str(worker)]
    assert proc['worker'] == worker and proc['gpu'] == gpu
    assert ex['worker_pid'] == proc['pid'] and job['signature'] == spec
    assert (jobdir/f'gpu{worker}.log').is_file()
    events = journals(jobdir/f'gpu{worker}_events.jsonl')[w]
    assert events and all(e['pid'] == ex['worker_pid'] and e['gpu'] == gpu and e['worker'] == worker for e in events)
    start, = [e for e in events if e['phase'] == 'wave_start']
    assert start['slots'] == wave['slots']
    dispatched = [e for e in events if e['phase'] == 'dispatched']
    ended = [e for e in events if e['phase'] == 'slot_end']
    assert sorted(e['slot'] for e in ended) == [0, 1, 2, 3]
    for e in ended:
        assert all(e[f] == rows[e['slot']][f] for f in ('steps', 'terminal', 'action_sha256'))
    commits = [e for e in events if e['phase'] == 'committed']
    if commits:
        assert len(commits) == 1 and commits[0]['sha256'] == data['sha256']
    else:
        assert job['status'] in ('ORPHANED', 'INTERRUPTED')
    summary = []
    for i, (r, slot) in enumerate(zip(rows, wave['slots'], strict=True)):
        assert slot['slot'] == i
        summary.append(verify_row(r, spec, dict(**slot, **top, wave=w), instructions))
    count = max(item['requests'] for item in summary)
    assert len(dispatched) == count
    batches = []
    for j, dispatch in enumerate(dispatched):
        active = [i for i, item in enumerate(summary) if item['requests'] > j]
        assert dispatch['plan'] == j and dispatch['active'] == active
        assert dispatch['hashes'] == [rows[i]['plan_sha256'][j] for i in active]
        a, b = rows[active[0]]['batch_ns'][j]
        for i in active:
            assert rows[i]['active_slots'][j] == active and rows[i]['batch_ns'][j] == [a, b]
        batches.append((b-a)*1e-6)
    return data, summary, batches


def review_g3(case, p, spec, instructions):
    gate = load(CHECK/f'G3_{case}.json')
    rep = CHECK/f'repeat_{case}.json'
    recovery = CHECK/f'restart_{case}.json'
    assert gate['spec'] == spec and gate['repeat_sha256'] == file_sha(rep)
    assert gate['restart_sha256'] == file_sha(recovery)
    repeat, restart = load(rep), load(recovery)
    assert gate['status'] == repeat['status'] == restart['status'] == 'PASS'
    assert gate['differences'] == repeat['differences'] == restart['overwritten'] == 0
    assert gate['excluded_from_formal'] == 64 and restart['recovered'] == restart['new'] == 4
    assert repeat['spec'] == spec and sorted(repeat['ignored']) == sorted(CLOCKS)
    assert restart['repeat_sha256'] == file_sha(rep)
    for field in ('manager', 'attempt', 'worker'):
        assert {x[field] for x in restart['preserved']}.isdisjoint(y[field] for y in restart['resumed'])
    ids = p['repeat']
    assert [x['wave'] for x in restart['preserved'] + restart['resumed']] == ids
    trajectories = {}
    suites, pad = set(), set()
    for j, (w, report) in enumerate(zip(ids, repeat['waves'], strict=True)):
        assert report['wave'] == w and report['gpu'] == WORKER_GPU[j]
        assert p['waves'][w]['worker'] == j
        copies = []
        for i, label in enumerate(('repeatA', 'repeatB')):
            phase = 'repeatA' if (j < 4) == (i == 0) else 'repeatB'
            file = CHECK/'repeat'/case/label/f'wave_{w:03d}.json'
            assert file_sha(file) == report['files'][i]
            if not i:
                receipt = (restart['preserved'] + restart['resumed'])[j]
                assert receipt['sha256'] == report['files'][i]
                assert receipt['attempt'] == report['attempts'][0] and receipt['worker'] == report['workers'][0]
                attempt = ROOT/'logs/eval'/case/phase/receipt['attempt']/'execution.json'
                assert receipt['manager'] == load(attempt)['manager']
            data, _, _ = verify_wave(file, w, phase, p, spec, instructions)
            rows, ex = data['rows'], data['execution']
            assert trajectory(rows) == report['sha256']
            assert report['workers'][i] == ex['worker_pid'] and report['attempts'][i] == ex['attempt']
            copies.append(ex)
            suites.update(row['suite'] for row in rows)
            if len(set(row['requests'] for row in rows)) > 1:
                pad.add(WORKER_GPU[j])
        assert len(set(report['workers'])) == len(set(report['attempts'])) == 2
        assert set(copies[0]['clients']).isdisjoint(copies[1]['clients'])
        trajectories[w] = report['sha256']
    assert suites == set(LIMIT) and pad and sorted(pad) == repeat['padding_gpus']
    return trajectories


def per_task(items, instructions, spec):
    out = io.StringIO()
    fields = ('model', 'path', 'noise_seed', 'suite', 'task_id', 'instruction', 'n', 'success', 'success_rate',
              'mean_wall_s', 'p50_wall_s', 'p95_wall_s', 'mean_planning_s', 'mean_request_ms',
              'success_mean_wall_s', 'success_n', 'mean_steps', 'mean_requests', 'mean_loop_calls', 'mean_action_calls')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(fields)
    for suite, task in TASKS:
        group = [items[suite, task, i] for i in range(50)]
        times = [v['wall_s'] for v in group]
        successful = [v['wall_s'] for v in group if v['success']]
        planning = [v['planning_s'] for v in group]
        queries = sum(v['requests'] for v in group)
        writer.writerow([spec['model'], spec['path'], spec['noise_seed'], suite, task, instructions[suite, task],
                         len(group), len(successful), len(successful)/len(group), fmean(times),
                         *np.percentile(times, [50, 95]), fmean(planning), 1000*sum(planning)/queries,
                         fmean(successful) if successful else 'NA', len(successful),
                         *[fmean(v[k] for v in group) for k in ('steps', 'requests', 'loop_calls', 'action_calls')]])
    return out.getvalue().encode()


def pairing_record(r):
    out = {k: r[k] for k in ('suite', 'task_id', 'episode', 'initial_state_sha256', 'first_frame_sha256',
                             'gpu', 'worker', 'uuid', 'egl', 'pci', 'wave', 'slot')}
    out.update(cameras=r['camera_sha256'][0], proprio=r['proprio_sha256'][0])
    return out


def pair_evidence(case, rows):
    """Both sets must be complete before comparing exact states at identical logical keys."""
    model, route, seed = case[:2], case[3], case[-2:]
    order = 'SCAB' if seed == '42' else 'BACS'
    peers = [f'{model}_{p}{seed}' for p in order[:order.index(route)]]
    if seed == '43':
        peers.extend([case[:-2] + '42', model + '_S42'])
    if model == 'M1':
        peers.extend(['C3_' + route + seed, 'C3_S42'])
    current = key_index(rows)
    paired = {}
    for peer in dict.fromkeys(peers):
        other = REVIEW/peer/'pairing.jsonl'
        prior = load(CHECK/f'raw_{peer}.json')
        assert prior['status'] == 'PASS' and prior['pairing_sha256'] == file_sha(other)
        assert prior['episodes_sha256'] == file_sha(RESULT/peer/'episodes.jsonl')
        with other.open('rb') as f:
            reference = key_index(json.loads(line) for line in f)
        assert len(current) == len(reference) == 2000 and current.keys() == reference.keys()
        for idx in sorted(EXPECTED):
            assert current[idx] == reference[idx], (case, peer, idx, current[idx], reference[idx])
        paired[peer] = dict(total=2000, each_task=50, each_suite=500, mismatches=0,
                            pairing_sha256=prior['pairing_sha256'])
    return paired


def compare_history(case, rows, old_file):
    previous = load(old_file)
    assert previous['sha256'] == signature(previous['rows'])
    assert case in ('C3_S42', 'C3_S43')
    changes = []
    for r, hist in zip(rows, previous['rows'], strict=True):
        assert key(r) == key(hist)
        assert hist['topology_sha256'] == ORIGINAL_TOPOLOGY and r['topology_sha256'] == TOPOLOGY
        assert hist['gpu'] == hist['worker'] == r['worker'] and r['gpu'] == WORKER_GPU[r['worker']]
        ignored = CLOCKS | {'case', 'model', 'protocol_sha256', 'topology_sha256'}
        if r['worker'] == 7:
            ignored.update(('gpu', 'uuid', 'pci', 'egl'))
        changed = sorted(k for k, v in hist.items() if k not in ignored and v != r[k])
        if changed:
            changes.append(dict(key=list(key(r)), fields=changed))
    return changes


def stats_ms(values):
    return dict(mean=fmean(values), p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)))


def review(case):
    p, spec, instructions = inspect_plan(case)
    folder = RESULT/case
    run = load(folder/'run.json')
    assert all(run[k] == v for k, v in spec.items()) and run['reused'] is False
    assert run['episodes'] == 2000 and run['waves'] == 500
    assert run['G3_sha256'] == file_sha(CHECK/f'G3_{case}.json')
    repeats = review_g3(case, p, spec, instructions)
    source = ROOT/'recordings'/case
    files = sorted(source.glob('wave_*.json'))
    assert [f.name for f in files] == [f'wave_{w:03d}.json' for w in range(500)]
    assert {f.name: file_sha(f) for f in files} == run['wave_sha256']
    episodes = folder/'episodes.jsonl'
    assert file_sha(episodes) == run['episodes_sha256']
    samples, pair = {}, []
    all_batch_ms, all_request_ms = [], []
    historical = case in ('C3_S42', 'C3_S43')
    changes = []
    peaks, reserves = [], []
    histogram = Counter()
    with episodes.open('rb') as f:
        for w, path in enumerate(files):
            data, summary, batches = verify_wave(path, w, 'formal', p, spec, instructions)
            peaks.append(data['peak_GiB'])
            reserves.append(data['reserved_GiB'])
            all_batch_ms.extend(batches)
            rows = data['rows']
            if w in repeats:
                assert repeats[w] == trajectory(rows), (case, 'repeat vs formal', w)
            if historical:
                changes.extend(compare_history(case, rows,
                    ROOT.parent/'R09/recordings'/('C_' + case[-2:])/path.name))
            for j in range(len(batches)):
                histogram[sum(r['requests'] > j for r in rows)] += 1
            for r, metrics in zip(rows, summary, strict=True):
                # Validate byte-preserving export, including array values and negative zero.
                assert f.readline() == encode(r, sort=False) + b'\n', (case, w, key(r))
                idx = key(r)
                assert idx not in samples
                samples[idx] = metrics
                pair.append(pairing_record(r))
                all_request_ms.extend((b-a)*1e-6 for a, b in r['request_ns'])
        assert f.read() == b''
    assert set(samples) == EXPECTED
    assert max(peaks) == run['peak_GiB'] and max(reserves) == run['reserved_GiB']
    if historical:
        diagnosis = load(CHECK/f'history_{case}.json')
        assert diagnosis['changes'] == changes and diagnosis['differences'] == len(changes)
        assert diagnosis['status'] == ('DRIFT' if changes else 'PASS')
    jobs = [load(ROOT/file) for file in run['attempts']]
    assert jobs and all(j['signature'] == spec and j['stage'] == 'formal' for j in jobs)
    active = sum(j['active_s'] for j in jobs)
    elapsed = (max(j['end_ns'] for j in jobs)-min(int(j['attempt']) for j in jobs))*1e-9
    observed = max(w['peak_MiB'] for j in jobs for w in j['processes'].values())
    assert observed == run['nvml_peak_MiB']
    assert run['wall_s'] == active and run['full_elapsed_s'] == elapsed
    assert run['episodes_per_hour'] == 7200000/active and run['full_episodes_per_hour'] == 7200000/elapsed
    requests, batches = len(all_request_ms), len(all_batch_ms)
    assert sum(k*v for k, v in histogram.items()) == requests == sum(r['requests'] for r in samples.values())
    assert sum(histogram.values()) == batches
    paired = pair_evidence(case, pair)
    table = REVIEW/case/'per_task_time.csv'
    evidence = REVIEW/case/'pairing.jsonl'
    publish(table, per_task(samples, instructions, spec))
    publish(evidence, b''.join(encode(it) + b'\n' for it in pair))
    suites = {s: sum(r['success'] for idx, r in samples.items() if idx[0] == s) for s in LIMIT}
    report = dict(
        status='PASS', case=case, model_sha256=spec['model_sha256'], waves=500, episodes=len(samples),
        topology_sha256=TOPOLOGY, episodes_by_physical_gpu=dict(Counter(r['gpu'] for r in pair)),
        episodes_by_worker=dict(Counter(r['worker'] for r in pair)),
        success=sum(suites.values()), long_success=suites['libero_10'], suite_success=suites,
        valid_steps=sum(r['steps'] for r in samples.values()), requests=requests, batches=batches,
        batch_active_histogram=dict(histogram), padding_rate=1-requests/(4*batches),
        batch_ms=stats_ms(all_batch_ms), request_ms=stats_ms(all_request_ms),
        mean_wall_s=fmean(v['wall_s'] for v in samples.values()),
        mean_planning_s=fmean(v['planning_s'] for v in samples.values()),
        max_allocated_GiB=max(peaks), max_reserved_GiB=max(reserves), nvml_peak_MiB=observed,
        net_s=active, elapsed_s=elapsed, episodes_per_hour=7200000/active, full_episodes_per_hour=7200000/elapsed,
        attributed_action_calls=sum(r['action_calls'] for r in samples.values()),
        physical_B4_action_calls=batches*spec['action_blocks'], physical_B4_vision_calls=batches*30,
        per_task_time_sha256=file_sha(table), pairing_sha256=file_sha(evidence), paired_cases=paired,
        G3_pairs=32, G3_difference=0, formal_vs_G3_difference=0, historical_differences=len(changes) if historical else None,
        manifest_sha256=file_sha(ROOT/'plans/manifest.json'), episodes_sha256=file_sha(episodes),
        run_sha256=file_sha(folder/'run.json'), waves_index_sha256=signature(run['wave_sha256']))
    publish(CHECK/f'raw_{case}.json', encode(report) + b'\n')
    print(case, 'raw review PASS', 'episodes', len(samples), 'success', report['success'], 'Long', report['long_success'],
          'pairs', list(paired), 'historical differences', report['historical_differences'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('case')
    review(parser.parse_args().case)
