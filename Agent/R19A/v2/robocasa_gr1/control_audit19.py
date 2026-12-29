#!/usr/bin/env python3
"""Read signed GR1 rows only. Stdout is deterministic JSON for the original window."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
V2, A, AGENT, ROOT = HERE.parents[:4]
R13A = AGENT / 'R13A'
R13B = AGENT / 'R13B'
GR = 'robocasa_gr1'
ORIGINAL = R13B / GR / 'official_e_fp32'
ROWS = V2 / 'results' / GR
CHECKS = V2 / 'checks' / GR
PHASH = '30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658'
HHASH = '21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a'
SHAPES = {'action.' + k: [1, 12, n] for k, n in
          [('left_arm', 7), ('right_arm', 7), ('left_hand', 6), ('right_hand', 6), ('waist', 3)]}
CASES = ('F60', 'U36', 'P42', 'BS2-42')
FIRST, SNAPSHOT = 555, 584


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def sig(obj):
    return sha(json.dumps(obj, separators=(',', ':'), sort_keys=True, allow_nan=False).encode())


def doc(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == expected, path)
    return json.loads(raw)


def signed(path, expected=None):
    obj = doc(path, expected)
    require(obj['sha256'] == sig(obj['data']), path)
    return obj['data']


def evidence():
    vendor = R13A / 'vendor/gr1'
    casa = vendor / 'robocasa-gr1-tabletop-tasks/robocasa'
    tabletop = casa / 'environments/tabletop'
    star = vendor / 'starVLA/examples/simBenchmarks/Robocasa_tabletop/eval_files'
    official = ROOT / 'third_git/LoopedWAM/experiments' / GR
    accel = R13B / 'shared/accel'
    paths = [
        official / 'eval_robocasa_gr1.py', official / 'sim_client.py',
        vendor / 'robosuite/robosuite/environments/base.py',
        star / 'simulation_env.py', star / 'wrappers/multistep_wrapper.py',
        R13A / 'env/gr1/lib/python3.10/site-packages/gymnasium/vector/sync_vector_env.py',
        casa / 'utils/gym_utils/gymnasium_groot.py', casa / 'utils/gym_utils/gymnasium_basic.py',
        tabletop / 'tabletop.py', tabletop / 'tabletop_24dc.py',
        *(tabletop / ('tabletop_' + name + '_pnp.py') for name in ('microwave', 'cabinet', 'drawer')),
        *(R13A / 'src' / name for name in ('gr1_sim.py', 'worker.py', 'bridge.py')),
        *(ORIGINAL / 'eval' / name for name in ('fastpath.py', 'service.py', 'sim_entry.py', 'metrics.py')),
        accel / 'harness/native_harness.py',
        accel / 'vendor/ultrafast/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py',
        A / 'gr1_render/v1/simulator.py',
        *(V2 / 'src' / (name + '19.py') for name in ('episodes', 'request', 'paths', 'resident', 'service')),
    ]
    return {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in paths}


@lru_cache(None)
def binding(case):
    m = doc(ROWS / case / 'signature.json')
    require((m['domain'], m['case'], m['route'], m['protocol'], m['N'], m['H'], m['B'], m['d'])
            == (GR, case, 'E-' + case, PHASH, 2, 32, 1, 0.5), case)
    for file in ('episodes19.py', 'service19.py', 'paths19.py'):
        require(m['code'][file] == sha((V2 / 'src' / file).read_bytes()), file)
    return m


@lru_cache(None)
def device_gate(uuid, case):
    g = doc(CHECKS / 'gates' / (uuid + '.json'))
    m = binding(case)
    require(g['status'] == 'PASS' and g['device']['uuid'] == uuid and g['code'] == m['code']
            and g['protocol_sha256'] == PHASH and g['weight'] == m['weight'], uuid)
    for test in g['tests']:
        trace = test['test']['paths'][case]
        require(trace['byte_equal'] and trace['graph_replays'] == 1
                and trace['evidence']['prefills'] == 1, (case, uuid, 'native trace'))
    return sig(g)


@lru_cache(None)
def placement(uuid):
    f = CHECKS / 'resident_v1' / (uuid + '.json')
    g = signed(f)
    b = g['binding']
    require(g['status'] == 'PASS' and g['memo'] is False and b['domain'] == GR and b['uuid'] == uuid
            and b['script'] == sha((V2 / 'src/resident19.py').read_bytes())
            and b['entry'] == sha((V2 / 'src/request19.py').read_bytes()), uuid)
    return b['script'], sha(f.read_bytes())


def accounting(row, data, old, noise, request_sha):
    name = row['route'], row['id']
    t = row['trial']
    require(row['domain'] == GR and row['mode'] == 'tabletop' and type(row['success']) is bool, name)
    require(row['id'] == f"{t['cell']:03d}-{t['trial']:03d}" and
            (t['benchmark'], t['B'], t['slot'], t['limit'], t['env_seed'], t['noise_seed'],
             t['task'], t['cell'], t['trial']) ==
            ('gr1', 1, 0, 720, 0, 42, row['task'], row['cell'], row['trial_index']), name)
    plans, commands, steps = data['plans'], data['commands'], data['steps']
    n = len(plans)
    require(0 < steps <= 720 and steps == len(commands) == sum(p['executed'] for p in plans)
            and row['queries'] == n == row['graph_replays'] == (steps + 11) // 12
            and all(p['executed'] == 12 for p in plans[:-1]) and 1 <= plans[-1]['executed'] <= 12, name)
    require((steps == 720 and row['termination'] == 'horizon') or
            (steps < 720 and row['termination'] in ('terminated', 'truncated')), name)
    require(t['initial_obs'] == plans[0]['raw_sha256'], name)
    if old:
        require(all(c['shape'] == [29] and c['dtype'] == 'float64' for c in commands), name)
        commands = [c['sha256'] for c in commands]
    require(all(re.fullmatch('[0-9a-f]{64}', c) for c in commands), name)
    how = 'R13B' if old else plans[0].get('placement', 'layer-wise')
    for p in plans:
        require(p['noise'] == noise and re.fullmatch('[0-9a-f]{64}', p['raw_sha256']) and
                {k: v['shape'] for k, v in p['action'].items()} == SHAPES, name)
        if not old:
            require(p['t5_calls'] == 1 and p['request_src'] == request_sha and p['seconds'] > 0 and
                    p['chunk']['shape'] == [32, 29], name)
            if how == 'resident_v1':
                require(p['placement'] == how and (p['placement_src'], p['resident_gate']) ==
                        placement(row['hardware']['uuid']), name)
            else:
                require(how == 'layer-wise' and not {'placement', 'placement_src', 'resident_gate'} & p.keys(), name)
    times = data['plan_seconds'] if old else [p['seconds'] for p in plans]
    require(n == len(times) and math.isclose(sum(times), row['planning_s']) and
            0 < row['planning_s'] <= row['episode_s'], name)
    raw = [p['raw_sha256'] for p in plans]
    distinct_input = None if old else len({(p['image']['sha256'], p['state']['sha256']) for p in plans})
    return dict(route=name[0], id=name[1], replay=row['graph_replays'], steps=steps, queries=n,
                success=row['success'], termination=row['termination'], finished=row['finished'],
                repeat_raw=n - len(set(raw)), repeat_processed=None if old else n - distinct_input, adjacent_raw=sum(a == b for a, b in zip(raw, raw[1:])),
                short_plans=sum(p['executed'] < 12 for p in plans), placement=how,
                setup=row.get('setup_s'), wait=row.get('simulation_wait_s'), planning=row['planning_s'],
                episode=row['episode_s'], part=(name[0], row['cell'], row['producer_pid'], row['hardware']['uuid']),
                start=t['trial'], ordinal=row.get('finished_s'), identity=(row['pairing_key'], row['scene_digest']))


def history(protocol):
    verified = doc(A / 'gr1_render/verified.json')
    file = A / 'gr1_render/partial-F60.jsonl'
    require(verified['closed_by_owner'] and verified['partial_path'] == str(file)
            and verified['partial_sha256'] == sha(file.read_bytes()) == HHASH, 'unverified archive')
    archive = [json.loads(line) for line in file.read_bytes().splitlines()]
    require(len(archive) == verified['partial_count'] == 264, 'historical row count')
    result = []
    for row in archive:
        f = ORIGINAL / 'results' / protocol['reference_signature'] / 'C' / (row['id'] + '.json')
        require(str(f) == row['file'] and row['route'] == 'E-F60', f)
        data = signed(f, row['file_sha256'])
        a = data['acceleration']
        require(data['route'] == 'C' and data['kind'] == 'full' and data['sig'] == protocol['reference_signature']
                and a['batch'] == 1 and a['lane'] in (0, 1)
                and a['requests'] == a['graph_replays'] == row['queries'] == row['graph_replays']
                and all(row[k] == data[k] for k in ('trial', 'steps', 'success', 'termination', 'queries',
                                                     'planning_s', 'episode_s', 'finished')), f)
        item = accounting(row, data, True, protocol['noise']['sha256'], None)
        item['file_sha256'] = row['file_sha256']
        item['service_lane'] = a['lane']
        result.append(item)
    return result


def new_rows(protocol, live):
    request_sha = sha((V2 / 'src/request19.py').read_bytes())
    result = []
    for c in CASES:
        for file in sorted((ROWS / c / 'rows').glob('*.json')):
            raw = file.read_bytes()
            obj = json.loads(raw)
            row = obj['data']
            if not live and row['finished_s'] > CUTOFF:
                continue
            require(sig(row) == obj['sha256'] and row['id'] == file.stem and row['route'] == 'E-' + c
                    and row['sig'] == sig(binding(c)) and row['gate'] == device_gate(row['hardware']['uuid'], c), file)
            r = accounting(row, row, False, protocol['noise']['sha256'], request_sha)
            r['file_sha256'] = sha(raw)
            result.append(r)
    result.sort(key=lambda r: (r['ordinal'], r['route'], r['id']))
    require(len(result) >= SNAPSHOT and (live or len(result) == SNAPSHOT), 'snapshot boundary')
    require(result[FIRST-1]['finished'] == '2026-12-27T14:43:47+08:00', '555 boundary')
    return result


def summary(rows):
    def counts(k):
        return dict(Counter(r[k] for r in rows))

    def ranges(x):
        return {k: [min(r[k] for r in x), max(r[k] for r in x)] for k in ('steps', 'queries')}

    result = dict(n=len(rows), routes=counts('route'), steps=counts('steps'), queries=counts('queries'),
                  termination=counts('termination'), placement=counts('placement'),
                  outcome_ranges={str(outcome): ranges(x) for outcome in (False, True)
                                  if (x := [r for r in rows if r['success'] == outcome])},
                  totals={k: sum(r[k] for r in rows) for k in
                          ('steps', 'queries', 'replay', 'short_plans', 'repeat_raw', 'adjacent_raw')},
                  signed_files_digest=sig([[r['route'], r['id'], r['file_sha256']] for r in rows]))
    result['by_route'] = {
        route: {key: sum(r[key] for r in rows if r['route'] == route)
                for key in ('steps', 'queries', 'replay', 'repeat_raw', 'short_plans')}
        for route in result['routes']
    }
    if rows[0]['setup'] is None:
        result.update(service_lane=counts('service_lane'))
    else:
        heads, next_rows = {}, []
        for r in rows:
            if r['part'] in heads:
                next_rows.append(r)
            else:
                heads[r['part']] = r
        result.update(through=rows[-1]['finished'], through_s=rows[-1]['ordinal'],
                      t5_calls=result['totals']['queries'],
                      repeat_processed_in_episode=sum(r['repeat_processed'] for r in rows),
                      mean_episode_components_s={k: round(fmean(r[k] for r in rows), 6)
                                                 for k in ('planning', 'wait', 'episode', 'setup')},
                      mean_request_s=round(sum(r['planning'] for r in rows) / result['totals']['queries'], 6),
                      process_cell_route_groups=len(heads),
                      inferred_prefix_resets=sum(r['start'] for r in heads.values()),
                      mean_group_first_setup_s=round(fmean(r['setup'] for r in heads.values()), 6),
                      mean_later_setup_s=round(fmean(r['setup'] for r in next_rows), 6) if next_rows else None)
    return result


def audit(live=False):
    protocol = doc(HERE / 'protocol.json', PHASH)
    for info in (protocol['environment']['adapter'], protocol['render_code']['sim_entry.py']):
        require(sha(Path(info['path']).read_bytes()) == info['sha256'], info['path'])
    old, new = history(protocol), new_rows(protocol, live)
    seen, identities = set(), {}
    for r in old + new:
        pair = r['route'], r['id']
        require(pair not in seen and identities.setdefault(r['id'], r['identity']) == r['identity'], pair)
        seen.add(pair)
    resident = [r for r in new if r['placement'] == 'resident_v1'][:15]
    require(len(resident) == 15 and len({r['part'][3] for r in resident}) == 1, 'resident subset')
    return dict(domain=GR, script_sha256=sha(Path(__file__).read_bytes()), protocol_sha256=PHASH,
                source_files=evidence(), history_sha256=HHASH, history=summary(old),
                selection='v2 signed row order by (finished_s, route, id), independent of success',
                new_first_555=summary(new[:FIRST]), new_audited=summary(new),
                first_15_resident=summary(resident), first_15_resident_uuid=resident[0]['part'][3],
                unique_route_scene_ids=len(seen), distinct_scene_ids=len(identities),
                limits=['No per-control reward stream or first-success timestamp in row schema.',
                        'Prefix reset counts inferred from first committed trial by route, cell, PID and GPU UUID.',
                        'Planning and setup times are closed-loop samples, not paired B1 benchmarks.'])


# Last floating-point finish time in the reproducible supplementary window.
CUTOFF = 1798355761.4278116

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='include newer committed GR1 rows')
    print(json.dumps(audit(parser.parse_args().live), indent=2, sort_keys=True, allow_nan=False))
