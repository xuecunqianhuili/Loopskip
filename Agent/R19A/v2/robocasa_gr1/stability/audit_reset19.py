"""GR1 reset evidence. Pure CPU and read-only. Emit JSON on stdout."""
import argparse
import ast
import hashlib
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

import pose19

HERE = Path(__file__).resolve().parent
GR, V2, A, AGENT, ROOT = HERE.parents[:5]
SCENES = V2 / 'results/robocasa_gr1/scenes'
INPUTS = V2 / 'latency/robocasa_gr1/inputs'
R13A = AGENT / 'R13A'
VENDOR = R13A / 'vendor/gr1'
CASA = VENDOR / 'robocasa-gr1-tabletop-tasks/robocasa'
TABLE = CASA / 'environments/tabletop'
SUITE = VENDOR / 'robosuite/robosuite'
PROTOCOL = '30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658'


def check(ok, key):
    if not ok:
        raise ValueError(key)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sig(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def read(path, digest=None):
    raw = path.read_bytes()
    if digest:
        check(sha(raw) == digest, path)
    return json.loads(raw)


def signed(path, digest=None):
    x = read(path, digest)
    check(x['sha256'] == sig(x['data']), path)
    return x['data']


def source():
    files = [
        Path(__file__).resolve(), HERE / 'pose19.py', R13A / 'src/gr1_sim.py',
        *(TABLE / ('tabletop' + suffix + '.py') for suffix in
          ('', '_24dc', '_microwave_pnp', '_drawer_pnp', '_cabinet_pnp')),
        CASA / 'utils/placement_samplers.py', CASA / 'utils/object_utils.py',
        CASA / 'utils/gym_utils/gymnasium_basic.py', CASA / 'utils/gym_utils/gymnasium_groot.py',
        SUITE / 'macros.py', SUITE / 'environments/base.py', SUITE / 'utils/binding_utils.py',
        SUITE / 'utils/transform_utils.py', A / 'gr1_render/v1/simulator.py',
    ]
    return {str(f.relative_to(ROOT)): sha(f.read_bytes()) for f in files}


def decoded(z, filename):
    """Read numeric/Unicode NumPy v1 headers and verify unmodified C-order data bytes."""
    b = z.read(filename)
    check(b[:8] == b'\x93NUMPY\x01\x00', filename)
    end = 10 + int.from_bytes(b[8:10], 'little')
    meta = ast.literal_eval(b[10:end].decode('ascii'))
    check(meta['fortran_order'] is False and 'O' not in meta['descr'], filename)
    return [meta['descr'], list(meta['shape']), sha(b[end:])]


def evidence():
    protocol = read(GR / 'protocol.json', PROTOCOL)
    index = pose19.index()
    check(protocol['initial_states']['sha256'] == pose19.INDEX_SHA, 'index provenance')
    def manifest(name):
        spec = protocol[name]
        return signed(Path(spec['path']), spec['sha256'])
    registry, layout = manifest('reset_manifest')['reset'], manifest('layout')
    check(len(index) == len(layout) == len(registry) == 1200, 'cardinality')
    frames, matches, scene_bindings = {}, [], []
    for i, task in enumerate(layout):
        cell, trial = divmod(i, 50)
        key = f'{cell:03}-{trial:03}'
        r = index[key]
        n = r['nonimage']
        check((task['cell'], task['trial'], task['task'], task['condition'], task['env_seed'],
               n['ordinal'], n['scene_seed']) == (cell, trial, r['task'], 'tabletop', 0, trial, 0), key)
        check(registry[key] == sig(n) == r['reset_sha256'], key)
        if trial >= 5:
            continue
        scene_path = SCENES / (key + '.json')
        s = signed(scene_path)
        f = INPUTS / (key + '.npz')
        m = read(f.with_suffix('.json'))
        check(m['identity'] == task and sha(f.read_bytes()) == m['sha256']
              and sha(scene_path.read_bytes()) == m['scene'], key)
        with ZipFile(f) as z:
            fields = {name[:-4]: decoded(z, name) for name in z.namelist()}
        check(s['fields'] == fields and s['initial_obs'] == sig(fields), key)
        check(fields['video.ego_view'][2] == s['frame_evidence']['latest_rgb']['sha256'], key)
        old = Path(protocol['scene_bank']) / scene_path.name
        if old.exists():
            check(signed(old) == s, old)
            matches.append(key)
        nonimage = dict(s)
        del nonimage['frame_evidence'], nonimage['initial_obs']
        nonimage['fields'] = {k: v for k, v in fields.items() if k != 'video.ego_view'}
        check(nonimage == n, key)
        scene_bindings.append([key, m['sha256'], m['scene']])
        if cell in (0, 3):
            frames[key] = dict(initial_id=n['initial_id'], frame=fields['video.ego_view'][2],
                               input_sha256=m['sha256'], matches_old_bank=key in matches)
    check(len(scene_bindings) == 120, 'missing B1 scenes')
    return dict(protocol_sha256=PROTOCOL, index_sha256=pose19.INDEX_SHA, source=source(),
                frozen_reset_matches=len(index), tasks=len({r['task'] for r in index.values()}),
                distinct_initial_id=len({r['nonimage']['initial_id'] for r in index.values()}),
                distinct_rng_sha256=len({r['nonimage']['rng_sha256'] for r in index.values()}),
                archived_inputs=len(scene_bindings), input_binding_digest=sig(scene_bindings),
                archive_member_names=sorted(fields), archived_with_matching_r13_frame=len(matches),
                archived_with_matching_r13_frame_keys=matches, example_frames=frames,
                physical_pose_in_archived_inputs=False, model_or_simulator_started=False)


def check_object(o):
    actual = o['actual']
    check(pose19.pose(actual['xyz_m'], actual['wxyz']) == actual, 'world attitude')
    sampled = o['sampled']
    if sampled:
        check(pose19.pose(sampled['xyz_m'], sampled['wxyz']) == sampled, 'sampled attitude')
        check(pose19.change(sampled, actual) == o['from_sample'], 'delta')
    for j, x in o['free_joints'].items():
        p, v = x['qpos'], x['qvel']
        check(len(p) == 7 and len(v) == 6, j)
        check(math.isclose(math.hypot(*v[:3]), x['speed_m_s'])
              and math.isclose(math.hypot(*v[3:]), x['spin_rad_s']), j)
    return dict(spawn_tilt_deg=sampled['tilt_deg'] if sampled else None,
                post_reset_tilt_deg=actual['tilt_deg'], z_vertical=actual['z_vertical'],
                delta_axis_deg=(o['from_sample'] or {}).get('delta_axis_deg'),
                free_joint_motion={k: [x['speed_m_s'], x['spin_rad_s']] for k, x in o['free_joints'].items()})


def probes():
    cells = read(HERE / 'reset_plan.json')
    expected = {f'{cell:03}-{trial:03}' for cell, count in cells for trial in range(count)}
    records, roots, waits = {}, {}, []
    for cell, n in cells:
        path = HERE / 'reset_probes' / f'{cell:03}.json'
        if not path.is_file():
            continue
        data = signed(path)
        check(data['models'] == 0 and data['scored'] is False and len(data['poses']) == n, path)
        for name in ('reset_only19.py', 'pose19.py', 'reset_plan.json'):
            check(data['source'][name] == sha((HERE / name).read_bytes()), name)
        roots[path.name] = dict(sha256=sha(path.read_bytes()), uuid=data['gpu']['uuid'], time=data['time'])
        for i, evidence in enumerate(data['poses']):
            key = f'{cell:03}-{i:03}'
            frozen = pose19.index()[key]
            check(evidence['id'] == key and evidence['task'] == frozen['task'] and key not in records, key)
            check(evidence['scored'] is False and evidence['scene_seed'] == 0
                  and evidence['initial_id'] == frozen['nonimage']['initial_id']
                  and evidence['rng_sha256'] == frozen['nonimage']['rng_sha256'], key)
            check(evidence['initial_id_match'] and evidence['rng_match'] and evidence['scene_seed_match'], key)
            check(evidence['frame'] == signed(SCENES / (key + '.json'))['frame_evidence'], key)
            check(math.isclose(evidence['sim_time_s'], .5) and evidence['control_hz'] == 20
                  and evidence['model_dt_s'] == .002, key)
            objects = {k: check_object(o) for k, o in evidence['objects'].items()}
            check('obj' in objects and (cell < 6 or 'container' in objects), key)
            records[key] = dict(motion_units=['m/s', 'rad/s'], objects=objects, sim_time_s=evidence['sim_time_s'])
            waits.append(evidence['reset_s'])
    return dict(probe_files=roots, matching_scene_and_frame_count=len(records), planned=len(expected),
                pending=sorted(expected.difference(records)), poses=records,
                mean_reset_s=statistics.fmean(waits) if waits else None,
                note='Body +Z tilt and free joint motion describe a single post-reset state. No resampling or eligibility rule.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probes', action='store_true', help='read already sealed unscored reset probes')
    args = parser.parse_args()
    result = evidence()
    if args.probes:
        result['probes'] = probes()
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))
