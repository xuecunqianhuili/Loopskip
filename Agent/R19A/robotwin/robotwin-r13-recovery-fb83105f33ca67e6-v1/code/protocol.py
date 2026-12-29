"""R19A RoboTwin immutable R13 recovery imports. CPU only. No model access."""
# Works with the system Python and the isolated R13A simulator interpreter.
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
A = REPO / 'Agent/R13A'
B = REPO / 'Agent/R13B/robotwin/recovery'
OFF = REPO / 'third_git/LoopedWAM'
SID = '4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786'
BANK_ID = 'fb83105f33ca67e676bb0dc4a45dcece60a2b23f806e531ed0f16d7449537f79'
LAYOUT_ID = '268c1aceb67f5d78407e1168d5652cb641c17f96d7130b7467b84033594f0f0c'
SOURCE = B / 'plans/eval' / SID
BANK = B / 'plans/eval' / BANK_ID / 'full'
CHECKS = B / 'checks/eval' / SID
VERSION = 'robotwin-r13-recovery-' + BANK_ID[:16] + '-v1'
OUT = HERE / VERSION
LATEST = OUT / 'prefix/latest.json'
PUB = HERE.parent / 'handoff/robotwin.protocol.json'
ENV = A / 'env/twin/bin/python'
PY = Path('/home/jmguo/miniconda3/envs/loopskip/bin/python')
NOISE = '85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9'
SAMPLE = {0: 5, 3: 2}
HEX = re.compile('[0-9a-f]{64}')
FIRST = 4300000


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def raw(p):
    return json.loads(p.read_bytes())


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def sha(p):
    h = sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def reference(p):
    return {'path': str(p), 'sha256': sha(p)}


def signed(p):
    v = raw(p)
    check(set(v) == {'data', 'sha256'} and v['sha256'] == digest(v['data']), f'invalid signature {p}')
    return v['data']


def put(p, x, replace=False):
    check(p.resolve().is_relative_to(HERE) or p.resolve() == PUB, f'write outside R19A robotwin {p}')
    content = canonical(x) + b'\n'
    if p.exists():
        if p.read_bytes() == content:
            return
        check(replace, f'locked content changed {p}')
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False, prefix='.stage-') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    try:
        if replace:
            os.replace(tmp, p)
        else:
            os.link(tmp, p)
        fd = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def layout():
    doc = signed(SOURCE / 'manifest.json')
    p = doc['protocol']
    check(digest(doc) == SID and digest(p) == BANK_ID, 'unrecognized recovery signature')
    check((SOURCE / 'full').resolve() == BANK, 'changed recovery scene path')
    check([p[k] for k in ('B','H','E','Kv','N','seed')] == [1,32,24,4,2,42], 'R13 dimensions')
    rows = signed(SOURCE / 'layout.json')
    check(len(rows) == 10000 and digest(rows) == LAYOUT_ID and
          signed(SOURCE / 'layout_sha.json') == dict(episodes=10000, sha256=LAYOUT_ID), 'layout')
    native = p['native']
    limits = native['limits']
    check(len(limits) == 50 and len(native['cells']) == 100, 'coverage')
    check(len(set(map(tuple, native['cells']))) == 100, 'duplicate cell')
    for k, t in enumerate(rows):
        c, i = divmod(k, 100)
        task, condition = native['cells'][c]
        check(condition == ('clean','randomized')[c%2] and task == native['cells'][c//2*2][0], 'mode order')
        target = dict(benchmark='twin',task=task,condition=condition,cell=c,trial=i,
                      env_seed=42,noise_seed=42,limit=limits[task],valid_ordinal=i,worker=c%16,
                      slot=0,B=1,device=dict(worker=c%16,slot=0))
        check(t == target, f'unexpected layout at {k}')
    for root, files in [(REPO,p['deployment']), (A,native['src'])]:
        for f, h in files.items():
            check(sha(root / f) == h, f'R13 source changed {f}')
    return p, rows


def evidence(p):
    n = p['native']
    sim = A / 'checks/twin_runtime.json'
    runtime = raw(sim)
    return dict(
        domain='robotwin', version=VERSION, protocol_version=VERSION, r13_compatible=True,
        compatibility=dict(recovery_signature=SID, protocol_sha256=BANK_ID,
                           scope='R13B recovery only. Excludes pre-recovery scenes and all engineering scores.',
                           excluded_legacy_evidence=reference(B.parent/'review/instruction_drift.md')),
        simulator=dict(name=runtime['source'], revision=runtime['revision'], patch_sha256=runtime['patch'],
                       runtime=reference(sim), curobo=runtime['curobo'], render='SAPIEN RT, 32 spp, depth 8, OIDN',
                       gpu_binding='CUDA UUID, SAPIEN cuda:0 PCI must match physical UUID'),
        assets=dict(revision=runtime['assets'].removeprefix('assets-'), source=reference(A/'review/twin_assets.sha256'),
                    extracted=[reference(A / rel) for rel in sorted(runtime['sha256'])
                               if rel.startswith('vendor/twin/assets-') and rel.endswith('.sha256')]),
        environment=dict(sim_python=str(ENV), policy_python=str(PY), source=str(A/'vendor/twin/RoboTwin'),
                         sim_env=reference(B/'eval_lease/sim_env.sh'), sim_source=reference(B/'eval_lease/native_twin.py'),
                         writer='Copy simulator scripts into a fresh private runtime with read-only asset links. Set OUT, HOME, TMPDIR and cache locations there. Never run the R13 controller.',
                         versions=n['versions']),
        official_E=dict(revision=n['revision'], code_revision=n['official'], root=str(OFF),
                        checkpoint=dict(path=str(A/'weights/robotwin50/LoopedWAM-E/policy.pt'),
                                        sha256=n['weights']['robotwin50/LoopedWAM-E/policy.pt']),
                        statistics=dict(path=str(A/'weights/robotwin50/LoopedWAM-E/dataset_stats.json'),
                                        sha256=n['weights']['robotwin50/LoopedWAM-E/dataset_stats.json']),
                        wan=reference(A/'review/wan.sha256'), inspection=reference(A/'checks/twin_load.json')),
        H=32, E=24, N=2, d=0.5, Kv=4, B=1, batch_size=1, slot=0,
        precision='BF16 autocast with FP32 state, sample noise, solver state and physical actions',
        noise=dict(seed=42,shape=[1,32,14],dtype='float32',generator='torch CPU reset each request',sha256=NOISE),
        preprocess=dict(cameras=['head_camera','left_camera','right_camera'], raw_rgb=[240,320,3],
                        resize='PIL bilinear. Head 320x256 above left and right wrists 160x128 each. CHW BF16 then scale by 2/255 and subtract 1.',
                        state='joint_action.vector float32, left 6 + gripper + right 6 + gripper, native z-score',
                        text='unseen, official DEFAULT_PROMPT, UMT5 128 tokens, layer-wise BF16',
                        adapter=reference(A/'src/policy13.py')),
        control='qpos 14D, execute up to 24, native TOPP and gripper, stop on eval_success or task cap',
        env_seed=42, instruction_mode='unseen', instruction_rng=p['instruction_rng'],
        modes={'clean':5000, 'randomized':5000}, task_count=50, trials_per_cell=100, denominator=10000,
        step_limits=n['limits'], layout=dict(**reference(SOURCE/'layout.json'), data_sha256=LAYOUT_ID),
        source_manifest=reference(SOURCE/'manifest.json'), scene_source=str(BANK),
        scene_rule='Consume only immutable R13 recovery prefixes in valid ordinal order. Reproduce accepted and rejected candidates from 4300000 solely to restore native task state. Any mismatch stops the cell. Missing ordinals wait. Never add or replace candidates.',
        prefix_head=str(LATEST), prefix_update_command=f'{PY} -B {HERE}/protocol.py',
        pairing=['task','condition','trial','scene_seed','instruction','initial_id','initial_obs','scene_sha256'])


def key(cell, i):
    return f'{cell:03d}-{i:03d}'


def validate_scene(row, scene, prev=None):
    r = dict(scene['replay'])
    chain = r.pop('chain')
    i = row['trial']
    seed = scene['scene_seed']
    start = FIRST if not i else prev['scene_seed'] + 1
    check((i == 0) == (prev is None), 'missing prefix')
    check(chain == digest(r) and r['previous'] == (None if not i else prev['replay']['chain'])
          and type(seed) is int and seed >= start and len(r['rejected']) == seed-start
          and r['rejected'] == list(range(start, seed)), 'candidate sequence drift')
    check(r['trial'] == i and r['task'] == row['task'] and r['condition'] == 'demo_'+row['condition']
          and all(r[k] == scene[k] for k in ('initial_id','scene_seed','instruction'))
          and scene['step_limit'] == row['limit'] and scene['instruction_type'] == 'unseen'
          and scene['instruction'].strip() and HEX.fullmatch(scene['initial_id']), 'scene identity')
    draw = r['draw']
    check(draw['before'] == (prev['replay']['draw']['after'] if i else digest(random.Random(42).getstate()))
          and all(HEX.fullmatch(draw[k]) for k in ('before','after','params','pool','np_before','np_after')),
          'instruction stream drift')
    f = scene['fields']
    check(digest(f) == scene['initial_obs'] and set(f) == {'observation','joint_action'}
          and set(f['observation']) == {'head_camera','left_camera','right_camera'}, 'observation drift')
    for name, v in f['observation'].items():
        array = v['rgb']
        check(array[:2] == ['|u1',[240,320,3]] and HEX.fullmatch(array[2]), f'RGB {name}')
    state = f['joint_action']['vector']
    check(state[:2] == ['<f8',[14]] and HEX.fullmatch(state[2]), 'joint_action')


def check_drift():
    s = raw(B/'run/eval.json')
    check(s['sig'] == SID and s['candidate'] == 'F', 'R13 recovery signature changed. Review before import.')
    check(s['stage'] != 'UNSTABLE' and not (CHECKS/'drift.json').exists() and
          not any(CHECKS.glob('GPU-*/differences/*.json')) and
          not any((B/'results'/SID).glob('differences/*.json')), 'R13 reported scene drift')


def primary_gate(p, rows):
    primary = signed(CHECKS/'primary.json')
    loc = CHECKS / primary['uuid']
    gate = loc / 'gate.json'
    if not gate.exists():
        return None
    g = signed(gate)
    check(g['status'] == 'PASS' and g['sig'] == SID and g['primary'] == g['device'] == primary
          and g['backend'] == digest(p['acceleration']) and g['scored'] is False, 'invalid gate')
    check(g['speed']['n'] == 200 and 0 < g['speed']['accelerated_p50_ms'] < g['speed']['native_p50_ms'],
          'unapproved R13 acceleration')
    check([entry['cell'] for entry in g['prefix']] == list(SAMPLE), 'wrong gate cell list')
    for entry, case in zip(g['prefix'], g['cases'], strict=True):
        c = entry['cell']
        count = SAMPLE[c]
        check(case['cell'] == c and case['noise'] == NOISE and len(entry['pairs']) == count, 'cold pair count')
        step0 = loc/'step0'/f'{c}.json'
        ref = signed(step0)
        check(case['step0_sha'] == sha(step0) and ref['sig'] == SID and ref['proof']['byte_equal']
              and ref['proof']['acceleration']['byte_equal'], 'native agreement')
        before = signed(loc/'interrupted'/f'{c}.json')
        after = signed(loc/'resumed'/f'{c}.json')
        check(before['pid'] == after['previous'] != after['pid'] and before['sha'] == after['sha']
              and len(before['sha']) == count-1, 'resume evidence')
        prev = None
        for i, pair in enumerate(entry['pairs']):
            k = key(c,i)
            scene = signed(SOURCE/'selftest'/f'{k}.json')
            row = rows[c*100+i]
            validate_scene(row, scene, prev)
            prev = scene
            check(pair['key'] == k and pair['scene'] == digest(scene), 'cold scene identity')
            files = [loc/'C'/f'{k}-cold{r}.json' for r in (1,2)]
            check(pair['records'] == [sha(f) for f in files] and pair['records'][1] ==
                  (before['sha'][i] if i < count-1 else after['last']), 'cold record changed')
            a, b = map(signed, files)
            check(all(a[q] == b[q] for q in ('trial','plans','commands','steps','queries','termination','success')),
                  'cold replay mismatch')
            for rep, r in enumerate((a,b), 1):
                check(r['sig'] == SID and r['kind'] == 'cold' and r['rep'] == rep
                      and r['hardware'] == primary and r['scene_sha256'] == pair['scene']
                      and r['trial'] == dict(row, **{f:scene[f] for f in ('scene_seed','instruction','initial_id','initial_obs')}),
                      'cold replay identity')
    return reference(gate)


def checked_ref(ref):
    f = Path(ref['path'])
    check(f.resolve().is_relative_to(OUT) and sha(f) == ref['sha256'], f'invalid prefix reference {f}')
    return raw(f)


def import_bank(rows):
    # Read the directory once to avoid mixing enumeration with a concurrent R13 append.
    filenames = {f.stem for f in BANK.glob('*.json')}
    allowed = {key(c, i) for c in range(100) for i in range(100)}
    check(filenames <= allowed, 'unexpected recovery scene names')
    old = checked_ref(raw(LATEST)['index']) if LATEST.exists() else None
    cells = []
    for c in range(100):
        previous = None
        hashes = []
        names = [i for i in range(100) if key(c,i) in filenames]
        check(names == list(range(len(names))), f'gap in scene sequence {c}')
        if old:
            check(old['version'] == VERSION and old['source'] == BANK_ID, 'prefix source mismatch')
            items = checked_ref(old['cells'][c]['list'])['scenes']
            check(len(items) <= len(names), 'R13 deleted signed scenes')
        for i in names:
            k = key(c, i)
            t = rows[100*c+i]
            s = signed(BANK/(k+'.json'))
            validate_scene(t, s, previous)
            if i < SAMPLE.get(c, 0):
                check(s == signed(SOURCE/'selftest'/(k+'.json')), 'gate scene differs')
            previous = s
            h = digest(s)
            if old and i < len(items):
                check(items[i] == h, f'locked scene changed {k}')
            put(OUT/'scenes'/h/'scene.json', s)
            hashes.append(h)
        obj = dict(cell=c, scenes=hashes)
        f = OUT/'cells'/digest(obj)/'list.json'
        put(f, obj)
        cells.append(dict(cell=c, count=len(hashes), list=reference(f)))
    counts = [x['count'] for x in cells]
    index = dict(version=VERSION, source=BANK_ID, layout=LAYOUT_ID, cells=cells, counts=counts,
                 verified_scenes=sum(counts), mode_counts={'clean':sum(counts[::2]),'randomized':sum(counts[1::2])})
    saved = OUT/'prefix'/digest(index)/'index.json'
    put(saved,index)
    check_drift()
    head = dict(version=VERSION,index=reference(saved),verified_scenes=sum(counts),counts=counts)
    put(LATEST,head,replace=True)
    return head


def runtime_check():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               GIT_OPTIONAL_LOCKS='0', BENCH='robotwin', A=str(A), PYTHONPATH='',
               HOME=str(HERE/'verify/home'), TMPDIR=str(HERE/'verify/tmp'))
    subprocess.run([str(ENV), '-B', str(B/'eval_lease/check_runtime.py')], env=env, check=True,
                   stdout=subprocess.PIPE)
    def git(*cmd):
        return subprocess.check_output(['git','-C',str(OFF),*cmd], env=env).strip()
    check(git('rev-parse','HEAD').decode() == '51aac2536c4857275a66f0229ad02a1351a5c341'
          and not git('diff','HEAD','--binary'), 'LoopedWAM source changed')


def refresh():
    p, rows = layout()
    check_drift()
    gate = primary_gate(p, rows)
    doc = evidence(p)
    pending = raw(OUT/'pending.json')
    check(all(pending[k] == v for k,v in doc.items()), 'protocol input changed since first report')
    previous = raw(PUB) if PUB.exists() else pending
    if not gate:
        check(not (OUT/'ready.json').exists(), 'primary gate disappeared')
        put(PUB,pending,replace=True)
        return dict(status='PENDING',reason=pending['reason'],verified_scenes=0,counts=[0]*100)
    runtime_check()
    receipt = OUT/'verified_runtime.json'
    if not receipt.exists():
        return dict(status='PENDING',reason='Full asset checks in progress.',verified_scenes=0,counts=[0]*100)
    check(raw(receipt)['status']=='PASS', 'runtime checksum failure')
    head = import_bank(rows)
    if head['verified_scenes'] == 0:
        doc.update(status='PENDING', reason='Recovery gate passed. Waiting for first signed full scene.', verified_scenes=0,
                   primary_gate=gate)
        put(OUT/'awaiting_scenes.json',doc)
        put(PUB,doc,replace=True)
        return dict(status='PENDING',reason=doc['reason'],**head)
    locked = OUT/'ready.json'
    first = raw(locked)['initial_states'] if locked.exists() else head['index']
    first_index = checked_ref(first)
    doc.update(status='READY',primary_gate=gate, initial_states=first,
               scenes=first, scenes_at_lock=first_index['verified_scenes'], runtime_verification=reference(receipt),
               launch=dict(entry=reference(HERE/'simulator.py'), api='prepare(runtime, device) inside a leased worker. See README.md.'),
               scene_storage=str(OUT/'scenes'), protocol_tool=reference(Path(__file__).resolve()))
    put(locked,doc)
    check(previous['status'] != 'READY' or previous == doc, 'locked public protocol would change')
    put(PUB,doc,replace=True)
    return dict(status='READY',protocol=reference(PUB),**head)


def main():
    os.umask(0o077)
    with (HERE/'import.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status='BUSY')))
            return
        try:
            result=refresh()
        except Exception as exc:
            result = dict(status='BLOCKED',reason=str(exc),version=VERSION,domain='robotwin')
            put(OUT/'incidents'/digest(result)/'blocked.json',result)
            put(PUB,result,replace=True)
            print(json.dumps(result))
            raise
        print(json.dumps(result))


if __name__ == '__main__':
    main()
