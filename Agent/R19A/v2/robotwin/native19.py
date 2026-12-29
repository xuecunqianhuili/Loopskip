"""RoboTwin-Dev200. R19A v2 is the only owner of the frozen split."""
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
REPO = HERE.parents[3]
A = REPO / 'Agent/R13A'
B = REPO / 'Agent/R13B/robotwin/recovery'
OFF = REPO / 'third_git/LoopedWAM'
SID = '4529615783dcac2467fdf717f7bc88e048e876a8c89fcb747cfdecf8c86ac786'
BANK_ID = 'fb83105f33ca67e676bb0dc4a45dcece60a2b23f806e531ed0f16d7449537f79'
LAYOUT_ID = '268c1aceb67f5d78407e1168d5652cb641c17f96d7130b7467b84033594f0f0c'
SOURCE = B / 'plans/eval' / SID
SPLIT = 'dev200_v1'
VERSION = 'r19a-v2-robotwin-dev200-v1'
OUT = HERE / SPLIT
DEV = OUT
PUB = HERE / 'protocol.json'
ENV = A / 'env/twin/bin/python'
PY = Path('/home/jmguo/miniconda3/envs/loopskip/bin/python')
NOISE = '85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9'
SCENE_FIELDS = set('replay scene_seed initial_id step_limit instruction_type instruction initial_obs fields'.split())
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
    check([p[k] for k in ('B','H','E','Kv','N','seed')] == [1,32,24,4,2,42], 'R13 dimensions')
    rows = []
    native = p['native']
    limits = native['limits']
    check(len(limits) == 50 and len(native['cells']) == 100, 'coverage')
    check(len(set(map(tuple, native['cells']))) == 100, 'duplicate cell')
    for k in range(200):
        c, i = divmod(k, 2)
        task, condition = native['cells'][c]
        check(condition == ('clean','randomized')[c%2] and task == native['cells'][c//2*2][0], 'mode order')
        target = dict(benchmark='twin',task=task,condition=condition,cell=c,trial=i,
                      env_seed=42,noise_seed=42,limit=limits[task],valid_ordinal=i,worker=c%16,
                      slot=0,B=1,device=dict(worker=c%16,slot=0))
        rows.append(target)
    for root, files in [(REPO,p['deployment']), (A,native['src'])]:
        for f, h in files.items():
            check(sha(root / f) == h, f'R13 source changed {f}')
    return p, rows


def evidence(p):
    n = p['native']
    sim = A / 'checks/twin_runtime.json'
    runtime = raw(sim)
    return dict(
        domain='robotwin', version=VERSION, protocol_version=VERSION, split=SPLIT, benchmark='RoboTwin-Dev200',
        r13_compatible=False,
        compatibility=dict(scope='Only R19A v2 dev200_v1. No imported policy outcomes.',
                           native_loader_signature=BANK_ID),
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
        modes={'clean':100, 'randomized':100}, task_count=50, trials_per_cell=2, denominator=200,
        step_limits=n['limits'], scene_source=str(DEV/'manifest.jsonl'), ready_source=str(DEV/'READY.json'),
        sole_writer='R19A-v2',
        scene_rule='Use exactly two signed expert-solvable scenes in native candidate order per task and mode. '
                   'Reproduce the recorded accepted and rejected candidates from seed 4300000 to restore task state. '
                   'Any mismatch stops the replay. Never select or append candidates.',
        pairing=['task','condition','trial','scene_seed','instruction','initial_id','initial_obs','scene_sha256'])


def key(cell, i):
    return f'{cell:03d}-{i:03d}'


def validate_scene(row, scene, prev=None):
    r = dict(scene['replay'])
    chain = r.pop('chain')
    i = row['trial']
    seed = scene['scene_seed']
    check((i == 0) == (prev is None), 'missing prefix')
    start = FIRST if not i else prev['scene_seed'] + 1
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


def runtime_check():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               GIT_OPTIONAL_LOCKS='0', BENCH='robotwin', A=str(A), PYTHONPATH='',
               HOME=str(HERE/'home'), TMPDIR=str(HERE/'tmp'))
    subprocess.run([str(ENV), '-B', str(B/'eval_lease/check_runtime.py')], env=env, check=True,
                   stdout=subprocess.PIPE)
    def git(*cmd):
        return subprocess.check_output(['git','-C',str(OFF),*cmd], env=env).strip()
    check(git('rev-parse','HEAD').decode() == '51aac2536c4857275a66f0229ad02a1351a5c341'
          and not git('diff','HEAD','--binary'), 'LoopedWAM source changed')



