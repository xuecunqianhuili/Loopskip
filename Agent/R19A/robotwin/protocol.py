"""RoboTwin-Dev200. R13 publishes one complete split, A reads it on CPU."""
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
V1 = HERE / ('robotwin-r13-recovery-' + BANK_ID[:16] + '-v1')
DEV = REPO / 'Agent/R13B/robotwin/dev200_v1'
VERSION = 'robotwin-dev200-v1'
OUT = HERE / VERSION
SPLIT = 'dev200_v1'
PUB = HERE.parent / 'handoff/robotwin.protocol.json'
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
        domain='robotwin', version=VERSION, protocol_version=VERSION, split=SPLIT, benchmark='RoboTwin-Dev200',
        r13_compatible=False, predecessor=reference(V1/'pending.json'),
        compatibility=dict(scope='Only R13 dev200_v1. No historical scores, self-tests or FULL imports.',
                           native_loader_signature=BANK_ID, native_layout_signature=LAYOUT_ID),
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
        sole_writer='R13',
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



def development():
    p, native = layout()
    doc = evidence(p)
    # Use only the ordinal labels, task names, limits and original harness fields.
    # The old layout has no physical scene seed, initial state or instruction.
    rows = [r for r in native if r['trial'] < 2]
    check(len(rows)==200 and all((r['cell'],r['trial'])==divmod(i,2) for i,r in enumerate(rows)),
          'Dev200 layout')
    return doc, rows


def field(obj, *names):
    values = [obj[k] for k in names if k in obj]
    check(values and all(canonical(v) == canonical(values[0]) for v in values),
          'missing or conflicting fields '+str(names))
    return values[0]


def row_payload(record):
    """Read a native scene either inline or via an explicitly named signed subfile."""
    if 'scene' in record:
        scene = record['scene']
    elif 'scene_path' in record:
        path = Path(record['scene_path'])
        check(path.is_absolute() and path.resolve().is_relative_to(DEV), 'scene path outside Dev200')
        scene = signed(path)
        check(record['scene_sha256']==digest(scene),'unbound scene path')
    else:
        scene = {k:record[k] for k in SCENE_FIELDS}
    if isinstance(scene,dict) and set(scene)=={'data','sha256'}:
        check(scene['sha256']==digest(scene['data']), 'bad embedded scene signature')
        scene = scene['data']
    check(set(scene)==SCENE_FIELDS, 'unknown or incomplete native scene fields')
    for k in SCENE_FIELDS.intersection(record):
        check(canonical(scene[k]) == canonical(record[k]), 'conflicting field '+k)
    if 'scene_sha256' in record:
        check(record['scene_sha256']==digest(scene), 'changed scene')
    return scene


def registry(lines, rows, signature):
    """Require ALL task/mode pairs before making any scene available."""
    check(len(lines)==len(rows)==200, 'Dev200 requires exactly 200 scenes')
    scenes = {}
    for record in lines:
        row = record.get('trial') if isinstance(record.get('trial'),dict) else record
        cell,ordinal = row['cell'],field(row,'trial','ordinal','valid_ordinal')
        check(type(cell) is int and type(ordinal) is int and 0<=cell<100 and 0<=ordinal<2, 'bad cell/ordinal')
        name = key(cell,ordinal)
        check(name not in scenes, 'duplicate key '+name)
        expected = rows[cell*2+ordinal]
        check(row['task']==expected['task'] and field(row,'condition','mode')==expected['condition'],
              'unexpected group '+name)
        for metadata in (record,row):
            for k in ('task','condition','cell','limit','noise_seed','env_seed','valid_ordinal','B','slot'):
                if k in metadata:
                    check(canonical(metadata[k])==canonical(expected[k]),'conflicting field '+k+' for '+name)
            for k,v in dict(H=32,E=24,N=2,Kv=4,split=SPLIT,mode=expected['condition'],instruction_type='unseen',
                            protocol_signature=signature).items():
                if k in metadata:
                    check(metadata[k]==v,'incompatible '+k+' for '+name)
        scene = row_payload(record)
        for k in ('initial_id','initial_obs','scene_seed','instruction'):
            if k in row:
                check(row[k]==scene[k], 'changed trial identity '+name)
        scenes[name] = scene
    for c in range(100):
        first, second = scenes[key(c,0)], scenes[key(c,1)]
        validate_scene(rows[2*c],first)
        validate_scene(rows[2*c+1],second,first)
        check(first['initial_id']!=second['initial_id'] and first['scene_seed']!=second['scene_seed'],
              f'non-distinct initial scenes in {c}')
    check(len(scenes)==200, 'incomplete Dev200')
    return scenes


def verify_ready(rows):
    """R13 publishes READY last. Metadata and all inputs remain immutable once observed."""
    receipt = DEV/'READY.json'
    manifest = DEV/'manifest.jsonl'
    check(DEV.resolve()==DEV and all(f.is_file() and f.resolve()==f for f in (receipt,manifest)),
          'Dev200 must use the sole R13 source')
    refs = {'source_ready':reference(receipt),'source_manifest':reference(manifest)}
    put(OUT/'source_lock.json',refs)
    info = raw(receipt)
    lines = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    proof,scenes = validate_source(info,rows,refs,lines)
    check(all(sha(Path(r['path']))==r['sha256'] for r in refs.values()), 'R13 publication changed during import')
    return proof,scenes


def validate_source(info,rows,refs,lines):
    manifest = DEV/'manifest.jsonl'
    check(info['split']==SPLIT and info.get('status','READY')=='READY','unexpected Dev200 version or status')
    check(field(info,'manifest','manifest_path')==str(manifest)
          and field(info,'sha256','manifest_sha256')==refs['source_manifest']['sha256'],
          'Dev200 manifest path or SHA256')
    signature = field(info,'protocol_signature','protocol_sha256')
    check(isinstance(signature,str) and HEX.fullmatch(signature), 'missing Dev200 protocol signature')
    command = field(info,'command','generation_command')
    check(isinstance(command,(str,list)) and command, 'missing generation command')
    counts = info['counts']
    check(field(counts,'total','episodes','n')==200 and counts['clean']==counts['randomized']==100,
          'Dev200 count mismatch')
    # Bind the protocol to its canonical object or to every signed manifest entry.
    # A bare unknown digest without supporting evidence is never sufficient.
    proof = dict(**refs,protocol_signature=signature,generation_command=command)
    descriptor = info.get('protocol')
    if 'protocol_path' in info:
        path = Path(info['protocol_path'])
        check(path.is_absolute() and path.resolve().is_relative_to(DEV), 'external Dev200 protocol')
        value = raw(path)
        if set(value)=={'data','sha256'}:
            value = signed(path)
        check(descriptor is None or descriptor==value,'conflicting protocol descriptors')
        proof['source_protocol'] = reference(path)
        descriptor = value
    if descriptor is not None:
        check(isinstance(descriptor,dict) and digest(descriptor)==signature, 'Dev200 protocol digest mismatch')
    else:
        check(signature==BANK_ID or all(x.get('protocol_signature')==signature for x in lines),
              'unverified Dev200 protocol signature')
    for source in (descriptor or {},info):
        for k,v in dict(split=SPLIT,H=32,E=24,env_seed=42,noise_seed=42,seed=42,
                        instruction_mode='unseen',noise_sha256=NOISE).items():
            if k in source:
                check(source[k]==v,'wrong Dev200 '+k)
    scenes = registry(lines,rows,signature)
    return proof,scenes


def envelope(data):
    return dict(sha256=digest(data),data=data)


def refresh():
    doc, rows = development()
    label_file = OUT/'layout.json'
    put(label_file,envelope(rows))
    doc['layout'] = dict(**reference(label_file),data_sha256=digest(rows))
    locked = OUT/'ready.json'
    if not (DEV/'READY.json').exists():
        check(not (OUT/'source_lock.json').exists() and not locked.exists(), 'R13 Dev200 READY disappeared')
        doc.update(status='PENDING',reason='Waiting for R13 Dev200 READY.json and complete validation of 200 locked scenes. No partial imports.',verified_scenes=0)
        put(OUT/'awaiting_r13.json',doc)
        put(PUB,doc,replace=True)
        return dict(status='PENDING',reason=doc['reason'],verified_scenes=0)
    proof, scenes = verify_ready(rows)
    runtime_check()
    receipt = V1/'verified_runtime.json'
    check(sha(receipt)=='c2ea054e1850d980b7aa7aa6d6798cd6addec100908d241822e2bb14b4d2407b'
          and raw(receipt)['status']=='PASS', 'runtime checksum failure')
    for name,scene in sorted(scenes.items()):
        put(OUT/'scenes'/(name+'.json'),envelope(scene))
    index = {name:digest(scene) for name,scene in sorted(scenes.items())}
    put(OUT/'index.json',envelope(index))
    doc.update(**proof,status='READY',counts=[2]*100,verified_scenes=200,
               manifest=str(DEV/'manifest.jsonl'),manifest_sha256=proof['source_manifest']['sha256'],
               initial_states=proof['source_manifest'],scenes=reference(OUT/'index.json'),
               scene_storage=str(OUT/'scenes'),runtime_verification=reference(receipt),
               launch=dict(entry=reference(HERE/'simulator.py'), api='prepare(runtime,device), check_scene(name,scene)'),
               protocol_tool=reference(HERE/'protocol.py'))
    check(all(sha(Path(v['path']))==v['sha256'] for k,v in proof.items() if k.startswith('source_')),
          'R13 publication changed before commit')
    put(locked,doc)
    check(not PUB.exists() or raw(PUB).get('status')!='READY' or raw(PUB)==doc, 'public protocol changed')
    put(PUB,doc,replace=True)
    return dict(status='READY',protocol=reference(PUB),verified_scenes=200,counts=[2]*100)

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
            result = dict(status='BLOCKED',reason=str(exc),version=VERSION,domain='robotwin',split=SPLIT,benchmark='RoboTwin-Dev200')
            put(OUT/'incidents'/digest(result)/'blocked.json',result)
            put(PUB,result,replace=True)
            print(json.dumps(result))
            raise
        print(json.dumps(result))


if __name__ == '__main__':
    main()
