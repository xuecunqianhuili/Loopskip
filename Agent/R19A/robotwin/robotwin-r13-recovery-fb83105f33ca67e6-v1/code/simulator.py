"""R13B-recovery RoboTwin simulator restricted to already signed scene prefixes."""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p = _module('_r19a_twin_protocol', HERE/'protocol.py')
VERSION = p.VERSION
SID = p.SID
MANIFEST = p.SOURCE
digest = p.digest
load = p.signed


def protocol():
    cfg = p.raw(p.PUB)
    p.check(cfg['status'] == 'READY' and cfg['version'] == VERSION and cfg == p.raw(p.OUT/'ready.json'),
            'RoboTwin recovery protocol not READY')
    for ref in [cfg['launch']['entry'], cfg['protocol_tool'], cfg['environment']['sim_source'],
                cfg['environment']['sim_env'], cfg['primary_gate'], cfg['source_manifest'],
                cfg['runtime_verification']]:
        p.check(p.sha(Path(ref['path'])) == ref['sha256'], 'changed RoboTwin input '+ref['path'])
    p.check_drift()
    return cfg


@lru_cache(maxsize=1)
def _index(ref_path, ref_hash):
    index = p.checked_ref(dict(path=ref_path, sha256=ref_hash))
    p.check(index['version'] == VERSION and index['source'] == p.BANK_ID
            and index['layout'] == p.LAYOUT_ID and Path(ref_path).parent.name == digest(index)
            and len(index['cells']) == 100 and len(index['counts']) == 100, 'wrong scene index')
    return index


def _selected(ref=None):
    if ref is None:
        ref = p.raw(p.LATEST)['index']
    return _index(ref['path'], ref['sha256'])


def counts():
    protocol()
    return list(_selected()['counts'])


@lru_cache(maxsize=8)
def _cell(path, sha):
    v = p.checked_ref(dict(path=path, sha256=sha))
    p.check(Path(path).parent.name == digest(v), 'wrong list digest')
    return v


def _expected(index, cell, ordinal):
    p.check(0 <= cell < 100 and 0 <= ordinal < 100, 'invalid cell or trial')
    item = index['cells'][cell]
    ref = item['list']
    group = _cell(ref['path'], ref['sha256'])
    p.check(item['cell'] == group['cell'] == cell and
            ordinal < item['count'] == len(group['scenes']) == index['counts'][cell],
            f'RoboTwin scene unavailable {cell:03d}-{ordinal:03d}')
    h = group['scenes'][ordinal]
    p.check(p.HEX.fullmatch(h), 'invalid scene id')
    scene = p.raw(p.OUT/'scenes'/h/'scene.json')
    p.check(digest(scene) == h, 'scene digest mismatch')
    return scene


def check_scene(name, scene):
    """Require every byte summary and every native RNG/scene field before first planning."""
    protocol()
    cell, ordinal = map(int, name.split('-'))
    p.check(name == p.key(cell,ordinal), 'invalid RoboTwin scene key')
    target = _expected(_selected(), cell, ordinal)
    p.check(digest(scene) == digest(target), 'changed signed RoboTwin initial scene '+name)
    return digest(target)


def engineering_input(name='000-000'):
    """Engineering only. Recover R13B's exact first input with no policy calls."""
    import numpy as np
    p.check(name in ('000-000','003-000'), 'initial engineering inputs only')
    p.check_drift()
    cell = int(name.split('-')[0])
    _, rows = p.layout()
    row = rows[cell*100]
    source = p.A/'checks/twin_initial'/row['task']/row['condition']
    paths = list(source.glob('*/input.json'))
    p.check(len(paths) == 1 and p.sha(paths[0]) == paths[0].parent.name, 'unverified R13A capture')
    old = p.raw(paths[0])
    scene = load(p.SOURCE/'selftest'/(name+'.json'))
    p.validate_scene(row,scene)
    p.check(old['task'] == row['task'] and old['condition'] == row['condition'] and
            all(scene[k] == v for k,v in old['info'].items()), 'wrong engineering reset')
    with np.load(paths[0].with_suffix('.npz'),allow_pickle=False) as x:
        obs = dict(observation={k:dict(rgb=x[k]) for k in scene['fields']['observation']},
                   joint_action=dict(vector=x['state']))
    def describe(v):
        if isinstance(v,dict):
            return {k:describe(value) for k,value in v.items()}
        return [v.dtype.str, list(v.shape), p.sha256(v.tobytes()).hexdigest()]
    p.check(describe(obs) == scene['fields'], 'recovery camera or state bytes mismatch')
    return obs, scene['instruction'], scene


def prepare(runtime, device):
    """For a caller holding a GPU lease. Makes only an isolated copy of simulator scripts."""
    protocol()
    p.layout()
    p.check(device in p.raw(p.A/'checks/devices.json'), 'RoboTwin UUID/Vulkan device map mismatch')
    root = Path(runtime).resolve()
    p.check(root.is_relative_to(HERE.parent) and root != HERE.parent, 'runtime must belong to Agent/R19A')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    p.check(not any(root.iterdir()), 'expected fresh private RoboTwin runtime')
    for sub in ('src','env','home','cache','run','checks','tmp'):
        (root/sub).mkdir(mode=0o700)
    (root/'env/twin').symlink_to(p.A/'env/twin',target_is_directory=True)
    (root/'src/twin_env.sh').symlink_to(p.B/'eval_lease/sim_env.sh')
    (root/'src/bridge.py').symlink_to(HERE/'simulator.py')
    shutil.copytree(p.A/'vendor/twin/RoboTwin',root/'RoboTwin',symlinks=True,
                    ignore=shutil.ignore_patterns('.git','__pycache__'))
    head = p.raw(p.LATEST)
    index = _selected(head['index'])
    p.check(head['counts'] == index['counts'], 'stale RoboTwin prefix counts')
    (root/'checks/devices.json').write_bytes(p.canonical([device]))
    (root/'checks/prefix.json').write_bytes(p.canonical(head))
    env = dict(os.environ, OUT=str(root), D=str(root), A=str(p.A), OFF=str(p.OFF), BENCH='robotwin',
               CUDA_VISIBLE_DEVICES=device['uuid'], R13_SIM_UUID=device['uuid'], R13_GPU=str(device['id']),
               R13_VK=str(device['vk']), MUJOCO_EGL_DEVICE_ID=str(device['egl']),
               R13_FULL_SCENES=str(p.BANK), PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env.pop('R13_RENDER_AUDIT',None)
    return env


def _install_guard(native, scenes):
    # Execution is fixed before native rollout. play_once initializes attributes used
    # by check_success in put_object_cabinet, open_laptop and place_object_scale.
    # Restore that state while permitting *only* the recorded candidate sequence.
    original = native._candidate
    cursor = p.FIRST
    progress = 0
    def replay(script, env, args, seed, i, draw):
        nonlocal cursor, progress
        p.check(0 <= i == progress < len(scenes) and cursor == seed, 'attempted unlisted candidate')
        expected = scenes[i]
        accept = seed == expected['scene_seed']
        p.check(accept or seed in expected['replay']['rejected'], f'unlisted candidate seed {seed}')
        text = original(script, env, args, seed, i, draw)
        if accept:
            p.check(text == expected['instruction'] and draw == expected['replay']['draw']
                    and native._fingerprint(env) == expected['initial_id'], f'RoboTwin replay drift at {seed}')
            progress += 1
        else:
            p.check(text is None, f'RoboTwin rejected candidate changed at {seed}')
        cursor += 1
        return text
    native._candidate = replay


def _sim_entry():
    root = Path(os.environ['OUT']).resolve()
    p.check(root.is_relative_to(HERE.parent) and Path.cwd() == root and os.environ['BENCH'] == 'robotwin'
            and Path(os.environ['TWIN_ROOT']).resolve() == root/'RoboTwin'
            and Path(os.environ['R13_FULL_SCENES']).resolve() == p.BANK,
            'RoboTwin runtime mismatch')

    def audit(event, args):
        if event == 'open':
            f, _, flags = args
            if not flags & (os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):
                return
            files = [f]
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate'):
            files = [args[0]]
        elif event == 'os.rename':
            files = args[:2]
        else:
            return
        for f in files:
            if isinstance(f, (str, bytes)):
                path = Path(os.fsdecode(f)).resolve()
                if not path.is_relative_to(root) and not path.is_relative_to('/dev'):
                    raise PermissionError('external simulator write '+str(path))
    sys.addaudithook(audit)
    protocol()
    _, _, domain, task, condition, count, start, kind = sys.argv
    count, start = int(count), int(start)
    p.check(domain == 'twin' and 0 <= start < count <= 100, 'invalid replay range')
    source, rows = p.layout()
    cell = source['native']['cells'].index([task,condition])
    snapshot = _selected(p.raw(root/'checks/prefix.json')['index'])
    scenes = []
    for ordinal in range(count):
        name = p.key(cell,ordinal)
        expected = _expected(snapshot,cell,ordinal)
        p.check(expected == load(p.BANK/(name+'.json')), 'R13 signed input changed '+name)
        p.validate_scene(rows[100*cell+ordinal], expected, scenes[-1] if scenes else None)
        scenes.append(expected)

    sys.path.insert(0, str(p.A/'src'))
    native = _module('_r19a_twin_native', p.B/'eval_lease/native_twin.py')
    _install_guard(native, scenes)
    # Ensure that the first frame is checked before it leaves this simulator.
    original = native.run
    def fixed_run(task, count, plan, commit, start=0, condition='clean', audit=None):
        seen = set()
        def checked_plan(i, obs, text, meta):
            if i not in seen:
                from worker import describe
                s = dict(meta, instruction=text, initial_obs=describe('twin',obs),fields=describe('twin',obs,True))
                p.check(digest(s) == digest(scenes[i]), f'changed signed initial observation {cell}-{i}')
                seen.add(i)
            return plan(i,obs,text,meta)
        return original(task,count,checked_plan,commit,start=start,condition=condition,audit=audit)
    native.run = fixed_run
    sys.modules['twin_sim'] = native
    import bridge
    p.check(Path(bridge.__file__).resolve() == p.A/'src/bridge.py', 'RoboTwin bridge mismatch')
    bridge.main()


if __name__ == '__main__':
    _sim_entry()
