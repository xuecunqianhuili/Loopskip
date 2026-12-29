"""RoboTwin-Dev200. Restore the native task only for locked R13 scenes."""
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
digest = p.digest
load = p.signed


def protocol():
    cfg = p.raw(p.PUB)
    p.check(cfg['status']=='READY' and cfg['version']==VERSION and cfg['split']==p.SPLIT
            and cfg==p.raw(p.OUT/'ready.json') and cfg['counts']==[2]*100 and cfg['verified_scenes']==200,
            'RoboTwin-Dev200 protocol not READY')
    p.check(cfg['source_manifest']['path']==str(p.DEV/'manifest.jsonl')
            and cfg['source_ready']['path']==str(p.DEV/'READY.json'), 'wrong Dev200 source')
    extra = [cfg['source_protocol']] if 'source_protocol' in cfg else []
    for ref in extra+[cfg['launch']['entry'],cfg['protocol_tool'],cfg['environment']['sim_source'],
                cfg['environment']['sim_env'],cfg['source_ready'],cfg['source_manifest'],
                cfg['runtime_verification'],cfg['layout'],cfg['scenes']]:
        path = Path(ref['path'])
        p.check(path.resolve()==path and p.sha(path)==ref['sha256'], 'changed RoboTwin-Dev200 input '+ref['path'])
    return cfg


def counts():
    return protocol()['counts']


def _expected(name):
    cell,ordinal = map(int,name.split('-'))
    p.check(0<=cell<100 and 0<=ordinal<2 and name==p.key(cell,ordinal), 'invalid Dev200 key')
    scene = load(p.OUT/'scenes'/(name+'.json'))
    p.check(digest(scene)==load(p.OUT/'index.json')[name], 'Dev200 scene changed '+name)
    return scene


def check_scene(name,scene):
    """Compare raw RGB, state, text and the complete accepted/rejected replay before planning."""
    protocol()
    target = _expected(name)
    p.check(digest(scene)==digest(target), 'changed signed RoboTwin-Dev200 initial scene '+name)
    return digest(target)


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
    (root/'checks/devices.json').write_bytes(p.canonical([device]))
    env = dict(os.environ, OUT=str(root), D=str(root), A=str(p.A), OFF=str(p.OFF), BENCH='robotwin',
               CUDA_VISIBLE_DEVICES=device['uuid'], R13_SIM_UUID=device['uuid'], R13_GPU=str(device['id']),
               R13_VK=str(device['vk']), MUJOCO_EGL_DEVICE_ID=str(device['egl']),
               R13_FULL_SCENES=str(p.OUT/'scenes'), PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1',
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
            and Path(os.environ['R13_FULL_SCENES']).resolve() == p.OUT/'scenes',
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
    p.check(domain == 'twin' and 0 <= start < count <= 2 and kind in ('step0','full','cold'), 'invalid replay range')
    source, _ = p.layout()
    rows = load(p.OUT/'layout.json')
    cell = source['native']['cells'].index([task,condition])
    scenes = []
    for ordinal in range(count):
        name = p.key(cell,ordinal)
        expected = _expected(name)
        p.validate_scene(rows[2*cell+ordinal], expected, scenes[-1] if scenes else None)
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
