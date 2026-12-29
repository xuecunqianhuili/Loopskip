"""RoboTwin-Dev200. Restore the native task only for the R19A v2 frozen scene bank."""
import importlib.util
import os
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime_adapter = _module('_r19a_v2_runtime', HERE/'runtime19.py')
pose19 = _module('_r19a_pose', HERE/'pose19.py')
p = runtime_adapter.p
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
    extra = [cfg['source_protocol'],cfg['runtime_adapter'],cfg['native_adapter'],
             cfg['device_scope'],cfg['scope_approval'],cfg['pose_adapter']]
    for ref in extra+[cfg['launch']['entry'],cfg['protocol_tool'],cfg['environment']['sim_source'],
                cfg['environment']['sim_env'],cfg['source_ready'],cfg['source_manifest'],
                cfg['layout'],cfg['scenes']]:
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
    return runtime_adapter.isolated(runtime,device)


def _install_guard(native, scenes, expected_roots=None):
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
            if expected_roots is not None and expected_roots[i] is not None:
                p.check(pose19.roots(env)==expected_roots[i],f'articulation root replay drift at {seed}')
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

    runtime_adapter.protect(root)
    protocol()
    _, _, domain, task, condition, count, start, kind = sys.argv
    count, start = int(count), int(start)
    p.check(domain == 'twin' and 0 <= start < count <= 2 and kind in ('step0','full','cold'), 'invalid replay range')
    source, _ = p.layout()
    rows = load(p.OUT/'layout.json')
    cell = source['native']['cells'].index([task,condition])
    manifest = [json.loads(s) for s in (p.OUT/'manifest.jsonl').read_bytes().splitlines()]
    expected_roots = []
    scenes = []
    for ordinal in range(count):
        name = p.key(cell,ordinal)
        expected = _expected(name)
        p.validate_scene(rows[2*cell+ordinal], expected, scenes[-1] if scenes else None)
        rec = manifest[2*cell+ordinal]
        roots = pose19.read(p,name,expected) if cell>=32 else None
        p.check(rec['key']==name and rec['scene_sha256']==digest(expected) and rec['articulation_roots']==roots
                and rec['pose_evidence']==(p.reference(pose19.path(p,name)) if roots else None)
                and rec['physical_initial_id']==digest(dict(initial_id=expected['initial_id'],articulation_roots=roots)),
                'changed physical evidence '+name)
        expected_roots.append(roots)
        scenes.append(expected)

    sys.path.insert(0, str(p.A/'src'))
    native = _module('_r19a_twin_native', p.B/'eval_lease/native_twin.py')
    _install_guard(native, scenes, expected_roots)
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
