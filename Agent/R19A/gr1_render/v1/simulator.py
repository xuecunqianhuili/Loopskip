"""R13B renderer launcher for a caller with a GPU lease, no model imports."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
from functools import lru_cache

V=Path(__file__).resolve().parent
AGENT=V.parents[2]
A=AGENT/'R13A'
OFF=AGENT.parent/'third_git/LoopedWAM'
R13=AGENT/'R13B/robocasa_gr1/official_e_fp32'
SID='0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085'
MANIFEST=R13/'plans/eval'/SID
VERSION='robocasa_gr1-r13b-egl-msaa4-rgba32f-v1'

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def load(path):
    record=json.loads(path.read_bytes())
    if digest(record['data'])!=record['sha256']:
        raise ValueError('invalid signature '+str(path))
    return record['data']

@lru_cache(maxsize=1)
def protocol():
    data=(V/'robocasa_gr1.protocol.json').read_bytes()
    if data!=(V.parents[1]/'handoff/robocasa_gr1.protocol.json').read_bytes():
        raise ValueError('handoff and renderer versions differ')
    cfg=json.loads(data)
    if cfg['status']!='READY' or cfg['version']!=VERSION or cfg['reference_signature']!=SID:
        raise ValueError('GR1 protocol not ready')
    for item in [*cfg['render_code'].values(),cfg['environment']['adapter'],cfg['environment']['launch'],
                 cfg['reset_manifest'],cfg['reference_manifest'],cfg['simulator'],cfg['layout']]:
        if hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('GR1 pin mismatch '+item['path'])
    return cfg

@lru_cache(maxsize=1)
def registry():
    return load(Path(protocol()['reset_manifest']['path']))['reset']

def check_scene(name,scene):
    """Check all non-image fields and, when bound, the full FP32 initial frame."""
    fields=dict(scene['fields'])
    data=dict(scene,fields=fields)
    if (data.pop('initial_obs')!=digest(fields)
            or data.pop('frame_evidence')['latest_rgb']['sha256']!=fields['video.ego_view'][2]):
        raise ValueError('observation signature mismatch '+name)
    del fields['video.ego_view']
    if digest(data)!=registry()[name]:
        raise ValueError('initial state changed '+name)
    reference=Path(protocol()['scene_bank'])/(name+'.json')
    if reference.exists() and digest(load(reference))!=digest(scene):
        raise ValueError('initial FP32 frame changed '+name)
    return digest(scene)

def prepare(runtime, device):
    """Prepare a fresh directory only. Caller controls the child lifetime and its GPU lock."""
    cfg=protocol()
    if device not in cfg['approved_devices']:
        raise ValueError('no GR1 renderer admission for this device')
    root=Path(runtime).resolve()
    if not any(root.is_relative_to(AGENT/owner) for owner in ('R19A','R19B')):
        raise ValueError('runtime must be private to the calling agent')
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('expected fresh private GR1 runtime')
    for sub in ('src','env','eval','home','cache','run','checks','tmp'):
        (root/sub).mkdir(mode=0o700)
    (root/'env/gr1').symlink_to(A/'env/gr1',target_is_directory=True)
    for dst,src in [('src/gr1_env.sh','sim_env.sh'),('src/bridge.py','sim_entry.py'),
                    ('eval/precision.py','precision.py'),('eval/replay_reset.py','replay_reset.py')]:
        (root/dst).symlink_to(R13/'eval'/src)
    (root/'checks/devices.json').write_text(json.dumps([device]))
    env=dict(os.environ,OUT=str(root),D=str(root),A=str(A),OFF=str(OFF),BENCH='robocasa_gr1',
             CUDA_VISIBLE_DEVICES=device['uuid'],MUJOCO_EGL_DEVICE_ID=str(device['egl']),
             R13_GPU=str(device['id']),R13_VK=str(device['vk']),R13_FULL_SCENES=cfg['scene_bank'],
             PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env.pop('R13_RENDER_AUDIT',None)
    return env

def replay(runtime, device):
    """One fresh-process regression, no model or action. Acquire the UUID lease externally."""
    env=prepare(runtime,device)
    script='source "$OUT/src/gr1_env.sh" && exec "$OUT/env/gr1/bin/python" -u "$D/eval/replay_reset.py"'
    subprocess.run(['bash','-c',script],cwd=runtime,env=env,check=True,timeout=360)
    proof=load(Path(runtime)/'checks/replay.json')
    if (proof['trial']!='003-001' or proof['redraws']!=96 or proof['scored'] is not False
            or proof['scene']!=load(MANIFEST/'selftest/003-001.json')):
        raise ValueError('cold reset mismatch')
    check_scene('003-001',proof['scene'])
    return proof
