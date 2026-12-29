"""Shared native simulator environment for R19A v2."""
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


p = _module('_r19a_twin_protocol', HERE/'native19.py')
VERSION = p.VERSION
digest = p.digest
load = p.signed


def isolated(runtime, device):
    """For a caller holding a GPU lease. Makes only an isolated copy of simulator scripts."""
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


def protect(root,allowed=()):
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
                if not any(path.is_relative_to(folder) for folder in (root,Path('/dev'),*allowed)):
                    raise PermissionError('external simulator write '+str(path))
    sys.addaudithook(audit)

    # gpu_probe installs and audits its own candidate settings. All other native
    # workers apply the verified process-local scope before importing SAPIEN.
    if Path(sys.argv[0]).resolve()==HERE/'gpu_probe.py':
        return
    approval=p.signed(HERE/'binding/approved.json')
    scope=HERE/'device_scope.py'
    p.check(approval['mode']=='isolated' and approval['scope']==p.reference(scope)
            and approval['runtime_sha256']==p.sha(HERE/'runtime19.py'), 'unverified device scope')
    dev,=p.raw(root/'checks/devices.json')
    details=Path('/proc/driver/nvidia/gpus')/dev['pci']/'information'
    device_info={k.strip():v.strip() for k,v in (line.split(':',1) for line in
                              details.read_text().splitlines() if ':' in line)}
    p.check(dev['uuid']==device_info['GPU UUID']==os.environ['CUDA_VISIBLE_DEVICES']
            and dev['pci']==device_info['Bus Location']
            and dev['id']==int(device_info['Device Minor'])==int(os.environ['R13_GPU']),
            'CUDA/PCI/minor identity mismatch')
    _module('_r19a_scoped_renderer',scope).restrict(dev)
