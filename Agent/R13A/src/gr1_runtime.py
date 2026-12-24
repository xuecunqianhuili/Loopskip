"""Validate pinned simulator imports and seal the completed installation."""
from pathlib import Path
from importlib import metadata
import json, platform, subprocess, sys

from resources import atomic
from fetch import sha
from gr1_sim import TASKS, OUT
from gr1_sources import REV
from gr1_assets import ARCHIVES, CACHE

PINS = {'robocasa-gr1-tabletop-tasks':'4840e671596f93ca03651524b9f72ffb1aadfeff',
        'starVLA':'13d8ad43eb4128554c57227507055ecf9c3a62a2'}

def validate(complete):
    lock = OUT/'review/gr1_env.lock'
    for line in lock.read_text().splitlines():
        name, version = line.split('==')
        if metadata.version(name)!=version:
            raise RuntimeError(f'{name} version differs from {version}')
    if sys.version_info[:2]!=(3,10) or Path(sys.prefix)!=OUT/'env/gr1':
        raise RuntimeError((sys.version, sys.prefix))
    for name, pin in PINS.items():
        repo=OUT/'vendor/gr1'/name
        actual=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if actual!=pin: raise RuntimeError((repo,pin,actual))
        subprocess.run(['git','-C',str(repo),'diff','--exit-code','HEAD','--','.',':!robocasa/models/assets'],check=True)
    import torch, robosuite, robocasa, sim_client
    if torch.version.cuda is not None: raise RuntimeError('expected CPU torch')
    for mod,name in ((robosuite,'robosuite'),(robocasa,'robocasa-gr1-tabletop-tasks'),(sim_client.sim,'starVLA')):
        if not Path(mod.__file__).resolve().is_relative_to(OUT/'vendor/gr1'/name):
            raise RuntimeError(f'wrong module origin: {mod.__file__}')
    for task in TASKS: sim_client.gym.spec(task)
    if len(set(TASKS))!=24: raise RuntimeError('expected 24 GR1 tabletop environments')
    runtime = dict(python=platform.python_version(), lock=sha(lock), commits=dict(PINS,robosuite=REV),
                   tasks=TASKS, robosuite_tree=sha(OUT/'review/gr1_robosuite_tree.json'),
                   seed=0, n_action_steps=12, horizon=720, success='any native control step')
    if complete:
        runtime['assets'] = {}
        for name,url,length,expected in ARCHIVES:
            receipt=json.loads((CACHE/f'{name}.json').read_text())
            if receipt['bytes']!=length or receipt['url']!=url or (expected and receipt['sha256']!=expected):
                raise ValueError(name)
            runtime['assets'][name]=receipt
        dest=OUT/'checks/gr1_runtime.json'
        if dest.exists():
            if json.loads(dest.read_text())!=runtime: raise RuntimeError('changed GR1 runtime signature')
        else: atomic(dest,runtime)
    print(json.dumps(runtime,indent=2))

if __name__=='__main__':
    validate('--imports-only' not in sys.argv[1:])
