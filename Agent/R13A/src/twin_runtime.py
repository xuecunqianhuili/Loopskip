"""Validate the exact CPU-side RoboTwin deployment before signing it."""
from pathlib import Path
from importlib.metadata import version, distributions
import hashlib, json, os, platform, subprocess, sys
import yaml

OUT=Path(__file__).resolve().parents[1]
SIM=OUT/'vendor/twin/RoboTwin'
OFF=OUT.parents[1]/'third_git/LoopedWAM/experiments/robotwin'
AS=OUT/'vendor/twin/assets-3dc3b798668feb99ac61cc9086d84cbcc3d79186'
SP=OUT/'env/twin/lib/python3.10/site-packages'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):
    return subprocess.check_output(['git','-C',str(SIM),*args])
def main():
    assert Path(sys.prefix)==OUT/'env/twin'
    assert git('rev-parse','HEAD').decode().strip()=='bf44be51cf5717a5595ce59447f2cf5263d2aa95'
    assert git('diff','HEAD','--binary')==(OFF/'robotwin_eval.patch').read_bytes()
    assert len(list((SP/'curobo/curobolib').glob('*.so')))==5
    assert version('nvidia_curobo')=='0.7.8'
    assert version('sapien')=='3.0.0b1' and version('mplib')=='0.2.1'
    assert version('toppra')=='0.6.3' and version('warp-lang')=='1.12.0'
    assert (SIM/'policy/loopedwam_policy').resolve()==OFF/'loopedwam_policy'
    for name in ['objects','embodiments','background_texture']:
        assert (SIM/'assets'/name).resolve()==AS/name
    assert 'or collide or not within_joint_limit' not in (SP/'mplib/planner.py').read_text()
    assert 'open(urdf_file, "r", encoding="utf-8")' in (SP/'sapien/wrapper/urdf_loader.py').read_text()
    files=[OUT/'src/twin_render.py',OUT/'review/twin_assets.sha256',SP/'sapien/wrapper/urdf_loader.py',SP/'mplib/planner.py']
    files+=list((SP/'curobo/curobolib').glob('*.so'))+list(AS.glob('*.sha256'))
    files+=list((AS/'embodiments/aloha-agilex').glob('*.yml'))
    files+=list((SIM/'task_config').glob('*.yml'))+[SIM/'envs/_base_task.py',SIM/'script/eval_policy.py']
    packages={d.metadata['Name']:d.version for d in distributions(path=[str(SP)])}
    for name in ('torch','torchvision','numpy','opencv-python','PyYAML','Pillow','pybind11','h5py'):
        packages[name]=version(name)
    output=dict(revision=git('rev-parse','HEAD').decode().strip(),source='RoboTwin-Platform/RoboTwin',
        patch=sha(OFF/'robotwin_eval.patch'),python=platform.python_version(),dependencies=packages,
        device_selection='CUDA UUID and SAPIEN cuda:0 PCI',assets=AS.name,
        curobo='d64c4b005459db10c5dd867d8b30a87d5bda9bdb',
        deploy_policy_files={p.name:sha(p) for p in (OFF/'loopedwam_policy').iterdir() if p.is_file()},
        sha256={str(p.relative_to(OUT)):sha(p) for p in files})
    target=OUT/'checks/twin_runtime.json'
    if target.exists() and json.loads(target.read_text())!=output:
        archive=target.with_name('twin_runtime-'+sha(target)+'.json')
        if not archive.exists(): archive.write_bytes(target.read_bytes())
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')
    tmp.replace(target)
    print('runtime identity',sha(target))
if __name__=='__main__':
    main()
