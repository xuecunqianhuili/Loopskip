import sys, os, shutil, tempfile, subprocess

sys.path.insert(0, os.environ["OUT"] + "/shared/eval")
from protocol import *
import service

device = read(A / "checks/devices.json")[0]
job = dict(sid="a" * 64, device=device, kind="step0", cell=0, rep=None)
with tempfile.TemporaryDirectory(dir=D / "tmp") as tmp:
    env = simulator_env(tmp, job)
    env.update(CUDA_VISIBLE_DEVICES="")
    code = """import runpy,sys,os
d=runpy.run_path(os.environ['OUT']+'/src/bridge.py',run_name='probe')
assert str(d['runtime'])==os.getcwd()
assert 'R13A/src/bridge.py' in d['bridge'].__file__
print('private bridge',sys.prefix,d['bridge'].__file__,os.getcwd())
if 'gr1_sim' in d:
    assert str(d['gr1_sim'].OUT)==os.getcwd()
    import sim_client
    print('loaded GR1 sim_client')
else:
    import twin_sim
    assert str(twin_sim.ROOT.parent)==os.getcwd()
    import torch
    assert not torch.cuda.is_available()
    print('loaded twin torch')
"""
    subprocess.run(
        [
            "bash",
            "-c",
            'source "$OUT/src/' + B + '_env.sh"; exec "$OUT/env/' + B + '/bin/python" -c "$1"',
            "sim",
            code,
        ],
        env=env,
        check=True,
    )
