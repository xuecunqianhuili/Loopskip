"""Same isolated interpreter and audit hook as the simulation, with no EGL context or policy."""
import sys, os, tempfile, subprocess
sys.path.insert(0,os.environ["OUT"]+"/shared/eval")
from protocol import *
dev = read(A/"checks/devices.json")[3]
job = dict(sid="private-xml-check", device=dev, kind="step0", cell=0, rep=None)
with tempfile.TemporaryDirectory(dir=D/"tmp",prefix="checkxml-") as tmp:
    env=simulator_env(tmp,job)
    env["CUDA_VISIBLE_DEVICES"]=""
    code = """
import runpy,sys,os
from pathlib import Path
d=runpy.run_path(os.environ['OUT']+'/src/bridge.py',run_name='probe')
g=d['prepare_mjcf'].__globals__
g['_native_client']=lambda:None
d['prepare_mjcf']()
from robocasa.models.objects.objects import MJCFObject
path = Path(os.environ['A'])/'vendor/gr1/robocasa-gr1-tabletop-tasks/robocasa/models/assets/objects/objaverse/bottled_water/bottled_water_11/model.xml'
before=set(path.parent.iterdir())
obj=MJCFObject(name='bottle',mjcf_path=str(path),scale=1.1)
files=[Path(x.get('file')) for x in obj.asset.findall('./*[@file]')]
assert files and all(x.is_file() and x.is_relative_to(path.parent) for x in files)
assert before==set(path.parent.iterdir()) and Path(obj.file).is_relative_to(Path.cwd()/'tmp')
assert not list(Path('tmp').glob('mjcf-*'))
print('PASS real bottle with private scratch and original dependencies',len(files))
"""
    subprocess.run(["bash","-c",'source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -c "$1"',"test",code], env=env,cwd=tmp,check=True)
