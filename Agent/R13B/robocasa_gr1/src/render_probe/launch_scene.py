"""Isolated diagnostic. No policy is loaded and no result directory is touched."""
import os,sys,subprocess,tempfile
from common13 import OUT,D,R,locked,cuda_query,read,require,stamp
sys.path.insert(0,str(OUT/'shared/eval'))
import run as c
folder=D/'src/render_probe'
sid=read(R/'eval_E.json')['sig']
c.validate(sid,False)
g=int(sys.argv[1])
dev=c.render_map()[g]
assert c.L.load(c.gate(sid,dev)/'gate.json')['status']=='PASS'
with locked(OUT/f'shared/run/gpu{g}.lock',False),tempfile.TemporaryDirectory(dir=D/'tmp',prefix='gr1-probe-') as temp:
    row=cuda_query()[g]
    require(not c.excluded(dev,row,[]) and row['free_mib']>9500,'no GPU')
    require(not c.training_wait() and not c.interrupted(),'priority')
    env=c.simulator_env(temp,dict(kind='full',device=dev,sid=sid))
    print(stamp(),row,sys.argv)
    cmd=['bash','-c','source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"','probe',str(folder/'scene.py'),*sys.argv[2:]]
    subprocess.run(cmd,env=env,cwd=temp,check=True,timeout=420)
