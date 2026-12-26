import os,sys,subprocess,tempfile
from common13 import OUT,D,R,locked,cuda_query,read,require,stamp
sys.path.insert(0,str(OUT/'shared/eval'))
import protocol as p
folder=D/'src/render_probe'
sid='52917435f3bcfb43392c04b5b68ea7b2fb2c74d7020c286927a69bb1a04d55bf'
dev=p.L.load(p.root('cold',sid)/"primary.json")
with locked(OUT/'shared/run/gpu3.lock',False),tempfile.TemporaryDirectory(dir=D/'tmp',prefix='gr1-probe-') as temp:
    row=cuda_query()[3]
    require(dev['id']==3 and row['uuid']==dev["uuid"] and not row['r14c'] and row['free_mib']>9500 and not any(a[-1]=='R13B' for a in row['jobs']),'no GPU')
    require(not (OUT/'robotwin/run/training_wait').exists(),'training priority')
    env=p.simulator_env(temp,dict(kind='full',device=dev,sid=sid))
    print(stamp(),row,sys.argv)
    cmd=['bash','-c','source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"','probe',str(folder/'probe.py'),*sys.argv[1:]]
    subprocess.run(cmd,env=env,cwd=temp,check=True,timeout=300)
