"""One finite, non-scoring diagnostic of predeclared task ordinals. No model import."""
from base19 import *
import episodes19 as e
u=os.environ['CUDA_VISIBLE_DEVICES']
dev=next(x for x in read(R13/'checks/devices.json') if x['uuid']==u)
s=e.sim(e.G)
folder=A/e.G/'stability'
plan=read(folder/'reset_plan.json')
for k,n in plan:
    out=folder/'reset_probes'/f'{k:03}.json'
    if out.exists():
        check(len(signed(out)['poses'])==n,'probe number')
        continue
    with tempfile.TemporaryDirectory(dir=A/'tmp',prefix='init-test-') as tmp:
        env=s.prepare(Path(tmp),dev)
        script='set -eu; source "$OUT/src/gr1_env.sh"; exec "$OUT/env/gr1/bin/python" -u "$@"'
        cmd=['bash','-c',script,'R19A-reset',str(folder/'reset_only19.py'),str(k),str(n)]
        subprocess.run(cmd,cwd=tmp,env=env,check=True,timeout=400)
        docs=[]
        for i in range(n):
            z=read(Path(tmp)/'checks'/f'{i}.json')
            ref=e.scene_path(e.G,z['id'])
            if ref.is_file():check(z['frame']==signed(ref)['frame_evidence'],'first frame changed')
            docs.append(z)
        e.freeze(out,dict(time=now(),poses=docs,scored=False,models=0,gpu=dev,source={x:sha(folder/x) for x in ['pose19.py','reset_only19.py','reset_plan.json']}))
        print(now(),'reset evidence',k,n,flush=True)
