import numpy as np
import json
from types import SimpleNamespace
from variants.grip_hold import install
from variants import serializable
def record(obs,tr,cmd,info):
    tr.append(dict(physical_step=obs['physical_step'],gripper_cmd=float(cmd[0,6])))
    return dict(actions=cmd.copy())
servers=[SimpleNamespace(chunk_size=10,_record=record) for _ in range(2)]
for s,wrap in zip(servers,[install,serializable(install)]):wrap(None,s,{'E':10})
rng=np.random.default_rng(42)
traces=[[],[]]
errs=0
for j in range(400):
    cmd=rng.normal(size=(32,7)).astype('float32')
    cmd[:,6]=np.sign(cmd[:,6])
    a,b=[s._record(dict(physical_step=j*10),tr,cmd,{})['actions'] for tr,s in zip(traces,servers)]
    assert np.array_equal(a,b)
    try:json.dumps(traces[0][-1])
    except TypeError:errs+=1
    assert json.loads(json.dumps(traces[1][-1],allow_nan=False))['hold']==traces[0][-1]['hold']
assert errs>0
print('exact command equality and valid JSON on 400 requests, reproduced serialization errors',errs)
