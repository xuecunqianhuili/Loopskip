from types import SimpleNamespace
from variants.grip_hold import install
import numpy as np
def record(obs,tr,cmd,info):
    tr.append(dict(physical_step=obs['physical_step'],gripper_cmd=float(cmd[0,6])))
    return dict(actions=cmd.copy())
s=SimpleNamespace(chunk_size=10,_record=record)
install(None,s,{'E':10})
def test(sign,count,tail):
    hist=[]
    a=np.ones((32,7),dtype=np.float32)
    a[:,6]=sign
    b=a.copy()
    if count:a[10-count:,6]*=-1
    if not tail:a[12,6]=sign
    assert np.array_equal(s._record({'physical_step':0},hist,a,{})['actions'],a)
    yield
    out=s._record({'physical_step':10},hist,b,{})['actions']
    expected=b.copy()
    if tail and 0<count<=3: expected[:3,6]= -sign
    assert np.array_equal(out,expected) and hist[-1]['gripper_cmd']==out[0,6]
    yield
for count in range(6):
    for tail in (True,False):
        list(zip(test(1,count,tail),test(-1,count,tail),strict=True))
print('short reversals in both directions, unchanged long dwell, old tail disagreement, reset and mixed sessions OK')
