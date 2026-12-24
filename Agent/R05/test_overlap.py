import numpy as np
from types import SimpleNamespace
from variants.overlap import install
def record(obs,trace,cmd,log):
    trace.append(dict(physical_step=obs['physical_step']))
    return dict(actions=cmd.copy())
s=SimpleNamespace(_record=record,chunk_size=10)
install(None,s,{'E':10})
a,b=[],[]
rng=np.random.default_rng(42)
u,v,w=rng.normal(size=(3,32,7)).astype('float32')
u[:,6]=w[:,6]=1
v[:,6]=-1
def send(tr,x):
    return s._record({'physical_step':10*len(tr)},tr,x,{})['actions']
assert np.array_equal(send(a,u),u) and np.array_equal(send(b,v),v)
assert np.array_equal(send(b,w),w) and b[-1]['overlap_conflict']
x=send(a,w)
assert a[-1]['overlap_changed'] and np.array_equal(x[:,3:],w[:,3:]) and np.array_equal(x[3:],w[3:])
np.testing.assert_allclose(x[:3,:3],w[:3,:3]+np.array([.5,1/3,1/6])[:,None]*(u[10:13,:3]-w[:3,:3]),atol=1e-6)
a.clear()
assert np.array_equal(send(a,w),w)
print('first prediction, mixed session order, aligned translation only, conflict bypass and reset OK')
