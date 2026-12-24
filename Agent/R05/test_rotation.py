import numpy as np
from types import SimpleNamespace
from variants.overlap import install as parent
from variants.rotation import install
def record(obs,trace,cmd,log):
    trace.append(dict(physical_step=obs['physical_step']))
    return dict(actions=cmd.copy())
a,b=[SimpleNamespace(_record=record,chunk_size=10) for _ in range(2)]
parent(None,a,{'E':10})
install(None,b,{'E':10})
rng=np.random.default_rng(42)
def episode():
    ta,tb=[],[]
    for j in range(5):
        u=rng.normal(size=(32,7)).astype('float32')
        u[:,6]=1 if j in (0,1,3) else -1
        x,y=[s._record(dict(physical_step=10*j),t,u,{})['actions'] for s,t in ((a,ta),(b,tb))]
        assert np.array_equal(x[:,:3],y[:,:3]) and np.array_equal(x[:,6],y[:,6]) and np.array_equal(x[3:],y[3:])
        if j==1:
            np.testing.assert_allclose(y[:3,3:6],u[:3,3:6]+np.array([.5,1/3,1/6])[:,None]*(prev[10:13,3:6]-u[:3,3:6]),atol=1e-6)
        else:assert np.array_equal(x,y)
        prev=u
        yield j
for _ in range(2):
    for i,j in zip(episode(),episode(),strict=True):assert i==j
print('parent translation and all gripper outputs identical, matched rotation update, conflict bypass, interleaved histories and reset OK')
