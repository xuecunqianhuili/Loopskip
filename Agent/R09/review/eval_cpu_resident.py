"""Low-priority CPU FP32 preflight, excluded from deployment gates and statistics."""
from deploy09 import *
import time
from inference import Resident
from adapter.eval_libero import to_libero_actions
from unittest.mock import patch
import native08
assert not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_initialized()
assert digest(BASE)==BASE_SHA and digest(INPUT)==read(C/'four_suites.json')['sha256']
sys.addaudithook(deny)
tic=time.monotonic()
resident=Resident('preflight_cpu',BASE,8,8,5,device='cpu')
print('loading finished',time.monotonic()-tic)
obs=torch.load(INPUT,weights_only=True)
original=resident.net.velocity
steps=[]
def call(z,tau,*a,**kw):
    v=original(z,tau,*a,**kw)
    steps.append((z,v,kw['native_timestep']))
    print('velocity',len(steps),time.monotonic()-tic)
    return v
with torch.inference_mode():
    args=resident.inputs(obs['images'],obs['states'],obs['prompts'])
    with patch.object(resident.net,'velocity',call):
        p=resident.plan(args)
    assert len(steps)==5
    times,dt=resident.net.parent.infer_action_scheduler.build_inference_schedule(5,p.device,p.dtype,shift_override=1.)
    out={}
    for i,(z,v,t) in enumerate(steps):
        assert t.eq(times[i]).all()
        u=z+v*dt[i]
        if i<4:assert torch.equal(u,steps[i+1][0])
        else:assert torch.equal(resident.action.backward(u),p)
        out[f'v{i}']=v.float()
        out[f'z{i}']=u.float()
    assert torch.isfinite(p).all() and p.shape==(4,8,7)
    out['physical']=p
    out['command']=torch.from_numpy(np.stack([to_libero_actions(row) for row in p.numpy()]))
    assert torch.equal(args[4],native08.initial_noise(4,'cpu',8))
    assert torch.equal(out['command'][...,:6],p[...,:6])
    assert torch.equal(out['command'][...,6],torch.sign(1-2*p[...,6]))
    assert not torch.cuda.is_initialized()
    data=dict(status='PASS',host='CPU FP32',formal=False,real_episodes=0,cuda_initialized=False,
         hashes=hashes(out),b4=[4,8,7],times=times.tolist(),deltas=dt.tolist(),
         obs_sha256=digest(INPUT),model_sha256=BASE_SHA,blocked_label_access=True,
         elapsed_sec=time.monotonic()-tic)
    save(C/'eval_cpu_resident.json',data)
    print(data)
