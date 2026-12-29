"""Separate reset-only worker. No renderer or policy. Exports hashes only."""
import sys, os, json, hashlib, random, runpy, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
A=ROOT.parent/'R13A'
R19=ROOT.parent/'R19A'
FRESH=R19/'v2/gr1_fresh'
RESET=R19/'gr1_render/v1/reset_index.json'
SRC=ROOT/'src'
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sig(x):return sha(canon(x).encode())
def require(b,what):
    if not b:raise ValueError(what)

def canonical(row,quat=False):
    x=np.atleast_1d(row).astype('<f8',copy=True)
    require(np.isfinite(x).all(),'nonfinite pose')
    if quat:
        y=x[-4:]
        norm=float(np.linalg.norm(y))
        require(abs(norm-1)<1e-4,'invalid quaternion')
        y/=norm
        if y[np.argmax(abs(y))]<0:y*=-1
    return np.rint(x*1e6).astype('<i8').tolist()

def fingerprint(raw):
    state=raw.sim.get_state().flatten()
    model,data=raw.sim.model,raw.sim.data
    require(np.isfinite(state).all() and np.isfinite(data.ctrl).all(),'nonfinite reset')
    initial=sha(state.tobytes()+data.ctrl.tobytes())
    rng=sha(json.dumps(raw.rng.bit_generator.state,sort_keys=True).encode())
    objects=[];joints=[]
    for name,(pos,q,obj) in sorted(raw.object_placements.items()):
        objects.append([str(name),canonical(pos),canonical(q,True)])
    for name,typ in zip(model.joint_names,model.jnt_type):
        if name.startswith(('robot0_','gripper0_')):continue
        joints.append([name,canonical(data.get_joint_qpos(name),int(typ) in [0,1])])
    require(objects and joints,'missing placement/joints')
    return dict(initial_id=initial,rng_sha256=rng,layout=sig(objects),movable=sig(joints),
                body=sha(model.body_pos.tobytes()+model.body_quat.tobytes()))

def init_cpu():
    # Install the audited R13B private asset adapter. Rendering is explicitly disabled.
    root=Path(os.environ['OUT'])
    runpy.run_path(str(root/'src/bridge.py'),run_name='r20_reset_only')
    import gr1_sim
    def client_cpu():
        from robosuite.utils.mjcf_utils import CustomMaterial
        func=CustomMaterial.__init__
        scratch=str(root/'tmp/robosuite_temp_tex')
        func.__code__=func.__code__.replace(co_consts=tuple(scratch if c=='/tmp/robosuite_temp_tex' else c for c in func.__code__.co_consts))
        import sim_client
        return sim_client
    gr1_sim._client.__globals__['_native_client']=client_cpu
    client=gr1_sim._client()
    return gr1_sim,client

def reset_stream(client,task,seed,count):
    random.seed(seed);np.random.seed(seed)
    # MjRenderContext.__init__ invokes sim.forward() at _reset_internal entry.
    # Preserve the dynamics call and omit EGL/rasterization in this hash-only process.
    from robosuite.environments.base import MujocoEnv
    init=MujocoEnv._reset_internal
    def no_render(self):
        self.sim.forward()
        return init(self)
    MujocoEnv._reset_internal=no_render
    env=client.gym.make(task,enable_render=False,seed=seed*1000)
    try:
        raw=env.unwrapped.env
        require(not raw.has_offscreen_renderer and not raw.use_camera_obs and raw.hard_reset and raw.seed==seed*1000,'reset config')
        for index in range(count):
            np.random.seed(seed)
            raw.reset()
            yield fingerprint(raw)
    finally:env.close()

def main():
    cell,seed,count=map(int,sys.argv[1:])
    gr1,client=init_cpu();task=gr1.TASKS[cell]
    if seed==0:
        raw=RESET.read_bytes()
        require(sha(raw)=='136dce2d5b9d0bbc95171dd27d673dfc316f984c314bd3044efa7aecb0409ec0','reset index signature')
        index=json.loads(raw)[cell*50:(cell+1)*50]
    for i,f in enumerate(reset_stream(client,task,seed,count)):
        if seed==0:
            ref=index[i]
            require(ref['task']==task and ref['cell']==cell and ref['trial']==i and
                    all(ref['nonimage'][k]==f[k] for k in ('initial_id','rng_sha256')),f'official reset mismatch at {cell}-{i} {f.get("rng_sha256")==ref["nonimage"]["rng_sha256"]} RNG, {f.get("initial_id")==ref["nonimage"]["initial_id"]} physical')
        print('fingerprint',canon(dict(cell=cell,task=task,ordinal=i,seed=seed,**f)),flush=True)
if __name__=='__main__':main()
