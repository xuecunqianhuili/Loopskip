"""Deterministic LIBERO native reset identities and nonrobot placement fingerprints."""
from pathlib import Path
from contextlib import contextmanager
import os, hashlib, json, random, fcntl, tempfile, time
import numpy as np
from adapter.eval_libero import SUITES,MAX_STEPS,RESOLUTION,SETTLING_STEPS,NOOP

BASE = Path(__file__).resolve().parents[1]
OFFICIAL = BASE / "checks/official_fingerprints.json"
BUDGET = {"train":48, "dev":16, "smoke":4}
SCALE = 1000000
def enc(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode()
def sha(data): return hashlib.sha256(data).hexdigest()
def sig(v): return sha(enc(v))
def read(f): return json.loads(Path(f).read_bytes())
def filed(f): return sha(Path(f).read_bytes())
def ctor(suite,tid): return int(sig(["R17-native-construction",suite,tid])[:8],16)
def key(split,suite,tid,index,attempt):
    k=sig([17042,split,suite,tid,index,attempt])
    return dict(root_key=k,split=split,suite=suite,task_id=tid,root_index=index,attempt=attempt,
                seed=int(k[:8],16),constructor_seed=ctor(suite,tid),slot=index%4,limit=MAX_STEPS[suite])
def quarantine(path,reason):
    path=Path(path)
    dest=BASE/"checkpoints/roots_quarantine"/(str(time.time_ns())+"-"+reason)/path.relative_to(BASE)
    dest.parent.mkdir(parents=True,exist_ok=True)
    path.replace(dest)
    print("isolated",path,dest,flush=True)
@contextmanager
def locked(name):
    p=BASE/"run"/("roots17_"+name+".lock")
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield
def save(p,v,lines=False):
    p=Path(p)
    assert p.resolve().is_relative_to(BASE)
    data=b''.join(enc(x)+b'\n' for x in v) if lines else enc(v)+b'\n'
    if p.exists() and p.read_bytes()==data:return
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix="."+p.name+".",suffix=".tmp",delete=False) as f:
        t=Path(f.name)
        f.write(data);f.flush();os.fsync(f.fileno())
    assert t.read_bytes()==data
    assert ([json.loads(x) for x in data.splitlines()] if lines else json.loads(data))==v
    if p.exists():
        bak=p.with_suffix(p.suffix+".previous."+str(time.time_ns()))
        os.link(p,bak)
    t.replace(p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def reseed(seed):
    np.random.seed(seed);random.seed(seed)
def metadata(suite,tid):
    from libero.libero import benchmark,get_libero_path
    obj=benchmark.get_benchmark_dict()[suite]().get_task(tid)
    path=Path(get_libero_path('bddl_files'))/obj.problem_folder/obj.bddl_file
    return obj,path
def make_env(suite,tid,render):
    from libero.libero.envs.env_wrapper import ControlEnv,OffScreenRenderEnv
    obj,path=metadata(suite,tid)
    reseed(ctor(suite,tid))
    env=(OffScreenRenderEnv if render else ControlEnv)(
        bddl_file_name=str(path),camera_heights=RESOLUTION,camera_widths=RESOLUTION,
        use_camera_obs=render,has_offscreen_renderer=render,hard_reset=False)
    assert not env.env.deterministic_reset and not env.env.hard_reset and env.env.control_freq==20
    return env,obj.language,filed(path)
def schema(env):
    model=env.sim.model
    joints=[]
    for name,adr,typ in zip(model.joint_names,model.jnt_qposadr,model.jnt_type):
        if name.startswith(("robot0_","gripper0_")):
            assert int(adr)<9
            continue
        assert int(adr)>=9
        size=(7,4,1,1)[int(typ)]
        joints.append(dict(name=name,adr=int(adr),size=size))
    assert joints and sum(j['size'] for j in joints)+9==model.nq
    return dict(nq=int(model.nq),nv=int(model.nv),na=int(model.na),joints=joints)
def fingerprint(flat,sch):
    # MuJoCo flattened state = time, qpos, qvel, act. Use no velocity, time, or
    # robot state for layout matching. A fixture absent from official qpos cannot
    # defeat a match on movable poses. Joint order/offsets are task-local.
    x=np.asarray(flat,dtype='<f8')
    assert x.ndim==1 and len(x)==1+sch["nq"]+sch["nv"]+sch["na"] and np.isfinite(x).all()
    values=[]
    for j in sch["joints"]:
        a=1+j["adr"];row=x[a:a+j["size"]].copy()
        if j["size"] in (7,4):
            q=row[-4:];norm=float(np.linalg.norm(q))
            assert abs(norm-1)<1e-4,(j,norm)
            q/=norm
            if q[np.argmax(np.abs(q))]<0:q*=-1
        values.extend(np.rint(row*SCALE).astype('<i8').tolist())
    return {"sha256":sha(x.tobytes()),"layout":sig(values)}
