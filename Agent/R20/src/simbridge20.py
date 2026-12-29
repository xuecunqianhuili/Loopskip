"""R19A fast RGB observation and R13A verified GR1 command loop, with replay witnesses."""
import hashlib,inspect,os,json,sys,random,base64
from pathlib import Path
import numpy as np
from simfinger20 import fingerprint, A,FRESH,ROOT,sha,sig,require
sys.path.insert(0,str(FRESH/'src'))
import simfast19 as fast

def state_item(x):
    if x is None or isinstance(x,(str,float,int,bool)):return x
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):
        require(x.dtype.kind!='O','object array')
        return [x.dtype.str,list(x.shape),sha(x.tobytes())]
    if isinstance(x,dict):return {str(k):state_item(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)) or type(x).__name__=='deque':return [state_item(i) for i in x]
    raise TypeError(type(x))

def snapshot(raw,cell,index):
    out=fingerprint(raw)
    if not raw.timestep:
        ref=EXPECTED[str(index)]
        require(all(ref[k]==v for k,v in out.items()),f'wrong post-reset dynamics {cell} {index}')
    return dict(out,initial_id_match=not raw.timestep,rng_match=not raw.timestep,scene_seed_match=raw.seed==SEED*1000)

def observe(raw,m,doc,archive):
    import mujoco
    sim=raw.sim
    flags=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(sim.model._model,flags),dtype=np.float64)
    mujoco.mj_getState(sim.model._model,sim.data._data,state,flags)
    require(np.isfinite(state).all(),'nonfinite physics')
    cc=raw.robots[0].composite_controller
    ctrls={};targets={}
    for part,c in cc.part_controllers.items():
        attrs={name:v for name,v in vars(c).items() if isinstance(v,(str,int,float,bool,np.ndarray,np.generic)) or v is None}
        for key in ('goal_qvel','goal_qpos','torques','joint_pos','joint_vel','kp','kd'):
            if key in attrs and attrs[key] is not None:targets[part+'.'+key]=np.asarray(attrs[key]).tolist()
        ctrls[part]=state_item(attrs)
    n=len(doc['controls'])
    require(n==len(m.reward)==len(m.done)==raw.timestep and n%12==0,'control clock')
    good=bool(any(v>0 for v in m.reward))
    recent=doc['controls'][-12:]
    wrapper=state_item(dict(obs=m.obs,reward=m.reward,done=m.done,info=m.info))
    clock=[n,float(raw.cur_time).hex(),float(sim.data.time).hex(),bool(raw.done)]
    rng=state_item([random.getstate(),np.random.get_state(),raw.rng.bit_generator.state])
    out=dict(phys=sha(state.tobytes()),controller=sig(ctrls),wrapper=sig(wrapper),clock=clock,
             rng=sig(rng),prefix_success=good,remaining=720-n,recent=sig(recent))
    if archive:
        out['backup']=dict(integration_f64=base64.b64encode(state.tobytes()).decode(),
            target=targets,raw_rng=raw.rng.bit_generator.state,recent_rewards=[v['reward_hex'] for v in recent])
    return out

class Trace(fast.Trace):
    def install(self,transport,sim,modules):
        if SEED:
            # Keep the pinned R13A command verification intact. Change only the native reset stream.
            sim.EXPECTED=EXPECTED
            source=inspect.getsource(sim.run)
            for before,after in [('random.seed(0)',f'random.seed({SEED})'),
                ('SeededSimulation(proxy, 0)',f'SeededSimulation(proxy, {SEED})'),
                ('env.reset(seed=0)',f'env.reset(seed={SEED})'),
                ('raw.seed != 0',f'raw.seed != {SEED*1000}'),
                ('scene_seed=0,',f'scene_seed={SEED*1000},'),
                ('count <= 50','count <= 100000'),
                ('if i < start:', 'if i < start or str(i) not in EXPECTED:')]:
                require(before in source,'missing seed point '+before)
                source=source.replace(before,after)
            exec(compile(source,'R20-seeded-gr1_sim.py','exec'),vars(sim))
        fast.pose.snapshot=snapshot
        super().install(transport,sim,modules)

    def begin(self,env,obs):
        # In a sparse dev-123 range only, already labelled 123 roots get the
        # ordinary native reset, then skip simulation without consuming control.
        if str(self.index) not in EXPECTED:
            require(SEED and os.environ['SIM_SPARSE']=='1','missing expected ordinal')
            self.completed+=1
            return
        self.multi=env.envs[0]
        super().begin(env,obs)

    def watch_connection(self,link):
        super().watch_connection(link)
        send=link.send
        def checked(message):
            if message[0]=='plan':
                info=message[-1]
                detail=observe(self.raw,self.multi,self.current,os.environ['SIM_ARCHIVE']=='1')
                message=(*message[:-1],dict(info,witness=detail))
            return send(message)
        self.patch(link,'send',checked)

if __name__=='__main__':
    args=sys.argv[1:]
    cell=int(os.environ['SIM_CELL']);SEED=int(os.environ['SIM_SEED'])
    EXPECTED=json.loads((Path(os.environ['OUT'])/'expected.json').read_bytes())
    require(sha(Path(fast.__file__).read_bytes())=='e6abf21e29488dd1d2e7f1f4181772efaafbe039d2fe20039159542a4910847d','simfast signature')
    for p in [A/'src/bridge.py',A/'src/gr1_sim.py',Path(os.environ['OUT'])/'src/bridge.py',
              Path(os.environ['OUT'])/'src/gr1_env.sh',Path(os.environ['OUT'])/'eval/precision.py']:
        require(sha(p.read_bytes())==fast.timed.PINNED[p.resolve().name],'pinned simulator '+str(p))
    require(Path.cwd().is_relative_to(ROOT/'tmp') and args[2]=='gr1' and args[4]=='tabletop','bad launch scope')
    trace=Trace('fast',cell,int(args[-2]),int(args[-3]),Path(os.environ['OUT']))
    fast.timed.execute(args,A/'src/bridge.py',trace)
    require(trace.drained or trace.completed==trace.end-trace.start,'nonempty stream expected')
