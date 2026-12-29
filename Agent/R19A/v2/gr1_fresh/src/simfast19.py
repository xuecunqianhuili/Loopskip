"""GR1 isolated native / deferred RGB comparison. No new policy, renderer or simulator."""
import hashlib
import importlib.util
import sys
import json
import os
from functools import wraps
from pathlib import Path
from time import perf_counter_ns

V2=Path(__file__).resolve().parents[2]
GR=V2/'robocasa_gr1'
VIDEO='video.ego_view_bg_crop_pad_res256_freq20'

def require(ok,reason):
    if not ok:raise RuntimeError('GR1 observation safety: '+reason)

def sha(b):return hashlib.sha256(b).hexdigest()

def pinned(path,digest):
    require(sha(path.read_bytes())==digest,'unexpected '+path.name)
    spec=importlib.util.spec_from_file_location(path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

timed=pinned(GR/'profile/timed_sim19.py','4ed3868a3cc465b873731ca92c58aed4648dec069ef9e8f530f8407fe63f1fc1')
pose=pinned(GR/'stability/pose19.py','ff7506be1b1b7e73692cfeb2d287e3bead2cf5aa0af2b8daf5aa294953542d94')

def verify_modules(client):
    pins=[
        (client,'a90f91a1401d510dcdd5b21f46d467289d9f45481e4348840e9c84bf83e96c00'),
        (client.sim,'625047ec10819ea66d65436942fc65a17fa2dc0b096b45f0f84732701c42e7d0'),
        (sys.modules[client.sim.MultiStepWrapper.__module__],'15e8abe0cce3d96226ed103bd13374e438a4aca8d41b8ed1f84b8577722169bd'),
        (sys.modules['robosuite.utils.observables'],'83e7bc67745477d207c09c4a5eb86e280909b06531ab7346595a45a84200dcfd'),
        (sys.modules['robosuite.environments.robot_env'],'222042bea966aad1374ad6b478c254a50507d2e817adfeba4348c350a802ac03'),
        (sys.modules['robosuite.environments.base'],'d28f5c6cd07d23a650f585c3aa2b17122b2abc234c4f327619eca6de0d5fcecc'),
        (sys.modules['robocasa.utils.gym_utils.gymnasium_groot'],'b5b0dedaf051dff21e85e72635150cc8e5c9fcd6c203d8260a1bc9f76a687e5f'),
        (sys.modules['robocasa.utils.gym_utils.gymnasium_basic'],'637707002866e3432555ab13db744970780be757c1f26f09454ad5899d2f0bea')]
    for mod,ref in pins:
        require(sha(Path(mod.__file__).read_bytes())==ref,'source '+mod.__name__)

class ProtectedCache(dict):
    """Non-camera sensors may not consume a camera entry during a deferred chunk."""
    def guard(self,key):
        require(key!=self.rgb,'sensor depends on intermediate camera')
    def __getitem__(self,key):
        self.guard(key)
        return super().__getitem__(key)
    def get(self,key,*a):
        self.guard(key)
        return super().get(key,*a)
    def pop(self,key,*a):
        self.guard(key)
        return super().pop(key,*a)
    def setdefault(self,key,*a):
        self.guard(key)
        return super().setdefault(key,*a)
    def items(self):raise RuntimeError('unverified sensor cache inspection')
    values=items
    copy=items

def validate_multi(m):
    require(m.n_action_steps==12 and m.max_episode_steps==720 and
            list(m.video_delta_indices)==[0] and list(m.state_delta_indices)==[0] and
            m.video_horizon==m.state_horizon==m.max_steps_needed==1,'expected latest-only B1 x 12')

def camera(raw,gym):
    mod=sys.modules['robosuite.utils.observables']
    require(gym.enable_render and raw.use_camera_obs and len(raw.camera_names)==1 and
            not any(raw.camera_depths) and all(s is None for s in raw.camera_segmentations),'not RGB-only')
    key=raw.camera_names[0]+'_image'
    require(gym.render_obs_key==key and [k for k,v in raw._observables.items() if v.modality=='image']==[key],
            'extra image sensors')
    ob=raw._observables[key]
    require(type(ob) is mod.Observable and ob._enabled and ob._active and
            ob._corrupter is mod.NO_CORRUPTION and ob._filter is mod.NO_FILTER and
            ob._delayer is mod.NO_DELAY and ob._current_delay==0 and
            ob._sampling_timestep==1/raw.control_freq and ob._sensor.__name__=='camera_rgb' and
            ob._sensor.__module__=='robosuite.environments.robot_env' and
            ob.obs.shape==(800,1280,3) and str(ob.obs.dtype)=='uint8','unverified RGB observable')
    return key,ob

def video(x):
    require(x.shape==(1,1,256,256,3) and str(x.dtype)=='uint8','video shape')
    return sha(x.tobytes())

def clock(ob,raw):
    return [float(raw.sim.data.time).hex(),float(ob._time_since_last_sample).hex(),
            bool(ob._sampled),float(ob._current_delay).hex()]

def publish(path,data):
    blob=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    tmp=path.with_suffix('.tmp')
    with tmp.open('xb') as f:
        f.write(blob);f.flush();os.fsync(f.fileno())
    try:os.link(tmp,path)
    finally:tmp.unlink()

class Trace(timed.Timings):
    def __init__(self,mode,cell,start,end,out):
        super().__init__()
        self.mode,self.cell,self.start,self.end,self.out=mode,cell,start,end,out
        self.index=-1
        self.current=None
        self.basis={}
        self.completed=0
        self.drained=False
        self.vector=False

    def install(self,transport,sim,modules):
        super().install(transport,sim,modules)
        get_client=sim._client
        @wraps(get_client)
        def prepare():
            client=get_client()
            self.client=client
            if self.mode=='fast':verify_modules(client)
            vec=client.gym.vector.SyncVectorEnv
            reset,step=vec.reset,vec.step
            @wraps(reset)
            def observed_reset(env,*a,**kw):
                require(self.current is None and not self.vector,'unexpected reset')
                result=reset(env,*a,**kw)
                self.index+=1
                if self.index>=self.start:self.begin(env,result[0])
                return result
            @wraps(step)
            def observed_step(env,*a,**kw):
                require(self.current is not None and not self.vector,'unexpected step')
                if self.mode=='fast':validate_multi(env.envs[0])
                before=len(self.current['controls'])
                require(before==12*(len(self.current['plans'])-1),'nonsequential request')
                self.vector=True
                try:result=step(env,*a,**kw)
                finally:self.vector=False
                n=len(self.current['controls'])-before
                if self.mode=='fast':
                    require(n==12 and self.latest==before+12,'no real terminal observation')
                self.next_video=video(result[0][VIDEO])
                return result
            self.patch(vec,'reset',observed_reset)
            self.patch(vec,'step',observed_step)
            return client
        self.patch(sim,'_client',prepare)

    def begin(self,env,obs):
        require(len(env.envs)==1 and self.index<self.end,'trial ordinal')
        m=env.envs[0]
        gym=m.unwrapped
        raw=gym.env
        self.raw=raw
        self.latest=0
        self.next_video=video(obs[VIDEO])
        initial=pose.snapshot(raw,self.cell,self.index)
        require(initial['initial_id_match'] and initial['rng_match'] and initial['scene_seed_match'],'reset identity')
        if self.mode=='fast':
            require(type(m) is self.client.sim.MultiStepWrapper and gym is m.env.unwrapped,'unverified wrapper')
            validate_multi(m)
            # Reject video recorders, transformed observations or unrecognized intermediate consumers.
            e=m.env
            while e is not gym:
                require(type(e).__module__.startswith('gymnasium.') and
                        type(e).__name__ in ('OrderEnforcing','PassiveEnvChecker','TimeLimit'),'unexpected Gym wrapper')
                e=e.env
        if self.mode=='fast':
            key,ob=camera(raw,gym)
        else:
            key=gym.render_obs_key
            ob=raw._observables[key]
        self.key,self.obs=key,ob
        self.current=dict(mode=self.mode,cell=self.cell,trial=self.index,poses={'0':initial},
                          controls=[],plans=[],counts=dict(real=0,deferred=0))
        self.orig_step=raw.step
        self.had_step='step' in vars(raw)
        raw.step=self.physical

    def physical(self,action):
        doc=self.current
        require(self.vector and doc is not None,'control outside vector')
        n=len(doc['controls'])+1
        raw=self.raw
        ob=self.obs
        require(raw._observables[self.key] is ob and ob._current_delay==0,'camera replaced')
        calls=[]
        skip=self.mode=='fast' and n%12!=0
        native=ob._sensor
        @wraps(native)
        def sense(cache):
            calls.append(clock(ob,raw))
            if skip:
                # Only for the discarded inner slot. No draw, no fake pixels, no camera clock edits.
                # Keep normal observable copies, gym image processing and all nonvisual observations.
                doc['counts']['deferred']+=1
                return ob._current_observed_value
            frame=native(cache)
            doc['counts']['real']+=1
            self.latest=n
            return frame
        ob._sensor=sense
        previous=raw._obs_cache
        if self.mode=='fast':
            guard=ProtectedCache(previous)
            guard.rgb=self.key
            raw._obs_cache=guard
        try:
            result=self.orig_step(action)
            if self.mode=='fast':
                require(raw._obs_cache is guard and not (skip and result[2]),'intermediate terminal/cache changed')
                require(n%12 or (calls and self.latest==n),'missing sampled RGB')
                previous.clear()
                previous.update(guard)
        finally:
            ob._sensor=native
            if self.mode=='fast':raw._obs_cache=previous
        st=raw.sim.get_state()
        h=hashlib.sha256(st.flatten().tobytes())
        h.update(raw.sim.data.ctrl.tobytes())
        rng=sha(json.dumps(raw.rng.bit_generator.state,sort_keys=True).encode())
        doc['controls'].append(dict(state=h.hexdigest(),command=sha(action.tobytes()),reward_hex=float(result[1]).hex(),
                                    done=bool(result[2]),rng=rng,camera_clock=[calls,clock(ob,raw)]))
        if n in (1,12):doc['poses'][str(n)]=pose.snapshot(raw,self.cell,self.index)
        return result

    def watch_connection(self,link):
        super().watch_connection(link)
        send,recv=link.send,link.recv
        def receive():
            response=recv()
            if response is None:
                # R13A plan() raises Captured before any physical action is dispatched.
                doc=self.current
                require(not self.drained and doc is not None and not self.vector and
                        len(doc['plans'])==1 and not doc['controls'] and self.index==self.start+self.completed,
                        'drain only before first control')
                self.drained=True
                self.current=None
            return response
        self.patch(link,'recv',receive)
        def observed(message):
            tag=message[0]
            if tag=='plan':
                _,idx,_,obs,_,info=message
                doc=self.current
                require(doc and idx==self.index and len(doc['controls'])==12*len(doc['plans']),'plan ordinal')
                require(info['initial_id']==doc['poses']['0']['initial_id'],'plan initial state')
                require(self.mode!='fast' or self.latest==len(doc['controls']),'camera stale')
                digest=video(obs['video.ego_view'])
                require(digest==self.next_video,'non-native policy frame')
                doc['plans'].append(digest)
            elif tag=='commit':
                _,idx,_,success,steps,termination=message
                self.commit(idx,success,steps,termination)
            elif tag=='done':
                require(self.current is None and (self.drained or self.completed==self.end-self.start),'missing trial')
            else:raise RuntimeError('unrecognized transport')
            return send(message)
        self.patch(link,'send',observed)

    def commit(self,idx,success,steps,termination):
        doc=self.current
        require(doc and idx==self.index and len(doc['controls'])==steps and
                len(doc['plans'])==(steps+11)//12,'commit ordinal')
        if self.mode=='fast':require(steps==self.latest and steps%12==0,'partial final chunk')
        stats={}
        for k,(n,ns) in self.counts.items():
            cn,cs=self.basis.get(k,(0,0))
            if n!=cn:stats[k]=[n-cn,round((ns-cs)/1e6,5)]
        self.basis={k:tuple(v) for k,v in self.counts.items()}
        doc.update(steps=steps,success=success,termination=termination,timing=stats)
        if self.had_step:self.raw.step=self.orig_step
        else:del self.raw.step
        publish(self.out/'checks'/f'trace-{idx}.json',doc)
        self.completed+=1
        self.current=None

def main():
    args=sys.argv
    require(len(args)==11 and args[1] in ('native','fast') and 0<=int(args[2])<24,'arguments')
    mode,cell=args[1],int(args[2])
    expected=timed.check_command([args[0],'--non-scoring',*args[3:]])
    start,end=int(args[-2]),int(args[-3])
    require(pose.index()[f'{cell:03}-{start:03}']['task']==args[6],'wrong cell')
    trace=Trace(mode,cell,start,end,Path(os.environ['OUT']))
    begin=perf_counter_ns()
    ok=False
    try:
        timed.execute(args[3:],expected,trace)
        require(trace.drained or trace.completed==end-start,'unverified run')
        ok=True
    finally:
        summary=trace.report(ok,perf_counter_ns()-begin)
        summary.pop('scored',None)
        print('GR1_SIM_PROFILE',json.dumps(dict(summary,mode=mode,cell=cell,drained=trace.drained),separators=(',',':')),flush=True)

if __name__=='__main__':main()
