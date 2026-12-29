"""R13-compatible B1 server with request-local visual conditioning and route-specific graphs."""
from paths19 import *
from copy import copy
import ctypes as C
import policy13 as p
from policy_audit import native_call
sys.path.append(str(GR/'eval'))
from backend_lock import driver,harness,backend
from loopedwam.data.text import DEFAULT_PROMPT

# Host-only constructor from R13B, same pinned Rank implementation, no TP state.
class HostRank(driver.Rank):
    def __init__(self):
        check(torch.cuda.device_count()==1 and torch.cuda.current_device()==0,'one visible GPU')
        self.device=0
        self.rt=C.CDLL('libcudart.so.'+torch.version.cuda.split('.')[0])
        self.rt.cudaGetErrorString.restype=C.c_char_p
        self.stream=torch.cuda.Stream(device=0)
        self.handle=driver.Ptr(self.stream.cuda_stream)
        self.pool=torch.cuda.graph_pool_handle()
        self.graphs={}
        self.capturing=False
        with self.active():self.state=torch.zeros(1,dtype=torch.int32,device=0)

class Route:
    infer_action=elastic.LoopedWAME.infer_action
    def __init__(self,net,case,mode):
        self.net,self.case,self.mode=net,case,mode
    @property
    def parent(self):return self.net.parent
    def eval(self):return self.net.eval()
    def rollout(self,sample,schedule,noise):
        check(tuple(schedule)==(self.outer,)*2,'native steps')
        return solve(self.net,self.case,sample,noise,self.mode)
    @property
    def outer(self):return 2 if self.case=='U36' else 4

class Graph(Route):
    def __init__(self,net,case,domain,audit=False,profile=False):
        super().__init__(net,case,'deployed')
        self.rank=HostRank()
        self.count=0;self.audit=audit;self.profile=profile
        self.inputs=None;self.events={}
        self.key=(domain,case,model(domain)['checkpoint_sha256'],1,32,net.parent.action_dim)
    def build(self,values):
        r=self.rank
        self.inputs={k:torch.empty_strided(v.shape,v.stride(),dtype=v.dtype,device=v.device) for k,v in values.items()}
        for k,x in self.inputs.items():x.fill_(int(k=='context_mask'))
        sample={k:v for k,v in self.inputs.items() if k!='noise'}
        z=self.inputs['noise']
        if self.profile:
            self.events={k:torch.cuda.Event(enable_timing=True,external=True) for k in
                         ['start','vision_condition','schedule','action_0','solver_0','action_1','solver_1']}
        def mark(key):self.events[key].record()
        def body():
            def f():
                if self.profile:
                    mark('start')
                    return profile_solve(self.net,self.case,sample,z,mark)
                return solve(self.net,self.case,sample,z)
            if r.capturing:
                trace=Audit(self.net,self.case)
                self.output=trace.run(f) if not self.profile else f()
                if self.audit:self.trace=trace
            else:self.output=f()
            return self.output
        r.capture(self.key,body,width=None,stream=r.stream)
        check(self.key in r.graphs,'graph capture')
    def rollout(self,sample,schedule,noise):
        check(tuple(schedule)==(self.outer,)*2 and noise.shape==(1,32,self.net.parent.action_dim),'schedule')
        v=dict(sample,noise=noise);r=self.rank
        outer=torch.cuda.current_stream()
        r.stream.wait_stream(outer)
        with r.active():
            if self.inputs is None:self.build(v)
            check(self.inputs.keys()==v.keys(),'fields')
            for k,x in v.items():
                y=self.inputs[k]
                check((x.shape,x.stride(),x.dtype,x.device)==(y.shape,y.stride(),y.dtype,y.device),'graph ABI '+k)
                y.copy_(x)
            r.launch(self.key)
            self.count+=1
        outer.wait_stream(r.stream)
        return self.output
    def close(self):
        if self.key in self.rank.graphs:self.rank.release(self.key)

class Engine:
    def __init__(self,domain,profile=False):
        self.domain=domain
        self.b={'robotwin':'twin','robocasa_gr1':'gr1'}[domain]
        m=model(domain)
        self.ep=p.StaticPolicy(self.b,Path(m['checkpoint']),Path(m['stats']))
        self.net=self.ep.base.model
        verify_net(self.net,domain)
        self.server=harness.NativeB1(self.dispatch)
        self.graphs={};self.profile=profile;self.episode='gate'
        self.noise=describe(torch.randn((1,32,self.net.parent.action_dim),generator=torch.Generator().manual_seed(42)))
        self.backend=backend()
        self.key=sig(self.backend)
        check(self.ep.t5=='layer-wise','text placement')
    def policy(self,route):
        pol=copy(self.ep.base)
        pol.model=route;pol.action_loops=route.outer;pol.steps=2
        return pol
    def dispatch(self,c,obs,text,*,timed=False):
        g=self.graphs[c]
        before=g.count
        image,state=p.prepare(self.b,obs,text,self.ep.device)
        chunk=self.policy(g)(image,state,text)
        cmd=p.package(self.b,chunk)
        check(g.count==before+1,'replay')
        if timed:return cmd,{}
        check(describe(g.inputs['noise'])==self.noise,'noise')
        return cmd,dict(noise=self.noise['sha256'],action=command(cmd),chunk=describe(chunk),image=describe(image),state=describe(state))
    def predict(self,c,obs,text,timed=False,audit=False):
        if c not in self.graphs:self.graphs[c]=Graph(self.net,c,self.domain,audit,self.profile)
        return self.server.predict(c,obs,text,timed=timed,session_id='R19A',episode_id=self.episode)
    def close(self):
        for g in self.graphs.values():g.close()
        self.graphs.clear()
    def gate(self,obs,text):
        result={}
        for c in CASES:
            ref=Audit(self.net,c);act=Audit(self.net,c)
            oracle=self.policy(Route(self.net,c,'explicit'))
            if c in ('F60','U36'):oracle.model=self.net
            target=ref.run(lambda:native_call(self.b,oracle,obs,text))
            evidence=ref.freeze()
            image,state=p.prepare(self.b,obs,text,self.ep.device)
            pol=self.policy(Route(self.net,c,'traversal'))
            chunk=act.run(lambda:pol(image,state,text))
            check(evidence==act.freeze(),'traversal vs reference '+c)
            cmd=p.package(self.b,chunk)
            check(command(target)==command(cmd),'control vs native')
            try:
                fast,meta=self.predict(c,obs,text,audit=True)
                g=self.graphs[c]
                check(g.trace.freeze()==evidence and meta['chunk']==describe(chunk) and
                      command(fast)==command(cmd),'accelerated mismatch '+c)
                check(evidence['tensors']['noise']==self.noise,'noise')
                result[c]=dict(spec=spec(c),reference='independent physical table' if c=='BS2-42' else 'native '+str(SCHEDULE[c]),
                               byte_equal=True,evidence=evidence,graph_replays=g.count,io=meta)
            finally:self.close()
        return dict(paths=result,instruction=text,backend=self.backend,noise=self.noise)
