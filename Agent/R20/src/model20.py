"""One R19A visual prefill. R15 taps. The chosen action graph alone is replayed."""
from common20 import *
import numpy as np,torch,threading
import paths19 as paths,service19 as native,policy13 as p,text20
from loopedwam.data.text import DEFAULT_PROMPT
from router20 import load_router
from worker import native as controls
import router20
torch.set_num_threads(1)
check([tuple(x) for x in router20.PATHS]==PATHS,'selector order')
def slots(u):
    k=PATHS[u]
    r=[list(range(3))+[2+i for i in k]+list(range(21,30)),
       list(range(3))+[2+i for i in range(1,7) if i not in k]+list(range(9,30))]
    check(list(map(len,r))==([15,27] if k else [12,30]),'depth')
    check(all(sum(paths.PHYS[j]==i for row in r for j in row)==5 for i in range(3,9)),'core calls')
    return r
for u in range(21):
    paths.SLOTS[u]=slots(u);paths.SCHEDULE[u]=(1,4)
check(paths.SLOTS[0]==paths.SLOTS['P42'] and paths.SLOTS[1]==paths.SLOTS['BS2-42'],'forced paths')
def fixed_noise():
    return torch.randn((1,32,29),generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32)
def pool(v3,v4,s):
    check(v4.shape==v3.shape==(1,256,1536),('token layout',v4.shape))
    t,m=s['context'],s['context_mask']
    check(t.shape==(1,128,4096) and m.shape==(1,128) and m.dtype==torch.bool,'text')
    with torch.autocast('cuda',enabled=False):
        return torch.cat([v4.float().mean(1),(v4.float()-v3.float()).mean(1),(t.float()*m[...,None]).sum(1)/m.sum(1,keepdim=True),s['proprio'][:,0].float()],dim=1)
def prefill(net,s):
    mot=net.parent.mot
    post=mot._post
    taps={};n=0
    def capture(*a,**kw):
        nonlocal n
        v=post(*a,**kw)
        if n in (20,26):taps[n]=v
        n+=1
        return v
    mot._post=capture
    try:ctx,mask,k,v,a=net.prefill(s)
    finally:del mot._post
    check(n==len(k)==len(v)==30 and ctx.shape==(1,129,4096),('visual depth/context',n,ctx.shape))
    return (k,v,a),net.conditioning(net.student_action,ctx,mask),pool(taps[20],taps[26],s)
def act(net,u,cache,cond,z,record=None):
    times,deltas=net.parent.infer_action_scheduler.build_inference_schedule(2,z.device,z.dtype,shift_override=1.)
    runner=paths.Traversal(net,u)
    outputs=[]
    for i,k in enumerate(paths.SCHEDULE[u]):
        vel=runner.velocity(z,(times[i]/1000).expand(len(z)),cond,cache,loops=k,d=.5,native_timestep=times[i].expand(len(z)))
        z=z+vel*deltas[i]
        outputs.extend([vel,z])
    return tuple(outputs)
class Graph:
    def __init__(self,fn):
        self.g=torch.cuda.CUDAGraph()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            for _ in range(2):fn()
            with torch.cuda.graph(self.g,stream=torch.cuda.current_stream()):self.out=fn()
    def run(self):
        self.g.replay()
        return self.out
def make_input(base,obs,text,pair):
    image,state=p.prepare('gr1',obs,text,base.model.parent.device)
    proprio=base.normalizer['state'].forward(torch.as_tensor(state))
    noise=fixed_noise()
    ctx,mask=pair
    check(mask.any() and ctx.shape==(128,4096),'empty context')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lat=base.model.parent.encode_image(image.unsqueeze(0).to('cuda',torch.float32))
    s=dict(first_frame_latents=lat,proprio=proprio.reshape(1,1,29).cuda(),
           context=ctx[None].to('cuda',torch.float32),context_mask=mask[None].to('cuda',torch.bool))
    return s,noise.cuda(),image,state
def cmd(base,out):
    chunk=base.normalizer['action'].backward(out.float().cpu())[0].numpy()
    return chunk,p.package('gr1',chunk)
class Engine:
    def __init__(self,weight=None,local=False):
        check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==os.environ['CUDA_VISIBLE_DEVICES'],'UUID')
        self.ep=p.StaticPolicy('gr1',Path(E['checkpoint']),Path(E['stats']))
        self.base=self.ep.base;self.net=self.base.model
        paths.verify_net(self.net,G)
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.noise=paths.describe(fixed_noise())['sha256']
        self.router=load_router(weight) if weight else None
        self.graphs={};self.local=local;self.pending=threading.local()
        self.server=native.harness.NativeB1(self.dispatch)
        if local:
            from graphtext19 import GraphPrompt
            p.load_streaming_t5(self.base.text,self.ep.device,resident=True)
            self.local=GraphPrompt(self.base.text,DEFAULT_PROMPT.format(task='unlocked_waist close drawer'))
    def encode(self,text):
        prompt=DEFAULT_PROMPT.format(task=text)
        if self.local:
            try:return self.local(prompt),{}
            finally:self.local.memo.clear()
        return text20.text(prompt)
    def load(self,obs,text,pair):
        s,z,im,state=make_input(self.base,obs,text,pair)
        if not hasattr(self,'s'):
            self.s=s;self.z=z
            self.visual=Graph(lambda:prefill(self.net,self.s))
        else:
            for k,v in s.items():self.s[k].copy_(v)
            self.z.copy_(z)
        self.cache,self.cond,self.x=self.visual.run()
        return im,state
    def prepare(self,obs,text,scene=None,allpaths=True):
        pair,_=self.encode(text)
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            im,state=self.load(obs,text,pair)
            check(self.x.shape==(1,7197) and torch.isfinite(self.x).all(),'invalid features')
            proof=dict(features=paths.describe(self.x),image=paths.describe(im),state=paths.describe(state),noise=paths.describe(self.z),paths={})
            check(proof['noise']['sha256']==self.noise,'noise reset')
            for u in range(21 if allpaths else 1):
                # Trace actual slot, physical ID and K/V identity at capture time.
                reads=[[],[]];orig=paths.elastic._block
                def audited(mot,index,slot,x,freqs,tmod,mask,keys,values,att,text_kv):
                    check(keys[slot] is self.cache[0][slot] and values[slot] is self.cache[1][slot] and paths.PHYS[slot]==index,'kv')
                    reads[int(len(reads[0])==len(slots(u)[0]))].append([slot,index])
                    return orig(mot,index,slot,x,freqs,tmod,mask,keys,values,att,text_kv)
                def body():
                    reads[0].clear();reads[1].clear()
                    return act(self.net,u,self.cache,self.cond,self.z)
                paths.elastic._block=audited
                try:self.graphs[u]=Graph(body)
                finally:paths.elastic._block=orig
                check(reads==[[[s,paths.PHYS[s]] for s in row] for row in slots(u)],'executed slots')
                v,z,v2,out=self.graphs[u].run()
                chunk,command=cmd(self.base,out)
                r=dict(reads=reads,output=paths.describe(out),command=paths.command(command))
                if u<2:
                    case=['P42','BS2-42'][u]
                    ref=paths.Audit(self.net,case)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        target=ref.run(lambda:paths.solve(self.net,case,self.s,self.z))
                    cmp={k:paths.describe(a) for k,a in zip(['velocity_0','update_0','velocity_1','update_1'],[v,z,v2,out])}
                    check(all(cmp[k]==paths.describe(ref.t[k]) for k in cmp),'R19A step mismatch')
                    _,c2=cmd(self.base,target)
                    check(r['command']==paths.command(c2),'R19A package mismatch')
                    if scene is not None:
                        a,b=(controls('gr1',c,scene) for c in (command,c2))
                        check(a.tobytes()==b.tobytes(),'controller')
                        r['controls']=paths.describe(a)
                    r['R19A']=cmp
                proof['paths'][str(u)]=r
            if self.router:
                d=self.router.details(self.x.cpu())
                proof['router']={k:v.tolist() for k,v in d.items()}
                route=int(d['route'].item())
                proof['deployed']=proof['paths'][str(route)]
            self.stream.synchronize()
            print('PASS',len(self.graphs),'paths',sig(proof),'peak MiB',torch.cuda.max_memory_reserved()//2**20,flush=True)
            return proof
    @torch.inference_mode()
    def dispatch(self,route,obs,text,*,timed=False):
        pair,token=self.pending.pair;del self.pending.pair
        with torch.cuda.stream(self.stream):
            im,state=self.load(obs,text,pair)
            meta={}
            if route in (-1,-2):
                x=self.x.cpu()
                d=self.router.details(x)
                if route==-2:meta['x']=x[0].tolist()
                if not timed:meta.update({k:v[0].tolist() for k,v in d.items()})
                route=int(d['u' if route==-2 else 'route'].item())
            v,z,v2,out=self.graphs[route].run()
            chunk,command=cmd(self.base,out)
            if not timed:
                meta.update(route=route,noise=self.noise,action=paths.command(command),chunk=paths.describe(chunk),image=paths.describe(im),state=paths.describe(state),t5_calls=1,remote_text=token,depths=list(map(len,slots(route))))
            return command,meta
    def predict(self,route,obs,text,*,timed=False):
        start=time.perf_counter()
        self.pending.pair=self.encode(text)
        ready=time.perf_counter()
        cmd_,info=self.server.predict(route,obs,text,timed=timed,session_id=str(threading.get_ident()),episode_id='R20')
        if not timed:info.update(seconds=time.perf_counter()-start,prepare_text_s=ready-start)
        return cmd_,info
if __name__=='__main__':
    import demo
    eng=Engine()
    obs,t=demo.obs(0)
    proof=eng.prepare(obs,t)
    for i in [0,1,20,0]:
        c,m=eng.predict(i,obs,t)
        check(m['action']==proof['paths'][str(i)]['command'],'replay')
    put('checks/demo_forward.json',proof,True)
