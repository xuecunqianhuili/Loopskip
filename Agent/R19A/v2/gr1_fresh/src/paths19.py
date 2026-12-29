"""Four E routes, one native visual prefill and two native Euler updates per request."""
from base19 import *
from loopedwam.models import elastic
from loopedwam.data.normalizer import load_normalizers
import torch, inspect, sys, numpy as np
from loopedwam.models.loop_mot import LoopMoT
PHYS=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
ALL=list(range(30))
LATE=ALL[:3]+ALL[15:]
LAST=ALL[:3]+ALL[21:]
SLOTS={'F60':[ALL,ALL],'U36':[LATE,LATE],'P42':[LAST,ALL],
       'BS2-42':[ALL[:6]+ALL[21:],ALL[:3]+ALL[6:]]}
SCHEDULE={'F60':(4,4),'U36':(2,2),'P42':(1,4),'BS2-42':(1,4)}
# This table is independent of SLOTS and of the model's virtual schedule.
ORACLE=(
 ((0,0),(1,1),(2,2),(3,3),(4,4),(5,5),
  (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11)),
 ((0,0),(1,1),(2,2),(6,6),(7,7),(8,8),
  (9,3),(10,4),(11,5),(12,6),(13,7),(14,8),
  (15,3),(16,4),(17,5),(18,6),(19,7),(20,8),
  (21,3),(22,4),(23,5),(24,6),(25,7),(26,8),(27,9),(28,10),(29,11)))
def spec(c):
    rows=SLOTS[c]
    counts=[sum(PHYS[i]==p for row in rows for i in row) for p in range(3,9)]
    check(counts==[{'F60':8,'U36':4,'P42':5,'BS2-42':5}[c]]*6,c)
    check(all(row==sorted(set(row)) and row[:3]==[0,1,2] and row[-3:]==[27,28,29] for row in rows),c)
    return dict(path='E-'+c,H=32,Kv=4,N=2,d=0.5,depths=list(map(len,rows)),visual_slots=rows,physical=[[PHYS[i] for i in row] for row in rows],core_calls=counts)
def verify_net(net,d):
    for mot in (net.student,net.parent.mot):
        check([x[1] for x in mot.virtual_schedule()]==PHYS,'physical schedule')
    check(elastic.ACTION_HORIZON==32 and net.parent.action_dim=={'libero':7,'robotwin':14,'robocasa_gr1':29}[d],d)
    check(all(not p.requires_grad for p in net.parameters()) and not any('lora' in k.lower() or 'router' in k.lower() for k in net.state_dict()),'unexpected weights')
def describe(x):
    a=torch.as_tensor(x).detach().cpu().contiguous()
    check(bool(torch.isfinite(a).all()),'nonfinite')
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
def command(x):
    return {k:describe(v) for k,v in x.items()} if isinstance(x,dict) else describe(x)

class Traversal:
    rollout=elastic.LoopedWAME.rollout
    def __init__(self,net,c):
        self.net,self.c,self.step=net,c,0
    def __getattr__(self,k):return getattr(self.net,k)
    def velocity(self,z,tau,conditioning,cache,*,loops,d,native_timestep):
        check(d==0.5 and loops==SCHEDULE[self.c][self.step],'solver')
        row=SLOTS[self.c][self.step];self.step+=1
        expert=self.net.student_action
        mot=self.net.student
        t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native_timestep))
        tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
        tmod=tmod+self.net.step_condition(tau.new_full(tau.shape,d))
        h=expert.action_encoder(z)
        freqs=expert.get_freqs(z.shape[1])
        sched=mot.virtual_schedule()
        for slot in row:
            h=elastic._block(mot,sched[slot][1],slot,h,freqs,tmod,conditioning[1],*cache,conditioning[2])
        return expert.post(h)

class Explicit(Traversal):
    def velocity(self,z,tau,conditioning,cache,*,loops,d,native_timestep):
        check(self.c=='BS2-42' and d==.5,'oracle')
        mot=self.net.student
        a=mot.mixtures['action']
        te=a.time_embedding(elastic.sinusoidal_embedding_1d(a.freq_dim,native_timestep))
        tmod=a.time_projection(te).reshape(len(z),6,a.hidden_dim)+self.net.step_condition(torch.full_like(tau,.5))
        h=a.action_encoder(z)
        rot=a.get_freqs(32)
        for slot,idx in ORACLE[self.step]:
            h=elastic._block(mot,idx,slot,h,rot,tmod,conditioning[1],cache[0],cache[1],cache[2],conditioning[2])
        self.step+=1
        return a.post(h)

def solve(net,c,sample,noise,mode='deployed'):
    check(noise.shape==(len(noise),32,net.parent.action_dim) and noise.dtype==torch.float32,'native noise')
    # The partial route uses schedule values only as step identifiers. Its blocks
    # are entirely specified by the uncompressed original indices above.
    if mode=='explicit':
        runner=Explicit(net,c) if c=='BS2-42' else net
    elif mode=='traversal' or c=='BS2-42':runner=Traversal(net,c)
    else:runner=net
    return runner.rollout(sample,SCHEDULE[c],noise)

def code(fn):return inspect.unwrap(fn).__code__
class Audit:
    """No hooks on model state. Hold references only until the gate has compared them."""
    def __init__(self,net,c):
        self.net=net;self.c=c
        self.vis=[];self.reads=[[],[]];self.t={};self.step=0;self.prefills=0
        self.events={code(LoopMoT._build_expert_attention_io):self.visual,code(LoopMoT.prefill_video_cache_tensor):self.prefill,
          code(elastic._block):self.block,code(elastic.LoopedWAME.rollout):self.rollout,
          **{code(k.velocity):self.velocity for k in (Traversal,Explicit,elastic.LoopedWAME)}}
    def visual(self,f,out):
        if f['expert'] is self.net.parent.video_expert:
            check(f['block'] is f['expert'].blocks[PHYS[len(self.vis)]],'visual physical ID')
            self.vis.append((out[1],out[2]))
    def prefill(self,f,out):
        self.prefills+=1
        check(len(self.vis)==len(out[0])==len(out[1])==30,'video length')
        for i,(k,v) in enumerate(self.vis):
            check(k is out[0][i] and v is out[1][i],'video K/V')
            self.t[f'K{i}']=k;self.t[f'V{i}']=v
    def block(self,f,out):
        i,j=f['slot'],f['index']
        check(f['keys'][i] is self.vis[i][0] and f['values'][i] is self.vis[i][1],'cache binding')
        check(j==PHYS[i] and f['block'] is self.net.student_action.blocks[j] and f['k'] is f['text_kv'][j][0] and f['v'] is f['text_kv'][j][1],'block binding')
        row=self.reads[self.step]
        self.t[f'block_{self.step}_{i}']=out
        row.append([i,j])
    def velocity(self,f,out):
        i=self.step
        check(f['d']==.5 and f['loops']==SCHEDULE[self.c][i],self.c)
        self.t['noise' if i==0 else 'update_0']=f['z']
        self.t[f'velocity_{i}']=out;self.t[f'tmod_{i}']=f['tmod']
        self.step+=1
    def rollout(self,f,out):
        self.t.update(update_1=out,times=f['times'],deltas=f['deltas'],latents=f['sample']['first_frame_latents'],context=f['context'])
    def observe(self,frame,event,value):
        if event=='return' and value is not None:
            cb=self.events.get(frame.f_code)
            if cb:cb(frame.f_locals,value)
    def run(self,fn):
        old=sys.getprofile()
        try:
            sys.setprofile(self.observe)
            out=fn()
        finally:sys.setprofile(old);self.events.clear()
        check(self.step==2 and self.prefills==1 and self.reads==[[[s,PHYS[s]] for s in row] for row in SLOTS[self.c]],'real trace')
        return out
    def freeze(self):
        result=dict(real_reads=self.reads,visual_physical=PHYS,prefills=self.prefills,
                    tensors={k:describe(v) for k,v in self.t.items()},schedule={k:self.t[k].tolist() for k in ('times','deltas')})
        check(result['schedule']['deltas']==[-.5,-.5],'native Euler grid')
        self.vis.clear();self.t.clear()
        return result

class LiberoE:
    def __init__(self,device='cuda:0'):
        self.device=torch.device(device)
        w=model('libero');vae=ROOT/'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'
        check(sha(w['checkpoint'])==w['checkpoint_sha256'] and sha(w['stats'])==w['stats_sha256'] and sha(vae)==read(A/'signatures/weights.json')['vae_sha256'],'weight signature')
        net,payload=elastic.load_elastic(w['checkpoint'],vae,device='cpu')
        check(payload['format_version']==elastic.ELASTIC_FORMATS['libero'],'format')
        del payload
        self.net=net.eval().requires_grad_(False).to(self.device)
        verify_net(net,'libero')
        check(all(p.dtype==torch.float32 for p in net.parameters()),'E storage')
        self.norm=load_normalizers(w['stats'],'min/max')
        for n in self.norm.values():n.offset=n.offset.to(self.device);n.scale=n.scale.to(self.device)
    @torch.inference_mode()
    def plan(self,case,args,mode='deployed',mark=None):
        im,state,ctx,mask,z=[x.to(self.device) for x in args]
        check(len(z) in (1,4) and im.shape==(len(z),3,224,448) and state.shape==(len(z),8) and z.shape==(len(z),32,7),'batch')
        if mark:mark('input')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            lat=self.net.parent.encode_image(im)
            sample=dict(first_frame_latents=lat,context=ctx,context_mask=mask,proprio=self.norm['state'].forward(state)[:,None])
            if mark:mark('vae')
            if mark:out=profile_solve(self.net,case,sample,z,mark)
            else:out=solve(self.net,case,sample,z,mode)
        return self.norm['action'].backward(out).cpu()

def profile_solve(net,c,sample,z,mark):
    ctx,cm,k,v,att=net.prefill(sample)
    condition=net.conditioning(net.student_action,ctx,cm)
    mark('vision_condition')
    times,deltas=net.parent.infer_action_scheduler.build_inference_schedule(2,z.device,z.dtype,shift_override=1.)
    mark('schedule')
    runner=Traversal(net,c) if c=='BS2-42' else net
    for i,loops in enumerate(SCHEDULE[c]):
        vel=runner.velocity(z,(times[i]/1000).expand(len(z)),condition,(k,v,att),loops=loops,d=.5,native_timestep=times[i].expand(len(z)))
        mark('action_'+str(i))
        z=z+vel*deltas[i]
        mark('solver_'+str(i))
    return z
