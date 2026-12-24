"""Run only inside an authorized, single-device worker. No routing or cross-request state."""
import hashlib,os,random,sys
from pathlib import Path
import numpy as np
import torch
from loopedwam.models.elastic import load_elastic,cache_text_kv,_block
from loopedwam.models.wan_video_dit import sinusoidal_embedding_1d
from loopedwam.data.text import TextCache,DEFAULT_PROMPT
from loopedwam.data.normalizer import load_normalizers
from adapter.eval_libero import format_views,to_libero_actions
from guard import read
from paths import need,expected
from journal import hashobj
from waves import fixed_noise,bit_hash
from traversal import forward
from p1_reference import load_p1,FM
from runner import permit

def setup(d):
    permit()
    need(os.environ['CUDA_VISIBLE_DEVICES']==d['uuid'] and d['index']>0 and torch.cuda.device_count()==1,'CUDA namespace')
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    need('GPU-'+str(prop.uuid)==d['uuid'],'physical CUDA mismatch')
    free,total=torch.cuda.mem_get_info()
    need(free>14*2**30,'GPU headroom')
    torch.cuda.set_per_process_memory_fraction(9216*2**20/total,0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    need(torch.are_deterministic_algorithms_enabled() and os.environ['PYTHONHASHSEED']=='42' and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8','determinism')
    return dict(uuid=d['uuid'],device=prop.name,compute=[prop.major,prop.minor],free_at_start=free,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        sdpa={k:getattr(torch.backends.cuda,k+'_sdp_enabled')() for k in ['math','flash','mem_efficient','cudnn'] if hasattr(torch.backends.cuda,k+'_sdp_enabled')},
        benchmark=torch.backends.cudnn.benchmark,deterministic=torch.are_deterministic_algorithms_enabled(),torch=torch.__version__)

def th(x):
    y=x.detach().contiguous()
    need(torch.isfinite(y).all().item(),'nonfinite intermediate')
    return hashlib.sha256(str((str(y.dtype),list(y.shape))).encode()+y.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def same(label,a,b,proof):
    h=th(a);g=th(b)
    err=(a.float()-b.float()).abs().max().item()
    proof[label]=[h,g,err]
    need(h==g and err==0.,('first divergence',label,h,g,err))
def pad(i):
    return {'placeholder':True}
class Policy:
    def __init__(self,spec,manifest):
        self.x=spec;self.shared=manifest['shared_condition']
        self.ev=spec['vision']=='E';self.ea=spec['action']=='E'
        files=read('plans/assets.json' if Path('plans/assets.json').exists() else 'plans/assets.common.json')['files']
        p=lambda k:Path(files[k]['resolved'])
        self.e,raw=load_elastic(p('E'),p('VAE'),device='cpu')
        del raw
        parent=self.e.parent
        self.p=None
        if not (self.ev and self.ea):
            self.p=load_p1(torch.load(p('P'),weights_only=True,mmap=True,map_location='cpu'))
        self.v=parent.video_expert if self.ev else self.p.video
        self.a=self.e.student_action if self.ea else self.p.action
        self.cond=self.e.step_condition if self.ea else self.p.step_condition
        self.proprio=parent.proprio_encoder if manifest['proprio']=='E' else self.p.proprio_encoder
        self.vae=parent.vae
        self.vision=self.v.blocks;self.action=self.a.blocks
        self.ab={id(b):i for i,b in enumerate(self.action)}
        need(len(self.vision)==(12 if self.ev else 30) and len(self.ab)==(12 if self.ea else 30),'physical layers')
        need(self.v.num_heads==self.a.num_heads and self.v.attn_head_dim==self.a.attn_head_dim,'KV layout')
        for m in (self.v,self.a,self.cond,self.proprio,self.vae):
            m.eval().requires_grad_(False).to('cuda:0')
            need(all(q.dtype==torch.float32 and not q.requires_grad for q in m.parameters()),'FP32 frozen parameters')
        if self.p is not None and manifest['proprio']=='E':
            self.p.proprio_encoder.to('cuda:0')
        self.text=TextCache(Path('/home/jmguo/code/LooSkip/data/prepared/libero/text'))
        self.pad_prompt=read('/home/jmguo/code/LooSkip/data/prepared/libero/prompts.json')[-1]
        norms=load_normalizers(p('stats'),'min/max')
        for norm in norms.values():norm.scale=norm.scale.cuda();norm.offset=norm.offset.cuda()
        self.norm=norms
        self.schedule=parent.infer_action_scheduler if self.ea else FM
        self.prepare_trace=hashobj(expected(self.x))
    def tensors(self,obs):
        images=[];states=[];ctx=[];mask=[]
        for o in obs:
            if o.get('placeholder'):
                image=torch.zeros((3,224,448));s=np.zeros(8,np.float32);prompt=self.pad_prompt
            else:
                ims=o['images'];image=format_views((ims['agentview'],ims['wrist']))
                s=o['states'];prompt=DEFAULT_PROMPT.format(task=o['task_description'])
            c,m=self.text(prompt)
            images.append(image);states.append(s);ctx.append(c);mask.append(m)
        return (torch.stack(images).cuda().float(),torch.as_tensor(np.stack(states)).cuda().float(),
            torch.stack(ctx).cuda().float(),torch.stack(mask).cuda())
    def grid(self,n):
        self.times,self.deltas=self.schedule.build_inference_schedule(n,self.z.device,self.z.dtype,shift_override=1.)
        return self.times,self.deltas,[1/n]*n
    def inputs(self,obs):
        images,state,ctx,mask=obs
        lat=self.vae.model.encode(images.unsqueeze(2),self.vae.scale).float()
        self.vae.model.clear_cache()
        self.shapes['vision']=lat.shape[0]
        self.pro=self.norm['state'].forward(state)
        p=self.proprio(self.pro[:,None]).to(ctx.dtype)
        c=torch.cat((ctx,p),1)
        cm=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
        v=self.v.prepare(x=lat,timestep=lat.new_zeros(len(lat)),context=c,context_mask=cm,action=None,fuse_vae_embedding_in_latents=True)
        n=v[0].shape[1]
        need(n==v[9]==392,'image tokens')
        att=self.e.parent._build_mot_attention_mask(n,32,v[9],lat.device)
        if self.debug:
            self.latents=lat;self.clean_ctx=c;self.cmask=cm;self.before=v[0]
        return v[0],dict(video=(v[5],v[2],v[3],v[4],att[:n,:n]),text=c,cm=cm,am=att[n:])
    def visual_call(self,b,h,c):
        rot,tmod,ctx,cm,vm=c['video']
        if self.ev:
            mot=self.e.parent.mot
            io=mot._build_expert_attention_io(self.v,b,h,rot,tmod)
            x=mot._post(b,io,mot._mixed_attention(*io[:3],vm),ctx,cm);k,v=io[1:3]
        else:x,k,v=self.p._vision(b,h,rot,tmod,ctx,cm,vm)
        if self.debug:
            self.kv.append((k,v))
            l=len(self.kv)
            if l==3 or (l>3 and (l-3)%6==0):
                prev=self.before.float().flatten(1);cur=x.float().flatten(1)
                self.diag.append(dict(end=l,norm=cur.norm(dim=1).tolist(),update=(cur-prev).norm(dim=1).tolist(),
                         cosine=torch.nn.functional.cosine_similarity(cur,prev,dim=1).tolist()))
                self.before=x
        return x,k,v
    def action_input(self,z,c,t,d):
        a=self.a
        if 'textkv' not in c:
            emb=a.text_embedding(c['text'])
            c['em']=emb;c['textkv']=cache_text_kv(a,emb)
            c['mask']=c['cm'][:,None,:].expand(-1,32,-1)
        t=t.expand(len(z))
        emb=a.time_embedding(sinusoidal_embedding_1d(a.freq_dim,t))
        c['tmod']=a.time_projection(emb).unflatten(1,(6,a.hidden_dim))+self.cond(t.new_full(t.shape,d))
        c['rot']=a.get_freqs(z.shape[1])
        h=a.action_encoder(z)
        self.shapes['action'].append(len(h))
        if self.debug:self.context=c
        return h
    def action_call(self,b,h,c,k,v):
        i=self.ab[id(b)]
        need(k.shape==v.shape and k.shape[:2]==(len(h),392),'KV interface')
        if self.ea:
            return _block(self.e.student,i,0,h,c['rot'],c['tmod'],c['mask'],[k],[v],c['am'],c['textkv'])
        return self.p._action(b,h,c['rot'],c['tmod'],(k,v),c['am'],c['textkv'][i],c['mask'].unsqueeze(1))
    def euler(self,z,h,t,dt,d):
        v=self.a.post(h)
        updated=z+v*dt
        if self.debug:self.history.append((z,t,dt,d,v,updated))
        return updated
    @torch.inference_mode()
    def __call__(self,obs,debug=False):
        self.debug=debug;self.shapes={'action':[]};self.kv=[];self.history=[];self.diag=[]
        self.z=fixed_noise(len(obs),'cuda:0',torch.float32,self.x['noise_seed'])
        args=self.tensors(obs)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out,self.trace=forward(self.x,self,args,self.z)
        raw=self.norm['action'].backward(out).cpu().numpy()
        need(raw.shape==(len(obs),32,7) and np.isfinite(raw).all(),'invalid action')
        cmds=np.stack([to_libero_actions(r) for r in raw])
        if debug:self.args=args;self.out=out
        return raw,cmds,self.shapes,self.prepare_trace
