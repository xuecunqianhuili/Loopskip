"""Real j32 paths on prepared demonstrations. The G6 reference is training-only."""
from pathlib import Path
import json,os,time,sys,hashlib
import numpy as np
import torch
from loopskip.wam import batched
from loopskip.wam.model import ACTION_GEAR_SLOTS
from loopskip.wam.stage2 import compute_window_contacts
from loopskip.wam.observations import observation_cache
from loopedwam.data.windows import Windows
from precheck import student
R=Path(__file__).resolve().parent
OUT=R/'training'
D=Path("data/prepared/libero")
F=Path(os.environ['FIVE'])
CHUNK=32
def save(x,path):
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(x,temp);temp.replace(path)

def plan():
    w=Windows(D)
    manifest=json.loads((F/'outputs/router/labels_manifest.json').read_text())
    assert manifest['backbone_identity']=='15bd96a62c456c2cf3507b6d8d8978d2'
    valid=set(manifest['validation_episodes'])
    train=set(range(len(w.episode_starts)))-valid
    assert len(train)==1560 and len(valid)==152
    rows=[]
    for split,eps in [('train',train),('valid',valid)]:
        assert len(np.unique(w.prompt_id[w.episode_starts[list(eps)]]))==40
        anchors=[idx for ep in sorted(eps) for idx in range(int(w.episode_starts[ep]),int(w.episode_starts[ep]+w.episode_lengths[ep]),10)]
        assert len(anchors)==(26006 if split=='train' else 2517)
        rows.extend(anchors)
    assert len(rows)==len(set(rows))
    assert sorted(rows)==np.where((np.arange(len(w))-w.ep_start)%10==0)[0].tolist()
    spec=dict(train_episodes=sorted(train),valid_episodes=sorted(valid),anchors=rows,seed=42,batch=CHUNK,
              train_windows=26006,valid_windows=2517,origin=str(F/'outputs/router/labels_manifest.json'))
    p=OUT/'split.json'
    if p.exists():assert json.loads(p.read_text())==spec
    else:p.write_text(json.dumps(spec))
    print('windows',len(rows),'data',len(w),'episodes',len(train),len(valid))
    d=json.loads((R.parent/'FullEval/plans/j32.json').read_text())
    for name,key in [('checkpoint','student_sha256'),('router','router_sha256')]:
        with open(d[name],'rb') as f:
            h=hashlib.sha256()
            for chunk in iter(lambda:f.read(8388608),b''):h.update(chunk)
        assert h.hexdigest()==d[key], name
        print(name,h.hexdigest())

class Capture:
    def __init__(self, mode, n):
        self.mode=mode
        self.orig=torch.zeros((n,10,512),device='cuda')
        self.ref=torch.zeros_like(self.orig)
        self.at=torch.zeros((n,10,7),device='cuda')
        self.got=[]
    def __call__(self,ids,gear,h):
        assert h.shape[1:]==(32,512) and ACTION_GEAR_SLOTS[gear][-1]==29
        self.got.extend(ids)
        self.orig[ids]=h[:,:10].float()
        return h
    def reference(self,model,x,tmod,cond,cache,gears,z,vel,delta):
        assert sorted(self.got)==list(range(len(z))) and delta.item()==-.5
        self.z=z.clone()
        self.aj=(z+delta*vel)[:,:10].clone()
        valid=[i for i,g in enumerate(gears) if g!=6 and self.mode=='full30']
        self.active=torch.zeros(len(z),dtype=torch.bool,device='cuda')
        if not valid:return
        self.active[valid]=True
        ix=torch.tensor(valid,device=x.device)
        keys,vals,attn=cache
        _,mask,text=cond
        if len(valid)!=len(z):
            select=lambda t:t.index_select(0,ix)
            cache=([None]+[select(k) for k in keys[1:]], [None]+[select(v) for v in vals[1:]],attn)
            cond=(None, select(mask),[(select(k),select(v)) for k,v in text])
            x,tmod=select(x),select(tmod)
        def reference_hook(h):
            self.ref[valid]=h[:,:10].float()
            return h
        velocity=model.forward_gear_tail(x,tmod,cond,cache,gear=6,token_hook=reference_hook)
        self.at[valid]=(z[valid]+delta*velocity)[:,:10]

@torch.inference_mode()
def extract(rank,workers):
    start=time.time()
    torch.cuda.set_device(0)
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==os.environ['CUDA_VISIBLE_DEVICES']
    p=student(32)
    assert p.payload['step']==4340 and p.identity=='15bd96a62c456c2cf3507b6d8d8978d2'
    assert p.fixed_noise and p.seed==42 and p.steps==2 and p.epsilon==(.08,.16)
    assert type(p.model.student_action.head)==torch.nn.Linear
    assert (p.model.student_action.head.in_features,p.model.student_action.head.out_features)==(512,7)
    assert not any(x.requires_grad for x in p.model.parameters())
    p.router.eval().requires_grad_(False);p.video_gate.eval().requires_grad_(False)
    if rank==0:save({k:v.cpu() for k,v in p.model.student_action.head.state_dict().items()},OUT/'frozen_head.pt')
    w=Windows(D)
    assert sorted(w.actions[:,-1].unique().tolist())==[0.,1.]
    assert (float(w.normalizer['action'].scale[-1]),float(w.normalizer['action'].offset[-1]))==(2.,-1.)
    c=observation_cache(dict(latents=D/'observations',first_frame_only=True),w)
    assert c.complete()
    z0=torch.randn((1,32,7),generator=torch.Generator(device='cpu').manual_seed(42),dtype=torch.float32).cuda()
    spec=json.loads((OUT/'split.json').read_text())
    rows=spec['anchors']
    count=0
    for n in range(rank,(len(rows)+CHUNK-1)//CHUNK,workers):
        path=OUT/'features'/f'{n:05d}.pt'
        ids=rows[n*CHUNK:(n+1)*CHUNK]
        if path.exists():
            assert torch.load(path,weights_only=True)['idx'].tolist()==ids
            continue
        data=w.batch(ids)
        delta=compute_window_contacts(w,ids).cuda()
        states=data['proprio'].cuda()
        sample=dict(first_frame_latents=c.read(ids,frames=1).cuda(),proprio=states[:,None],
                    context=data['context'].float().cuda(),context_mask=data['context_mask'].cuda())
        result=dict(idx=torch.tensor(ids),target=data['action'][:,:10].contiguous(),valid=~data['action_is_pad'][:,:10],
                    full=torch.empty(len(ids),dtype=torch.bool),paths=torch.empty((len(ids),2),dtype=torch.long))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            modes,gated=batched.video_modes(p,sample['first_frame_latents'],states,delta)
            assert gated
            for mode,sel in batched.groups(modes):
                group=sample if len(sel)==len(ids) else {k:v[sel] for k,v in sample.items()}
                capture=Capture(mode,len(sel))
                out,hist,*_=batched.denoise(p,group,delta[sel],z0.expand(len(sel),-1,-1).contiguous(),mode,capture)
                assert torch.equal(out[:,:10],capture.aj)
                result['paths'][sel]=torch.tensor(hist)
                result['full'][sel]=mode=='full30'
                for field in ('orig','ref','z','aj','at','active'):
                    tensor=getattr(capture,field).cpu()
                    if field not in result:result[field]=tensor.new_empty((len(ids),*tensor.shape[1:]))
                    result[field][sel]=tensor
        assert torch.equal(result['active'],result['full']&(result['paths'][:,1]!=6))
        assert all(v.isfinite().all() for v in result.values())
        save(result,path)
        count+=len(ids)
        if n//workers%25==0:
            print(dict(rank=rank,n=n,rows=count,elapsed=round(time.time()-start,2),h_rms=result['orig'].square().mean().sqrt().item(),
                       peak=round(torch.cuda.max_memory_allocated()/2**20)))
    print('extract finished',rank,count,time.time()-start)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    else:extract(int(sys.argv[1]),int(sys.argv[2]))
