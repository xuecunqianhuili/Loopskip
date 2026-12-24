"""R11 H8 adapter. Only the four named observation tensors become X."""
from base12 import *
import numpy as np, pyarrow.parquet as pq, torch
import paths11, inference
from adapter.eval_libero import to_libero_actions
from resources12 import check
SLOTS={'S':list(range(30)),'A':[0,1,2,*range(15,30)],'B':[0,1,2,15,16,17,18,19,20,22,24,26,27,28,29]}
SCHEDULE=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
def same(x,y):
    if torch.is_tensor(x):
        assert x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().view(torch.uint8),y.to(x.device).contiguous().view(torch.uint8))
    else:
        assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def noise(seeds,audit=False):
    def draw(seed):return torch.randn((1,8,7),generator=torch.Generator(device='cpu').manual_seed(int(seed)),dtype=torch.float32)
    if audit:return draw(42).repeat(4,1,1)
    return torch.cat([draw(s) if s>=0 else torch.zeros(1,8,7,dtype=torch.float32) for s in seeds])
def hashes(z):return np.array([sha(b.tobytes()) for b in z.cpu().numpy()],dtype='S64')
def errors(u,physical,cmd,gt):
    e6=np.abs(u[:,:,:6]-gt['u'][:,:,:6]).mean((1,2))
    eg=(cmd!=gt['cmd']).mean(1,dtype=np.float32)
    mae=np.abs(physical[:,:,:6]-gt['physical'][:,:,:6]).mean(1)
    return dict(E6=e6,Eg=eg,E=e6+np.float32(.1)*eg,mae=mae,translation=mae[:,:3].mean(1),rotation=mae[:,3:].mean(1))
def advantage(fast,slow):
    return {('y' if k=='E' else 'delta_'+k):fast[k]-slow[k] for k in ['E6','Eg','E','mae','translation','rotation']}
def backend():
    c=torch.backends.cuda
    return dict(flash=c.flash_sdp_enabled(),mem_efficient=c.mem_efficient_sdp_enabled(),math=c.math_sdp_enabled(),
             matmul_tf32=c.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'))
def make_policy(spec,i):
    check(i,True)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(6600/81920)
    assert digest(paths11.__file__)==spec['entry']['src/paths11.py'] and digest(inference.__file__)==spec['entry']['src/inference.py']
    assert os.getenv('WAM_EVAL_GRAPHS')=='0' and backend()==spec['backend']
    assert str(torch.__version__)==spec['torch']
    meta=os.stat(spec['path'])
    assert [meta.st_size,meta.st_mtime_ns]==spec['stat']
    p=paths11.Resident(spec['model'],Path(spec['path']),h=8,e=8,n=5,noise_seed=42,route='S')
    assert all(a.dtype==torch.float32 and not a.requires_grad for a in p.net.parameters())
    assert not p.net.training and not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert [a[1] for a in p.net.student.virtual_schedule()]==[a[1] for a in p.net.parent.mot.virtual_schedule()]==SCHEDULE
    for r,slots in SLOTS.items():
        assert paths11.PLANS[r]['slots']==slots
        assert spec['paths'][r]==dict(**paths11.PLANS[r],action_blocks=len(slots)*paths11.PLANS[r]['N'])
    check(i)
    return p
class Input:
    def __init__(self):
        self.ob=unpack(OUT/'plans/observation.npz')
        self.prompts=read(DATA/'prompts.json')
        self.batches=unpack(OUT/'plans/batches.npz')
        self.maps={}
        self.keys=self.ob['key']
        wk=pq.read_table(OUT/'plans/windows.parquet',columns=['window_key'])['window_key'].to_pylist()
        self.seeds=np.array([seed_for(k) for k in wk],np.int64)
        assert len(set(self.seeds))==len(wk)
    def image(self,row,v):
        name=self.ob[f'video{v}'][row]
        if name not in self.maps:
            path=OUT/'cache/views'/f'{name}.f32'
            self.maps[name]=np.memmap(path,mode='r',dtype='<f4').reshape(-1,3,224,224)
        return self.maps[name][self.ob[f'view_row{v}'][row]]
    def args(self,p,rows,audit=False,native=False):
        assert len(rows)==4
        pics=np.zeros((4,3,224,448),dtype=np.float32)
        states=np.zeros((4,8),dtype=np.float32)
        prompts=[p.pad_prompt]*4
        seeds=np.full(4,-1,np.int64)
        for slot,row in enumerate(rows):
            if row<0:continue
            for v in range(2):pics[slot,:,:,v*224:(v+1)*224]=self.image(row,v)
            states[slot]=self.ob['state'][row]
            prompts[slot]=self.prompts[self.ob['prompt'][row]]
            seeds[slot]=self.seeds[row]
        images=torch.from_numpy(pics);state=torch.from_numpy(states)
        if native:
            assert audit
            return p.inputs(images,state,prompts)
        ctx,mask=zip(*(p.text(prompt) for prompt in prompts))
        z=noise(seeds,audit)
        return (images.to(p.device),state.to(p.device),torch.stack(ctx).to(p.device,torch.float32),torch.stack(mask).to(p.device),z.to(p.device))
def pool(p,args,frame):
    f=frame.features
    v4=f['video_loop_4'].float();v3=f['video_loop_3'].float()
    assert v4.shape==v3.shape==(4,392,1536)
    ctx,mask=args[2:4]
    assert ctx.shape==(4,128,4096) and mask.shape==(4,128) and mask.dtype==torch.bool
    assert f['text'] is ctx and f['text_mask'] is mask
    return dict(V4=v4.mean(1),V4_minus_V3=(v4-v3).mean(1),
                text=(ctx.float()*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),state=p.state.forward(args[1]).float())
class Reads:
    def __init__(self,x):self.x=x;self.used=[]
    def __getitem__(self,i):self.used.append(i);return self.x[i]
@torch.inference_mode()
def act(p,frame,route,original,trace=None):
    """Native Euler update. The only added result is u just before backward()."""
    z=frame.z.clone()
    init=hashes(z)
    same(init,original)
    plan=paths11.PLANS[route];n=plan['N']
    calls=[]
    keys,values=Reads(frame.cache[0]),Reads(frame.cache[1])
    c=(keys,values,frame.cache[2])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        times,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(n,z.device,z.dtype,shift_override=1.)
        for j in range(n):
            time_j=times[j].expand(len(z))
            v=paths11.velocity(p.net,z,(times[j]/1000).expand(len(z)),frame.cond,c,slots=plan['slots'],d=plan['d'],native_timestep=time_j,trace=calls)
            z=z+v*dt[j]
            if trace is not None:trace.update({f'v{j}':v,f'z{j}':z})
    actual=SLOTS[route]*n
    assert calls==[(s,SCHEDULE[s]) for s in actual] and keys.used==values.used==actual
    physical=p.action.backward(z)
    assert z.dtype==physical.dtype==torch.float32
    cmd=torch.sign(1-2*physical[:,:,6])
    if trace is not None:
        assert times.tolist()==([1000.,800.,600.,400.,200.] if n==5 else [1000.,500.])
        command=physical.clone();command[:,:,6]=cmd
        trace.update(physical=physical,command=command)
    return dict(u=z.cpu().numpy(),physical=physical.cpu().numpy(),cmd=cmd.cpu().numpy().astype('i1'),initial=init)
class Runner:
    def __init__(self,p,inputs):
        self.p=p;self.obs=inputs
        self.gt=unpack(OUT/'plans/ground_truth.npz')
    @torch.inference_mode()
    def batch(self,rows,routes,audit=False,details=False,features=True,additional=False):
        tic=time.perf_counter()
        p=self.p
        idx=rows[rows>=0]
        select=rows>=0
        assert len(idx)>0 and len(idx)==len(set(idx))
        args=self.obs.args(p,rows,audit)
        gt={k:a[idx] for k,a in self.gt.items()}
        torch.cuda.synchronize()
        ready=time.perf_counter()
        frame=p.prefill(args,features=features)
        x=pool(p,args,frame) if features else {}
        x={k:v.cpu().numpy()[select] for k,v in x.items()}
        torch.cuda.synchronize()
        last=time.perf_counter()
        timing=dict(input_s=ready-tic,visual_s=last-ready)
        tensors=dict(key=self.obs.keys[idx],seeds=np.full(len(idx),42,np.int64) if audit else self.obs.seeds[idx])
        parts=dict(features=x,predictions={},labels={},audit_predictions={},audit_labels={},meta=tensors)
        def branches(base,is_audit=False):
            pred=parts['audit_predictions' if is_audit else 'predictions']
            labels=parts['audit_labels' if is_audit else 'labels']
            times={}
            initial=hashes(base.z)
            for r in routes:
                tr={} if details else None
                t0=time.perf_counter()
                out=act(p,base,r,initial,tr)
                times[r]=time.perf_counter()-t0
                a={k:v[select] for k,v in out.items()}
                a.update(errors(a['u'],a['physical'],a['cmd'],gt))
                pred[r]=a
                if details:parts.setdefault('audit_trace' if is_audit else 'trace',{})[r]=tr
            for r in routes:
                if r!='S':labels[r]=advantage(pred[r],pred['S'])
            same(initial,hashes(base.z))
            timing.update({('audit_' if is_audit else '')+r+'_s':v for r,v in times.items()})
        branches(frame)
        timing['main_s']=time.perf_counter()-tic
        if additional:
            assert not audit
            second=noise(None,True).to(p.device)
            branches(frame._replace(z=second),True)
        timing['request_s']=time.perf_counter()-tic
        parts['timing']=timing
        return parts
