"""Data-parallel FP32 sum reduction at an update boundary. Never scale an activation gradient in BF16 by lambda."""
from storage13 import *
from frames13 import materialize,prepare_cpu,normalizers,vision,raw_cache,vae,windows,packet_positions,gate_batches,spec,calib_ids,key
import model13b as policy
import torch.distributed as dist
import math,random,statistics,gc
from concurrent.futures import ThreadPoolExecutor

def rates(step):
    assert 1<=step<=END
    if step>6510:return [5e-6,3e-5]
    scale=step/200 if step<=200 else .1+.45*(1+math.cos(math.pi*(step-200)/6310))
    return [5e-5*scale,3e-4*scale]
def vec(tensors):
    return torch.cat([p.contiguous().view(-1) for p in tensors])
def stackgrad(loss,params):
    grads=torch.autograd.grad(loss,params,allow_unused=False)
    return vec(grads).detach()
def rng():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),np=np.random.get_state(),python=random.getstate())
def restore_rng(q):
    torch.set_rng_state(q['torch']);torch.cuda.set_rng_state(q['cuda']);np.random.set_state(q['np']);random.setstate(q['python'])
def global_sum(x):
    if dist.is_initialized():dist.all_reduce(x,dist.ReduceOp.SUM)
    return x
def gather(x):
    if not dist.is_initialized():return [x]
    out=[None]*dist.get_world_size();dist.all_gather_object(out,x);return out
def barrier():
    if dist.is_initialized():dist.barrier()
def topology():
    return int(os.environ.get('RANK',0)),int(os.environ.get('WORLD_SIZE',1))
def interrupted():
    return (R/'release').exists() or (R/'stop').exists()
def broadcast_flag():
    x=torch.tensor(int(interrupted()),device='cuda')
    return global_sum(x).item()>0
def group_errors(pred,truth,pad):
    pred=normalizers()['action'].backward(pred)
    groups=([('left_arm',6),('left_gripper',1),('right_arm',6),('right_gripper',1)] if TWIN
           else [('left_arm',7),('right_arm',7),('left_hand',6),('right_hand',6),('waist',3)])
    total=[];start=0
    for name,width in groups:
        diff=pred[:,:,start:start+width]-truth[:,:,start:start+width]
        total.append((diff.abs().mean(-1)*(~pad)).sum())
        start+=width
    assert start==DIM
    return [k for k,v in groups],torch.stack(total+[(~pad).sum()])
class Runtime:
    def __init__(self,micro,recompute,model=True):
        self.dev=configure()
        self.rank,self.world=topology()
        self.micro=micro;self.recompute=recompute
        if self.world>1:
            dist.init_process_group('nccl',device_id=self.dev,timeout=datetime.timedelta(minutes=60))
        assert self.world in (1,2,4,8) and GB%(self.world*micro)==0
        self.slice=slice(self.rank*(GB//self.world),(self.rank+1)*(GB//self.world))
        self.io=ThreadPoolExecutor(max_workers=1)
        self.jobs={}
        if model:
            net=self.net=policy.build(BENCH,self.dev).train()
            self.lora=net.lora_params();self.head=net.head_params()
            self.leaves=self.lora+self.head
            self.sizes=[p.numel() for p in self.leaves];self.nl=sum(self.sizes[:48])
            require(len(self.leaves)==len(set(map(id,self.leaves)))==54 and self.nl==1572864,'LoRA registration')
            self.initial=hashstate(self.leaves)
            assert len(set(gather(self.initial)))==1
            self.v=None
    def prefetch(self,k):
        if k not in self.jobs:self.jobs[k]=self.io.submit(prepare_cpu,k,self.slice,self.rank)
    def batch(self,k):
        self.prefetch(k)
        entry=self.jobs.pop(k).result()
        if not self.rank:
            if 'signature' not in entry[0]:
                if self.v is None:self.v=vae(self.dev)
                entry=vision(self.v,self.dev,k,entry[0]),entry[1]
        barrier()
        if self.rank:entry=raw_cache(k),entry[1]
        return materialize(None,self.dev,k,entry,self.slice)
    def accumulate(self,b,lam=1.,probe=False,separate=False):
        # Each rank sums unweighted FP32 leaf derivatives over its own micros. Both objectives share one
        # frozen prefill on the real path. The G3 reference does two completely independent forward passes.
        gm=torch.zeros(self.nl,device=self.dev)
        gf=torch.zeros(sum(self.sizes),device=self.dev)
        stats=torch.zeros(9,device=self.dev,dtype=torch.float64)
        physical=None
        for a in range(0,len(b['sc']),self.micro):
            data={k:v[a:a+self.micro] for k,v in b.items()}
            with policy.amp(self.dev):
                out=self.net(data,recompute=self.recompute)
            m=out['main'].sum()
            gm.add_(stackgrad(m,self.lora))
            if separate:
                with policy.amp(self.dev):
                    aux=self.net(data,recompute=self.recompute)['future']
            else:aux=out['future']
            gf.add_(stackgrad(aux.sum(),self.leaves))
            with torch.no_grad():
                mask=data['future_mask']
                stats+=torch.stack([m,aux.sum(),out['sc_local'].sum(),out['fm'].sum(),out['endpoint'].sum(),
                    (data['delta'].square().flatten(1).mean(1)*mask).sum(),
                    torch.ones_like(mask).sum(),mask.sum(),data['sc'].sum()]).double()
                if probe:
                    names,e=group_errors(out['pred_action'],data['action_raw'],data['action_is_pad'])
                    physical=e if physical is None else physical+e
            del m,aux,out
        global_sum(stats)
        n,nf=int(stats[6]),int(stats[7])
        assert n>0 and 0<=nf<=n
        # Explicit one collective per vector; equivalent to averaging the world/n weighted gradients on all ranks.
        if separate:
            # Independent oracle. Gather unnormalized per-rank vectors and count masks directly.
            parts=[torch.empty_like(gf) for _ in range(self.world)]
            primary=[torch.empty_like(gm) for _ in range(self.world)]
            counts=gather((len(b['sc']),int(b['future_mask'].sum())))
            if self.world>1:
                dist.all_gather(parts,gf);dist.all_gather(primary,gm)
            else:parts=[gf];primary=[gm]
            n_ref=sum(row[0] for row in counts);f_ref=sum(row[1] for row in counts)
            require((n,nf)==(n_ref,f_ref),'independent global mask count')
            gm=torch.stack(primary).sum(0)/n_ref
            gf=torch.stack(parts).sum(0)/max(1,f_ref)
        else:
            global_sum(gm).div_(n)
            global_sum(gf).div_(max(1,nf))
        main_norm=gm.norm()
        future_norm=gf[:self.nl].norm()
        norm_head=gf[self.nl:].norm()
        total=gf*lam
        total[:self.nl].add_(gm)
        cosine=(gm@gf[:self.nl])/(main_norm*future_norm).clamp_min(1.e-30)
        assert torch.isfinite(total).all() and torch.isfinite(stats).all()
        vals=stats.tolist()
        record=dict(main=vals[0]/n,future=vals[1]/max(nf,1),loss=vals[0]/n+lam*vals[1]/max(nf,1),n=n,n_future=nf,
            valid_fraction=nf/n,n_sc=int(vals[8]),fm=vals[3]/max(1,n-vals[8]),sc_local=vals[2]/max(1,vals[8]),
            endpoint=vals[4]/max(1,vals[8]),zero_change_mse=vals[5]/max(nf,1),g_main=main_norm.item(),
            g_future=future_norm.item(),g_head=norm_head.item(),cosine=cosine.item(),weighted_ratio=lam*future_norm.item()/max(1.e-30,main_norm.item()))
        if probe:
            v=global_sum(physical).tolist()
            record['physical_mae']={k:y/v[-1] for k,y in zip(names,v)}
        return total,gm,gf,record
    def close(self):
        self.io.shutdown(wait=False,cancel_futures=True)
        if dist.is_initialized():dist.destroy_process_group()

class Optim:
    def __init__(self,r):
        self.rt=r;self.pairs=[r.lora,r.head]
        self.opt=[]
        for ps,lr in zip(self.pairs,rates(1)):
            groups=[dict(params=[p for p in ps if p.ndim>1],weight_decay=.01)]
            if any(p.ndim==1 for p in ps):groups.append(dict(params=[p for p in ps if p.ndim==1],weight_decay=0.))
            self.opt.append(torch.optim.AdamW(groups,lr=lr,betas=(.9,.999),eps=1.e-8,fused=True))
        ids=[id(p) for o in self.opt for g in o.param_groups for p in g['params']]
        assert len(ids)==len(set(ids))==54
        self.ema=[p.detach().clone() for p in r.lora]
        self.step=0
    @torch.no_grad()
    def update(self,grad,nf):
        rate=rates(self.step+1)
        for p,g in zip(self.rt.leaves,grad.split(self.rt.sizes),strict=True):p.grad=g.view_as(p)
        norms=[torch.nn.utils.clip_grad_norm_(ps,1.,foreach=True,error_if_nonfinite=True).item() for ps in self.pairs]
        old=vec(self.rt.lora)
        for i,(o,v) in enumerate(zip(self.opt,rate)):
            for group in o.param_groups:group['lr']=v
            if i==0 or nf:o.step()
            o.zero_grad(set_to_none=True)
        torch._foreach_lerp_(self.ema,self.rt.lora,.001)
        self.step+=1
        change=(vec(self.rt.lora)-old).norm().item()
        require(math.isfinite(change) and change>0,'nonfinite or zero LoRA update')
        return dict(step=self.step,lr=rate,unclipped_norms=norms,delta_l2=change)
    def snap(self):
        return dict(lora=[p.detach() for p in self.rt.lora],head=self.rt.net.head.state_dict(),ema=self.ema,
            optimizers=[o.state_dict() for o in self.opt],schedulers=[dict(step=self.step,warmup=200,decay_end=6510,peak=p,min_ratio=.1,next_lr=v) for p,v in zip([5e-5,3e-4],rates(min(END,self.step+1)))],
            amp={'dtype':'bfloat16','scaler':None,'master':'float32','TF32':True},step=self.step)
    @torch.no_grad()
    def restore(self,x):
        self.step=x['step']
        for p,t in zip(self.rt.lora,x['lora'],strict=True):p.copy_(t)
        self.rt.net.head.load_state_dict(x['head'],strict=True)
        for p,t in zip(self.ema,x['ema'],strict=True):p.copy_(t)
        for o,s in zip(self.opt,x['optimizers'],strict=True):o.load_state_dict(s)
        require(hashstate(self.snap())==hashstate({k:x[k] for k in self.snap()}),'optimizer restore mismatch')
def signature():
    files=[S/f for f in ['model13b.py','engine13.py','plan13.py','frames13.py','pack13.py','storage13.py','text13.py','train13.py','gates13.py','common13.py','crash13.py','recover13.py']]
    files.extend([D/'src/domain_data.py',D/'src/domain_cache.py',C/'expected.sha256',C/'scale.json',C/'g0_data.json',P/'schedule.json',P/'text.json',A/'review/wan.sha256'])
    return dict(bench=BENCH,seed=42,source={str(f.relative_to(OUT.parent)):sha(f) for f in files},torch=str(torch.__version__),
        official='51aac2536c4857275a66f0229ad02a1351a5c341',weights_rev='79fd79721b80dead1a38fca88183164d81d02d54',
        schedule=spec()['sha256'],data_sha=spec()['index'],target=END,eval_N=2,base=str(WEIGHTS),GBS=128)
def identity(r):
    return dict(contract=signature(),init=r.initial,world=r.world,micro=r.micro,recompute=r.recompute)
def save_state(root,r,opt,lam,formal=False):
    ranks=gather(rng());n=opt.step
    if r.rank==0:
        snap=dict(**opt.snap(),contract=identity(r),scale=read(C/'scale.json'),rng=ranks,cursor=n*GB,next_step=n+1,
            lam=lam,calibration=sha(C/'calibration.json'),devices=os.environ['CUDA_VISIBLE_DEVICES'].split(','))
        p=root/f'update_{n:05}.pt'
        record=publish(p,snap)
        restore=checked(p,True)
        assert restore['step']==n and restore['cursor']==n*GB
        pointer=dict(file=p.name,sha256=record['sha256'],step=n,state=record['state'])
        if formal and n in MILESTONES:
            publish(root/f'ema_{n:05}.pt',dict(step=n,ema=opt.ema,signature=sig(snap['contract']),sha256=record['sha256']))
        prev=maybe(root/'latest.json')
        if prev!=pointer:
            if prev:
                assert prev['step']<n
                write(root/'previous.json',prev)
            write(root/'latest.json',pointer)
        if formal:
            keep={n,100,6510,END,maybe(root/'previous.json',{}).get('step')}
            for f in root.glob('update_*.pt'):
                if int(f.stem.split('_')[-1]) not in keep and f.with_suffix('.ok').exists():
                    f.with_suffix('.ok').unlink();f.unlink()
            write(C/f'readback_{n:05}.json',dict(**pointer,verified=True,n_ranks=len(ranks),time=stamp()))
    barrier()
def reload_state(root,r,opt,lam):
    for name in ['latest','previous']:
        if not (root/(name+'.json')).exists():continue
        p=read(root/(name+'.json'))
        path=root/p['file']
        try:
            snap=checked(path,True)
            assert sha(path)==p['sha256'] and snap['step']==p['step']
        except Exception as e:
            print('invalid checkpoint',p['file'],repr(e));continue
        require(snap['contract']==identity(r) and snap['lam']==lam and snap['calibration']==sha(C/'calibration.json') and snap['scale']==read(C/'scale.json'),'resume contract changed')
        require(snap['cursor']==GB*snap['step'] and snap['next_step']==snap['step']+1,'bad cursor')
        opt.restore(snap)
        restore_rng(snap['rng'][r.rank]);return
    raise RuntimeError(f'no verified checkpoint in {root}')
