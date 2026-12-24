"""Each invocation is a fresh torchrun process group. Gates never publish training weights."""
import datetime,contextlib,csv,shutil
from state09 import *
from policy09 import Experiment,adapters
from sampling09 import Sampler,transfer
from devices import require,now,MAP
from gates09 import reference,isolation,calibrate,equivalence,ratio,amp,frozen_hash
from torch.nn.parallel import DistributedDataParallel as DDP

def gather(x,world):
    xs=[None]*world
    dist.all_gather_object(xs,x)
    return xs

def prepare():
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    cfg=read(OUT/'plans/manifest.json')
    ids=cfg['train_gpus']
    assert len(ids)==world and world in (1,2,4,8) and int(os.environ['RANK'])==rank
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in ids]
    require(ids[rank],rank)
    dev=torch.device('cuda',rank)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=45))
    torch.manual_seed(SEED)
    return rank,world,dev

def gates(net,s,rank,world):
    if rank==0:
        ref=reference(net,s,s.device)
        save(C/'G1_train.json',ref)
        result=isolation(net,s,s.device)
        save(C/'G2.json',result)
    dist.barrier()
    lam=calibrate(net,s,rank,world)
    g3=equivalence(net,s,rank,world,lam)
    if rank==0:save(C/'G3.json',g3)
    dist.barrier()

def probes(net,opt,s,ep,arm,rank,world,lam):
    # Fit diagnostic from current training weights. Physical actions use EMA policy only.
    old=rng()
    net.zero_grad(set_to_none=True)
    grad,_,_=ratio(net,s,s.info['gradient_probe'],rank,world)
    grad['weighted_ratio']=lam/grad['ratio']
    if rank==0:
        ids=read(C/'windows.json')['indices']
        assert ids==read(R08/'checks/windows.json')['indices'] and len(ids)==80
        net.eval()
        with torch.no_grad():
            batches=[]
            for j in range(0,len(ids),4):
                indices=ids[j:j+4]
                b=transfer(s.ds[0,indices],s.text,s.device)
                y,mask=s.future.targets(indices)
                assert mask.all() and not b['pad'].any()
                b['noise']=torch.randn((1,8,7),generator=torch.Generator().manual_seed(42)).expand(4,-1,-1).contiguous().to(s.device)
                batches.append(b)
                with amp(s.device):
                    cond,_=net.policy.prefill(b)
                    h=net.policy.h4(b['noise'],cond,1.)
                    pred=net.head(h.mean(1)).float().reshape_as(y).cpu()
                b['probe']=((pred-y).square().flatten(1).mean(1),y.square().flatten(1).mean(1))
            raw=clone(net.lora)
            assign(net.lora,opt.ema)
            rows={}
            for n in (5,2):
                values=[]
                for b in batches:
                    with amp(s.device): pred=net.policy.rollout(b,n)
                    values.append((s.ds.a.backward(pred),s.ds.a.backward(b['action'])))
                p,t=[torch.cat(x) for x in zip(*values)]
                delta=(p-t).double()
                stats={name:dict(l1=d.abs().mean().item(),mse=d.square().mean().item()) for name,d in
                       zip(('translation','rotation','gripper','first6'),(*delta.split((3,3,1),-1),delta[...,:6]))}
                stats['grip_command_errors']=int(((1-2*p[...,6]).sign()!=(1-2*t[...,6]).sign()).sum())
                stats['error']=delta.cpu().tolist()
                rows[f'N{n}']=stats
            assign(net.lora,raw)
            losses=[torch.cat(x).mean().item() for x in zip(*(b['probe'] for b in batches))]
            save(C/f'probe_{arm}_ep{ep}.json',dict(indices=ids,gradient=grad,ema_actions=rows,train_future_mse=losses[0],
                zero_mse=losses[1],step=opt.cursor,arm=arm))
        net.train()
    dist.barrier()
    restore_rng(old)

def train(net,s,rank,world,mode,arm,root):
    assert arm in ('C','F') and mode in ('continuous','half','reload','formal')
    full=mode=='formal'
    if full:
        assert all(read(C/f'G{i}.json')['status']=='PASS' for i in range(5))
        root=OUT/'checkpoints'/arm
    else:root=root/arm/('continuous' if mode=='continuous' else 'split')
    root.mkdir(exist_ok=True,parents=True)
    contract_=contract(arm)
    lam=contract_['lam']
    # A fixed bucket order prevents a post-restart DDP rebuild from changing NCCL summation order.
    runner=DDP(net,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=32)
    opt=Optim(net)
    torch.manual_seed(SEED+rank);random.seed(SEED+rank);np.random.seed(SEED+rank)
    goal=STEPS if full else (6 if mode=='half' else 12)
    curve=LOG/f'train_{arm}.csv' if full else root/'curve.csv'
    entries=sorted(root.glob('step_*.json'))
    start=prior=0
    last=None
    if entries:
        assert full or mode=='reload'
        path=entries[-1].with_suffix('.pt')
        state=verified(path)
        start=int(path.stem.split('_')[-1])
        validate(state,contract_,start)
        opt.restore(state)
        prior=state['elapsed']
        restore_rng(state['rng_states'][rank])
        last=str(path)
        if mode=='reload':assert start==6 and state['pids'][rank]!=os.getpid()
        del state
    else:assert mode!='reload'
    if rank==0:
        if curve.exists():
            lines=curve.read_text().splitlines(keepends=True)
            assert len(lines)>=start+1
            if len(lines)>start+1:
                shutil.copyfile(curve,curve.with_suffix(f'.interrupted.{time.time_ns()}'))
                temp=curve.with_suffix('.tmp')
                temp.write_text(''.join(lines[:start+1]));temp.replace(curve)
        elif start:raise RuntimeError('missing pre-checkpoint metrics')
    frozen=frozen_hash(net)
    dist.barrier()
    started=time.monotonic()
    speeds=[]
    def milestone(t):
        if not full or not t or t%PER_EPOCH:return
        ep=t//PER_EPOCH
        if rank==0:
            path=root/f'ep{ep}_ema.pt'
            if not path.with_suffix('.json').exists():
                publish(path,dict(step=t,ema=opt.ema,contract=contract_))
            assert hashstate(verified(path)['ema'])==hashstate(opt.ema)
        probes(net,opt,s,ep,arm,rank,world,lam)
    milestone(start)
    if full and not start:
        probes(net,opt,s,0,arm,rank,world,lam)
    for t in range(start+1,goal+1):
        tick=time.monotonic()
        n,nf=s.counts(t)
        stats=torch.zeros(7,device=s.device)
        hashes=[]
        for lane in range(rank,8,world):
            b=s.batch(t,lane)
            hashes.append(s.info['lane_sha256'][t-1][lane])
            with (runner.no_sync() if lane+world<8 else contextlib.nullcontext()):
                with amp(s.device):main,aux,parts=runner(b,arm,lam)
                # ScaleVJP weights F LoRA gradients in FP32. Head gradients scaled before clipping in Optim.
                (main*(world/n)+aux*(world/max(1,nf))).backward()
            stats[:5]+=parts
            stats[5]+=aux.detach()
            stats[6]+=b['future_mask'].sum()
            del b,main,aux,parts
        if t==start+1:
            assert all(p.grad is not None for p in net.parameters() if p.requires_grad)
            assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
            if full and rank==0:
                save(C/f'optimizer_{arm}_{start}.json',dict(groups=[[id(p) for p in g] for g in opt.groups],
                    parameter_names=[k for k,p in net.named_parameters() if p.requires_grad],frozen_sha256=frozen,
                    Lora={k:dict(id=id(v),A=id(v.A),B=id(v.B),shape=list(v.base.weight.shape)) for k,v in adapters(net.policy.action).items()}))
        rates,gn=opt.update(t,lam,nf>0)
        dist.all_reduce(stats)
        sm,sfm,ssc,nfm,nsc,sf,valid=stats.tolist()
        assert valid==nf and nfm+nsc==n and nfm*nsc and all(math.isfinite(v) for v in (sm,sfm,ssc,sf))
        torch.cuda.synchronize()
        sec=time.monotonic()-tick
        speeds.append(sec)
        peak=torch.tensor(torch.cuda.max_memory_allocated()/2**30,device=s.device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        row=dict(step=t,epoch=(t-1)//PER_EPOCH+1,valid=n,valid_aux=nf,valid_fraction=nf/n,
            loss_main=sm/n,loss_future=sf/max(1,nf),loss_total=sm/n+lam*sf/max(1,nf),loss_fm=sfm/nfm,loss_sc=ssc/nsc,
            grad_lora=gn[0],grad_head=gn[1],lr_lora=rates[0],lr_head=rates[1],sample_sha256=s.info['step_sha256'][t-1])
        if not full:
            detail=dict(metrics=row,rank=rank,lanes=hashes,rng=hashstate(rng()),states={k:hashstate(v) for k,v in opt.dump().items()})
            save(root/f'trace_{rank}_{t:02d}.json',detail)
        if rank==0:
            with curve.open('a') as f:
                metrics=dict(**row,sec=sec,peak_GiB=peak.item())
                w=csv.DictWriter(f,fieldnames=list(metrics))
                if not f.tell():w.writeheader()
                w.writerow(metrics)
                if t%500==0 or t%PER_EPOCH==0 or t==goal:f.flush();os.fsync(f.fileno())
        if (full and (t%500==0 or t%PER_EPOCH==0)) or (not full and t==goal):
            states=gather(rng(),world)
            pids=gather(os.getpid(),world)
            path=root/f'step_{t:05d}.pt'
            if rank==0:
                obj=dict(**opt.dump(),contract=contract_,data_cursor=t,epoch=row['epoch'],rng_states=states,pids=pids,
                    elapsed=prior+time.monotonic()-started)
                validate(obj,contract_,t)
                publication=publish(path,obj)
                print(now(),'saved',publication)
                validate(verified(path),contract_,t)
                last=str(path)
            dist.barrier()
            milestone(t)
        if rank==0 and full and (t<=10 or t%10==0 or t%PER_EPOCH==0):
            speed=1/float(np.mean(speeds[-200:]))
            save(LOG/f'train_{arm}_live.json',dict(**metrics,utc=now(),steps_s=speed,eta_s=(STEPS-t)/speed,
                checkpoint=last,elapsed=prior+time.monotonic()-started))
            print(now(),arm,t,row['loss_main'],row['loss_future'],speed,'steps/s')
    assert frozen_hash(net)==frozen
    dist.barrier()
    if rank==0:
        elapsed=prior+time.monotonic()-started
        result=dict(status='PASS',pid=os.getpid(),mode=mode,arm=arm,started_step=start,step=goal,elapsed=elapsed,
            world=world,gpu_hours=elapsed*world/3600,lambda_value=lam,checkpoint=last,ema_sha256=hashstate(opt.ema),
            frozen_sha256=frozen,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        save(C/f'train_{arm}.json' if full else root/f'{mode}.json',result)
        print(result)
if __name__=='__main__':
    rank,world,dev=prepare()
    try:
        model=Experiment().to(dev).train()
        model.check()
        assert model.policy.action.use_gradient_checkpointing and model.policy.checkpoint_stride==3
        sampler=Sampler(dev)
        mode=sys.argv[1]
        if mode=='gates':gates(model,sampler,rank,world)
        else:train(model,sampler,rank,world,mode,sys.argv[2],Path(sys.argv[3]))
        dist.barrier()
    finally:dist.destroy_process_group()
