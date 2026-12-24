"""One trajectory, immutable C3 starting point. Sandboxes and production never share state files."""
from core10 import *
from isolate10 import gather,prepare
from stream10 import Stream,split
from probe10 import probe
from torch.nn.parallel import DistributedDataParallel as DDP
import shutil,contextlib
M=P/'manifest.json'
def validate10(obj,contract,t):
    assert obj['contract']==contract and obj['data_cursor']==obj['step']==t
    assert obj['epoch']==(t-1)//2170+1 and obj['next_sample']==t+1 and START<t<=END
    assert len(obj['rng_states'])==8 and 'head' not in obj and len(obj['optimizers'])==1
    assert obj['lora'].keys()==obj['ema'].keys() and len(obj['lora'])==48
    assert all(torch.isfinite(v).all() and v.dtype==torch.float32 for k in ('lora','ema') for v in obj[k].values())
    opt=obj['optimizers'][0]
    assert len(opt['state'])==48 and len(opt['param_groups'])==1
    assert all(int(y['step'])==t and y['exp_avg'].dtype==y['exp_avg_sq'].dtype==torch.float32 and
        torch.isfinite(y['exp_avg']).all() and torch.isfinite(y['exp_avg_sq']).all() for y in opt['state'].values())
    assert opt['param_groups'][0]['lr']==contract['next_lr']
    assert obj['schedulers']==[schedule(t,contract['next_lr'])]
def run(rank,dev,mode,sandbox):
    cfg=read(M)
    formal=mode=='formal';micro=cfg['micro']
    assert mode in ('formal','continuous','half','reload')
    if formal:
        gate=read(C/'G3.json')
        assert gate['manifest']==digest(M) and gate['status']=='PASS'
        root=OUT/'checkpoints'
    else:
        assert sandbox.is_relative_to(C)
        root=sandbox/('continuous' if mode=='continuous' else 'split')
    contract=dict(config_sha256=digest(M),code=cfg['code'],source_sha256=ROOTID['checkpoint'],next_lr=cfg['next_lr'],
        base_sha256=BASE_SHA,precision='AMP BF16 FP32 params, EMA and fused AdamW, no scaler',arm='C',micro=micro,seed=42,
        world=8,stream=cfg['sha256']['plans/stream.pt'],type='formal' if formal else 'restart_test')
    root.mkdir(exist_ok=True,parents=True)
    goal=END if formal else START+(6 if mode=='half' else 12)
    paths=sorted(root.glob('step_*.json'))
    if paths:
        assert formal or mode=='reload'
        path=paths[-1].with_suffix('.pt');x=verified(path)
        validate10(x,contract,int(path.stem.split('_')[-1]))
        if not formal:assert x['step']==START+6 and x['pids'][rank]!=os.getpid()
    else:
        assert mode!='reload'
        x=origin();path=C3
    start=x['step'];last=str(path)
    prior=x['elapsed'] if start>START else 0.
    net=Continuation(x).to(dev).train()
    wrapper=DDP(net,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=32)
    net.check();opt=State(net,x)
    s=Stream(dev)
    restore_rng(x['rng_states'][rank])
    assert hashstate(rng())==hashstate(x['rng_states'][rank])
    frozen=frozen_hash(net)
    assert frozen==read(C/'G0.json')['frozen']
    resume=dict(step=start,source=str(path),rank=rank,rng=hashstate(rng()),optimizer=hashstate(opt.opt.state_dict()),ema=hashstate(opt.ema),online=hashstate(net.lora),frozen=frozen)
    states=gather(resume)
    if rank==0:
        evidence=dict(resumed=states,lr=opt.rate,groups=[[id(p) for p in g['params']] for g in opt.opt.param_groups],
            names=[k for k,p in net.named_parameters() if p.requires_grad],lora_names=list(net.lora),topology=cfg['devices'],progress=mode)
        if formal:save(C/f'resume_{start}_{time.time_ns()}.json',evidence)
        else:save(root/f'{mode}_start.json',evidence)
    del x
    curve=LOG/'train.csv' if formal else root/'curve.csv'
    if rank==0:
        if curve.exists():
            lines=curve.read_text().splitlines(keepends=True)
            if start>START:assert len(lines)>=start-START+1
            if len(lines)>start-START+1:
                shutil.copyfile(curve,curve.with_suffix(f'.interrupted.{time.time_ns()}'))
                tmp=curve.with_suffix('.tmp');tmp.write_text(''.join(lines[:start-START+1]));tmp.replace(curve)
        else:assert start==START
    dist.barrier()
    tic=time.monotonic();times=[]
    def milestone(t):
        if not formal or t%2170:return
        ep=t//2170
        if rank==0:
            if ep>3:
                p=root/f'ep{ep}_ema.pt'
                if not p.with_suffix('.json').exists():publish(p,dict(ema=opt.ema,step=t,contract=contract))
                assert hashstate(verified(p)['ema'])==hashstate(opt.ema)
            probe(net,opt,s,ep)
            print(now(),'probe complete',ep,flush=True)
        dist.barrier()
    milestone(start)
    for t in range(start+1,goal+1):
        tick=time.monotonic()
        n=s.count(t);assert n==(81 if t%2170==0 else 128)
        batch=s.batch(t,rank)
        stats=torch.zeros(5,device=dev)
        for j,b in enumerate(split(batch,micro)):
            with (wrapper.no_sync() if j+1<16//micro else contextlib.nullcontext()):
                with amp(dev):loss,parts=wrapper(b)
                (loss*(8/n)).backward()
            stats+=parts
            del loss,parts,b
        if t==start+1:
            assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
            assert all(a.count>=12*(16//micro) for a in adapters(net.policy.action).values())
        if not formal:
            traces=dict(rank=rank,lane=s.meta['lanes'][t-START-1][rank],gradient=hashstate([p.grad for p in opt.ps]),
                indices=s.plan['ids'][t-START-1,rank].tolist(),noise=hashstate([batch[k] for k in ('noise','u','choice','valid','pad')]))
        del batch
        gn=opt.update(t)
        dist.all_reduce(stats)
        total,fm,sc,nfm,nsc=stats.tolist()
        assert nfm+nsc==n and nfm*nsc and all(math.isfinite(v) for v in (total,fm,sc,gn))
        mem=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],dtype=torch.float64,device=dev)
        dist.all_reduce(mem,op=dist.ReduceOp.MAX)
        peak,reserved=[v/2**30 for v in mem.tolist()]
        torch.cuda.synchronize()
        sec=time.monotonic()-tick;times.append(sec)
        row=dict(step=t,epoch=(t-1)//2170+1,valid=n,n_fm=int(nfm),n_sc=int(nsc),loss_main=total/n,loss_fm=fm/nfm,loss_sc=sc/nsc,
            grad_lora=gn,clip_factor=min(1.,1/(gn+1e-6)),lr=opt.rate,next_lr=opt.rate,sample_sha256=s.meta['step_sha256'][t-START-1])
        if not formal:
            save(root/f'trace_{rank}_{t:05d}.json',dict(**traces,row=row,rng=hashstate(rng()),state={k:hashstate(v) for k,v in opt.dump().items()}))
        saving=(formal and (t%500==0 or t%2170==0 or (t-START)%500==0)) or (not formal and t==goal)
        if rank==0:
            metrics=dict(**row,sec=sec,peak_GiB=peak,reserved_GiB=reserved)
            with curve.open('a') as f:
                w=csv.DictWriter(f,fieldnames=list(metrics))
                if f.tell()==0:w.writeheader()
                w.writerow(metrics)
                if saving:f.flush();os.fsync(f.fileno())
        if saving:
            rs=gather(rng());pids=gather(os.getpid())
            path=root/f'step_{t:05d}.pt'
            if rank==0:
                data=dict(**opt.dump(),contract=contract,epoch=row['epoch'],next_sample=t+1,data_cursor=t,rng_states=rs,
                    elapsed=prior+time.monotonic()-tic,pids=pids)
                validate10(data,contract,t)
                publish(path,data)
                validate10(verified(path),contract,t)
                print(now(),'safe checkpoint',t,flush=True)
                last=str(path)
            dist.barrier();milestone(t)
        if rank==0 and (t<=start+5 or t%10==0 or saving):
            speed=1/float(np.mean(times[-200:]))
            live=dict(**metrics,utc=now(),steps_s=speed,eta_s=(goal-t)/speed,checkpoint=last,elapsed=prior+time.monotonic()-tic)
            save(LOG/'train_live.json' if formal else root/'live.json',live)
            print(now(),mode,t,round(speed,4),'step/s',row['loss_main'],flush=True)
    assert frozen_hash(net)==frozen
    dist.barrier()
    if rank==0:
        elapsed=prior+time.monotonic()-tic
        save(C/'train.json' if formal else root/(mode+'.json'),dict(status='PASS',mode=mode,step=goal,epoch=(goal-1)//2170+1,
            manifest=digest(M),checkpoint=last,elapsed=elapsed,start=start,ema=hashstate(opt.ema),online=hashstate(net.lora),frozen=frozen,pid=os.getpid()))
if __name__=='__main__':
    r,d=prepare()
    try:run(r,d,sys.argv[1],Path(sys.argv[2]).resolve())
    finally:dist.destroy_process_group()
