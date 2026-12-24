"""A single F extension from the signed R09 online checkpoint. No sandbox state enters production."""
from gatesf import *
from torch.nn.parallel import DistributedDataParallel as DDP
import shutil,contextlib
M=P/'manifest.json'
def validatef(obj,contract,t):
    assert obj['contract']==contract and obj['data_cursor']==obj['step']==t and obj['added']==t-START
    assert obj['epoch']==(t-1)//2170+1 and obj['next_sample']==t+1 and START<t<=END
    assert len(obj['rng_states'])==8 and len(obj['head'])==6 and len(obj['optimizers'])==2
    assert obj['lora'].keys()==obj['ema'].keys() and len(obj['lora'])==48
    assert all(torch.isfinite(v).all() and v.dtype==torch.float32 for k in ('lora','ema','head') for v in obj[k].values())
    for i,opt in enumerate(obj['optimizers']):
        assert len(opt['state'])==(48,6)[i] and len(opt['param_groups'])==1+i
        assert all(int(y['step'])==t and y['exp_avg'].dtype==y['exp_avg_sq'].dtype==torch.float32 and
            torch.isfinite(y['exp_avg']).all() and torch.isfinite(y['exp_avg_sq']).all() for y in opt['state'].values())
        assert all(g['lr']==RATES[i] for g in opt['param_groups'])
    assert obj['schedulers']==fixed(t)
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
    assert cfg['devices']==[MAP[i] for i in range(8)] and cfg['lam']==LAM and cfg['next_lr']==list(RATES)
    for k,h in cfg['sha256'].items():assert digest(OUT/k)==h,k
    contract=dict(config_sha256=digest(M),code=cfg['code'],source_sha256=IDENT['F3'],next_lr=cfg['next_lr'],
        base_sha256=BASE_SHA,precision=dict(amp='BF16',scaler=None,params='FP32',ema='FP32',optimizer='FP32'),arm='F',micro=micro,seed=42,
        load_map=read(C/'G0_assets.json')['load_map'],lam=LAM,stats=OFFICIAL_STATS_SHA,aux=cfg['sha256']['plans/auxiliary.json'],
        world=8,stream=cfg['sha256']['plans/stream.pt'],type='formal' if formal else 'restart_test')
    root.mkdir(exist_ok=True,parents=True)
    goal=END if formal else START+(6 if mode=='half' else 12)
    paths=sorted(root.glob('step_*.json'))
    if paths:
        assert formal or mode=='reload'
        path=paths[-1].with_suffix('.pt');x=verified(path)
        validatef(x,contract,int(path.stem.split('_')[-1]))
        if not formal:assert x['step']==START+6 and x['pids'][rank]!=os.getpid()
    else:
        assert mode!='reload'
        x=origin();path=F3
    start=x['step'];last=str(path)
    prior=x['elapsed'] if start>START else 0.
    net=FullF(x).to(dev).train()
    wrapper=DDP(net,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=32)
    net.check();opt=State(net,x)
    s=Stream(dev)
    restore_rng(x['rng_states'][rank])
    assert hashstate(rng())==hashstate(x['rng_states'][rank])
    frozen=frozen_hash(net)
    assert frozen==read(C/'G0_assets.json')['frozen']
    resume=dict(step=start,source=str(path),rank=rank,rng=hashstate(rng()),optimizer=hashstate(opt.dump()["optimizers"]),head=hashstate(net.head.state_dict()),ema=hashstate(opt.ema),online=hashstate(net.lora),frozen=frozen)
    states=gather(resume)
    if rank==0:
        evidence=dict(resumed=states,lr=RATES,groups=[[id(p) for p in g] for g in opt.groups],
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
        dist.barrier()
        probe(net,opt,s,ep,rank,8,C/f'probe_F_ep{ep}.json')
        if rank==0:print(now(),'probe complete',ep,flush=True)
        dist.barrier()
    milestone(start)
    for t in range(start+1,goal+1):
        tick=time.monotonic()
        n,nf=s.counts(t);assert n==(81 if t%2170==0 else 128) and 0<nf<=n
        batch=s.batch(t,rank)
        stats=torch.zeros(7,device=dev)
        for j,b in enumerate(split(batch,micro)):
            with (wrapper.no_sync() if j+1<16//micro else contextlib.nullcontext()):
                with amp(dev):main,aux,parts=wrapper(b,'F',LAM)
                # R09 ScaleVJP weights the auxiliary LoRA gradient. State.update scales the head.
                (main*(8/n)+aux*(8/nf)).backward()
            stats[:5]+=parts;stats[5]+=aux.detach();stats[6]+=b['future_mask'].sum()
            del main,aux,parts,b
        if t==start+1:
            assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
            assert all(a.count>=12*(16//micro) for a in adapters(net.policy.action).values())
        if t<=START+12:
            traces=dict(rank=rank,lane=s.meta['lanes'][t-START-1][rank],gradient=hashstate([[p.grad for p in group] for group in opt.groups]),
                indices=s.plan['ids'][t-START-1,rank].tolist(),noise={k:hashstate(batch[k]) for k in ('noise','u','choice','valid','pad','aux_noise','future_mask','delta')})
        del batch
        gn,gh=opt.update(t)
        dist.all_reduce(stats)
        total,fm,sc,nfm,nsc,sf,valid=stats.tolist()
        assert valid==nf and nfm+nsc==n and nfm*nsc and all(math.isfinite(v) for v in (total,fm,sc,gn,sf,gh))
        mem=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],dtype=torch.float64,device=dev)
        dist.all_reduce(mem,op=dist.ReduceOp.MAX)
        peak,reserved=[v/2**30 for v in mem.tolist()]
        torch.cuda.synchronize()
        sec=time.monotonic()-tick;times.append(sec)
        row=dict(step=t,added=t-START,epoch=(t-1)//2170+1,valid=n,valid_aux=nf,valid_fraction=nf/n,n_fm=int(nfm),n_sc=int(nsc),
            loss_main=total/n,loss_future=sf/nf,loss_total=total/n+LAM*sf/nf,loss_fm=fm/nfm,loss_sc=sc/nsc,
            grad_lora=gn,grad_head=gh,clip_factor=min(1.,1/(gn+1e-6)),clip_head=min(1.,1/(gh+1e-6)),
            lr_lora=RATES[0],lr_head=RATES[1],sample_sha256=s.meta['step_sha256'][t-START-1],aux_sha256=s.aux['aux_steps'][t-START-1])
        if t<=START+12:
            trace=dict(**traces,row=row,rng=hashstate(rng()),state={k:hashstate(v) for k,v in opt.dump().items()},cursor=t)
            if formal:
                assert canonical(trace)==gate['traces'][str(rank)][t-START-1],(rank,t)
                save(C/f'first_{rank}_{t}.json',trace)
                if t==START+12:
                    dist.barrier()
                    if rank==0:save(C/'first12.json',dict(status='PASS',steps=12,world=8,gate=digest(C/'G3.json'),traces=gate['traces']))
            else:save(root/f'trace_{rank}_{t:05d}.json',trace)
        saving=(formal and (t%2170==0 or (t-START)%500==0)) or (not formal and t==goal)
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
                validatef(data,contract,t)
                publish(path,data)
                validatef(verified(path),contract,t)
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
            manifest=digest(M),checkpoint=last,elapsed=elapsed,start=start,head=hashstate(net.head.state_dict()),ema=hashstate(opt.ema),online=hashstate(net.lora),frozen=frozen,pid=os.getpid()))
if __name__=='__main__':
    r,d=prepare()
    try:run(r,d,sys.argv[1],Path(sys.argv[2]).resolve())
    finally:dist.destroy_process_group()
