"""R06 BF16 training. Each rank owns 16 windows per 128-slot update."""
import os,sys,math,contextlib,csv,time,random,datetime
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from common import *
from devices import require,now,MAP
from model06 import load_model,counts,FILES
from data06 import Frames,transfer
from capacity import configure
from metrics06 import divergence,loopstats
from loopedwam.data.plans import elastic_batches

class Batches:
    def __init__(self,rank,mb,start,goal):
        self.rank,self.mb,self.start,self.goal=rank,mb,start,goal
    def __iter__(self):
        for epoch in range(self.start//PER_EPOCH,math.ceil(self.goal/PER_EPOCH)):
            off=max(0,self.start-epoch*PER_EPOCH)
            for idx,indices in enumerate(elastic_batches(SIZE,16,8,self.rank,SEED,epoch,start=off)):
                if idx+off+epoch*PER_EPOCH>=self.goal: return
                for lo in range(0,16,self.mb): yield epoch,indices[lo:lo+self.mb]
    def __len__(self):
        return (self.goal-self.start)*(16//self.mb)

def lr_at(stage,step):
    peak=1e-4 if stage=='P1' else 2e-4
    if step<=WARM: return peak*step/WARM
    return peak*(.01+.495*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM))))

def append(p,row):
    with p.open('a') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not f.tell(): writer.writeheader()
        writer.writerow(row)

def backward(runner,b,scale,sync):
    with contextlib.nullcontext() if sync else runner.no_sync():
        assert runner.require_backward_grad_sync==sync
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,delta=runner(b)
        (loss*scale).backward()
        return torch.stack([loss.detach(),delta,b['valid'].sum()])

class Replay:
    """Training only. Fixed sizes, fresh data and a changing loss scale for the last partial batch."""
    def __init__(self,runner,dev):
        self.graphs={}
        self.pool=torch.cuda.graph_pool_handle()
        self.runner=runner
        self.dev=dev
    def __call__(self,b,scale,sync):
        if sync not in self.graphs:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            static={k:torch.empty_like(x).copy_(x) for k,x in b.items()}
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,pool=self.pool,stream=torch.cuda.current_stream(self.dev)):
                output=backward(self.runner,static,scale,sync)
            self.graphs[sync]=g,static,output
        g,static,output=self.graphs[sync]
        for k,x in b.items(): static[k].copy_(x)
        g.replay()
        return output

def run(cfg,dev,rank):
    stage,dry,mb=cfg['stage'],cfg['dry'],cfg['micro']
    orig='P0' if stage=='P1' else base()
    assert cfg['source']==read(C/f'{orig}_export.json')['sha256']
    goal=50 if dry else STEPS
    acc=16//mb
    assert acc*mb*8==128
    root=OUT/cfg['directory']
    log=root/'metrics.csv' if dry else OUT/f'train_metrics_{stage.lower()}.csv'
    if rank==0:
        assert digest(FILES[orig])==cfg['source']
        if not cfg.get('resume'): assert not log.exists()
    dist.barrier()
    torch.manual_seed(SEED)
    net=load_model(orig,dev,verify=False).adapters(stage).train()
    net.recompute=cfg['recompute']
    runner=DDP(net,device_ids=[rank],find_unused_parameters=False,gradient_as_bucket_view=True,
               broadcast_buffers=False,bucket_cap_mb=32)
    assert not runner.find_unused_parameters and runner.gradient_as_bucket_view
    trainable=net.params()
    ps=list(trainable.values())
    opt=torch.optim.AdamW(ps,lr=lr_at(stage,1),betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
    ema={k:p.detach().clone() for k,p in trainable.items()} if rank==0 else {}
    ema_values=list(ema.values())
    torch.manual_seed(SEED+rank)
    replay=Replay(runner,dev) if cfg['graph_train'] else None
    start=0; prior=0
    if cfg.get('resume'):
        raw=torch.load(root/'restart.pt',map_location='cpu',weights_only=True,mmap=True)
        validate(raw)
        assert raw['source']==cfg['source'] and raw['stage']==stage
        start=raw['step'];prior=raw['elapsed']
        with torch.no_grad():
            for k,p in trainable.items(): p.copy_(raw['raw'][k])
            for k,p in ema.items(): p.copy_(raw['ema'][k])
        opt.load_state_dict(raw['optimizer'])
        torch.cuda.set_rng_state(raw['rng'][rank],dev)
        del raw
    ds=Frames()
    text=ds.context(dev)
    sampler=Batches(rank,mb,start,goal)
    loader=torch.utils.data.DataLoader(ds,batch_size=None,sampler=sampler,num_workers=cfg['workers'],
        pin_memory=True,prefetch_factor=4,persistent_workers=True,multiprocessing_context='forkserver',
        generator=torch.Generator().manual_seed(SEED))
    iterator=iter(loader)
    torch.cuda.empty_cache()
    metrics=torch.zeros(3,device=dev)
    scale=torch.full((),8/128,device=dev)
    dist.barrier()
    started=time.monotonic()
    if rank==0:
        print('start',now(),cfg,counts(net),flush=True)
        save(root/'model.json',dict(utc=now(),params=counts(net),trainable={k:list(p.shape) for k,p in trainable.items()},config=cfg,torch=str(torch.__version__)))
    waiting=0.
    free=initial_free=torch.cuda.mem_get_info()[0]/2**30
    def checkpoint_state(step,elapsed):
        rng=torch.cuda.get_rng_state(dev).cuda()
        states=[torch.empty_like(rng) for _ in range(8)]
        dist.all_gather(states,rng)
        if rank==0:
            obj=dict(**meta(),stage=stage,step=step,source=cfg['source'],epoch=step/PER_EPOCH,elapsed=elapsed)
            if step in (6510,13020):
                p=STORE/f'{stage}_ep{step//PER_EPOCH}_ema.pt'
                assert not p.exists()
                atom_tensor(p,dict(**obj,ema=ema))
                save(p.with_suffix('.json'),dict(**obj,sha256=digest(p),path=str(p)))
            if step<goal:
                atom_tensor(root/'restart.pt',dict(**obj,raw=trainable,ema=ema,optimizer=opt.state_dict(),rng=states))
        dist.barrier()

    # Warm up DDP's reducer and allocator before capturing a training graph.
    for step in range(start+1,goal+1):
        j=step-start
        n=min(128,SIZE-128*((step-1)%PER_EPOCH))
        scale.fill_(8/n)
        lr=lr_at(stage,step)
        opt.param_groups[0]['lr']=lr
        metrics.zero_()
        for part in range(acc):
            before=time.monotonic()
            cpu=next(iterator)
            waiting+=time.monotonic()-before
            b=transfer(cpu,text,dev)
            sync=part+1==acc
            if replay is not None and j>=12: stats=replay(b,scale,sync)
            else: stats=backward(runner,b,scale,sync)
            metrics.add_(stats)
            del cpu,b,stats
        if j==1:
            missing=[k for k,p in trainable.items() if p.grad is None]
            assert not missing,missing
            if rank==0:
                bgrad={k:float(p.grad.norm()) for k,p in trainable.items() if k.endswith('.B')}
                save(root/'checks.json',dict(utc=now(),find_unused_parameters=runner.find_unused_parameters,
                     gradient_as_bucket_view=runner.gradient_as_bucket_view,no_sync_microbatches=acc-1,
                     bf16=True,tf32=torch.backends.cuda.matmul.allow_tf32,sdpa=True,adamw_fused=opt.defaults['fused'],
                     recompute=net.recompute,grad_B=bgrad,zero_B=[k for k,x in bgrad.items() if x==0]))
                assert any(bgrad.values())
        grad=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True,foreach=True)
        dist.all_reduce(metrics)
        assert metrics[2].item()==n and torch.isfinite(metrics).all().item()
        if dry and j in (2,13,25,50):
            # Synchronization audit after capture, including accumulated non-final microbatches.
            sample=torch.stack([p.grad.float().norm() for p in ps])
            samples=[torch.empty_like(sample) for _ in range(8)]
            dist.all_gather(samples,sample)
            err=(torch.stack(samples)-sample).abs().max().item()
            assert err<1e-6,err
            if rank==0: print('gradients agree',j,err)
        opt.step()
        decay=min(.999,(step-1)/(step+9))
        if rank==0:
            with torch.no_grad(): torch._foreach_lerp_(ema_values,ps,1-decay)
        runner.zero_grad(set_to_none=False)
        if j<16 or step%10==0 or step%PER_EPOCH==0 or step==goal:
            torch.cuda.synchronize()
            free=min(free,torch.cuda.mem_get_info()[0]/2**30)
            if j==15:
                timed=time.monotonic()
                wait0=waiting
            secs=time.monotonic()-started
            if j>15: speed=(time.monotonic()-timed)/(j-15)
            else: speed=secs/j
            if rank==0:
                loss,delta,valid=metrics.tolist()
                row=dict(step=step,epoch=step/PER_EPOCH,lr=lr)
                row['loss_fm' if stage=='P1' else 'loss_k2']=loss/n
                row['grad_norm']=grad.item()
                if stage=='P1':
                    row['divergence']=''
                    if step%100==0 or step%PER_EPOCH==0 or step==goal or j==1:
                        row['divergence']=json.dumps(divergence(net),separators=(',',':'))
                else:
                    row.update(delta2_batch=delta/n,**loopstats(net))
                row.update(utc=now(),seconds=secs+prior,sec_step=speed,eta_s=(STEPS-step)*speed,valid=valid,
                           min_free_gib=free,peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                           peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,wait_s=waiting)
                append(log,row)
                save(root/'live.json',row)
                print(row['utc'],step,round(loss/n,6),round(grad.item(),6),round(speed,3),'free',round(free,2),flush=True)
        if not dry and (step%1000==0 or step%PER_EPOCH==0 or step==goal): checkpoint_state(step,prior+time.monotonic()-started)
    torch.cuda.synchronize()
    warm_elapsed=time.monotonic()-timed
    row=dict(rank=rank,sec_step=warm_elapsed/(goal-start-15),data_wait_fraction=(waiting-wait0)/warm_elapsed,
             min_free_gib=free,initial_after_setup_gib=initial_free,peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    info=[None]*8
    dist.all_gather_object(info,row)
    if rank==0:
        speed=max(v['sec_step'] for v in info)
        elapsed=time.monotonic()-started+prior
        report=dict(config=cfg,ended=now(),step=goal,elapsed=elapsed,sec_step=speed,steps_s=1/speed,eta_train_h=speed*STEPS/3600,
          peak_alloc_gib=max(v['peak_alloc_gib'] for v in info),peak_reserved_gib=max(v['peak_reserved_gib'] for v in info),
          minimum_free_gib=min(v['min_free_gib'] for v in info),max_data_wait=max(v['data_wait_fraction'] for v in info),ranks=info)
        save(root/'done.json',report)
        print('complete',report)
    dist.barrier()

def main():
    cfg=read(sys.argv[1])
    stage=cfg['stage']
    assert os.getenv('TMUX') and read(C/'gate0.json')['status']=='PASS' and read(C/'step0_parity.json')['status']=='PASS'
    if stage=='P2': assert read(C/'p2_gate.json')['status']=='PASS'
    if not cfg['dry']:
        test=read(C/f'{stage}_dry.json')
        assert test['step']==50 and test['minimum_free_gib']>=4 and test['max_data_wait']<.05
        assert all(cfg[key]==test['config'][key] for key in ('micro','recompute','graph_train','workers','source'))
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8 and rank==int(os.environ['RANK'])
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in range(8)]
    require(rank,rank)
    dev=torch.device('cuda',rank)
    configure()
    stream=torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=5))
        run(cfg,dev,rank)
        dist.destroy_process_group()

if __name__=='__main__': main()

