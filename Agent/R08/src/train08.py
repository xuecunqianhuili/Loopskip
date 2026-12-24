"""H8/E8 training entry. Fresh process groups for dry, save, reload and formal."""
import math,contextlib,csv,time,random,datetime
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from common import *
from state08 import (LATEST,TEST,state,publish,read_training,validate,restore_curve,rng_state,set_rng,milestones)
from devices import require,now,MAP
from model08 import load,evaluation_payload
from data08 import Frames,transfer
from capacity import configure
from probe08 import probe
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


class Schedule:
    def __init__(self,opt):
        self.opt=opt
        self.step=0
    def update(self,step):
        assert step==self.step+1
        self.step=step
        f=step/WARM if step<=WARM else .01+.495*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM)))
        for peak,group in zip((1e-4,2e-5),self.opt.param_groups,strict=True):
            group['lr']=f*peak
        return self.rates()
    def rates(self):
        return [g['lr'] for g in self.opt.param_groups]
    def state_dict(self):
        return dict(step=self.step,lr=self.rates(),warmup=WARM,total=STEPS,floor=.01)
    def load_state_dict(self,d):
        self.step=d['step']
        assert self.state_dict()==d

def ema_hash(x):
    h=hashlib.sha256()
    for k,v in x.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def run(cfg,mode,dev,rank):
    mb=cfg['micro']
    acc=16//mb
    assert acc*mb*8==128
    full=mode=='train'
    goal={'dry':50,'save':10,'reload':15,'train':STEPS}[mode]
    root=OUT if full else TEST
    path=LATEST if full else TEST/'restart.pt'
    log=root/('train_metrics.csv' if full else f'{mode}.csv')
    torch.manual_seed(SEED)
    net=load(dev).train()
    net.video.use_gradient_checkpointing=cfg['use_gradient_checkpointing']
    net.checkpoint_stride=cfg['checkpoint_stride']
    assert net.video.use_gradient_checkpointing and cfg['recompute'] and net.checkpoint_stride in (1,3)
    runner=DDP(net,device_ids=[rank],find_unused_parameters=False,gradient_as_bucket_view=True,
               broadcast_buffers=False,bucket_cap_mb=32)
    named=dict(net.named_parameters())
    ps=list(named.values())
    assert all(p.requires_grad for p in ps)
    groups=[dict(params=[p for k,p in named.items() if k.startswith('mot.mixtures.video.')==is_video])
            for is_video in (False,True)]
    opt=torch.optim.AdamW(groups,lr=0.,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
    sched=Schedule(opt)
    ema={k:p.detach().clone() for k,p in named.items()} if rank==0 else {}
    ema_values=list(ema.values())
    random.seed(SEED+rank)
    np.random.seed(SEED+rank)
    torch.manual_seed(SEED+rank)
    start=0
    prior=0.
    ds=Frames()
    text=ds.context(dev)
    if mode=='reload' or (full and path.exists()):
        raw=read_training(path,cfg)
        start=raw['step']
        prior=raw['elapsed']
        net.load_state_dict(raw['model_state_dict'],strict=True)
        opt.load_state_dict(raw['optimizer_state_dict'])
        sched.load_state_dict(raw['scheduler_state_dict'])
        for k,p in ema.items():
            p.copy_(raw['ema_state_dict'][k])
        set_rng(raw['rng_states'][rank])
        if mode=='reload' and rank==0:
            info=read(TEST/'save_done.json')
            assert info['pid']!=os.getpid() and info['step']==start==10
            assert info['lr']==sched.rates() and ema_hash(ema)==info['ema_sha256']
            assert all(torch.equal(p.cpu(),raw['ema_state_dict'][k]) for k,p in ema.items())
            try: validate(dict(raw,stats_sha256='0'*64),cfg)
            except ValueError as e: assert 'stats_sha256' in str(e)
            else: raise RuntimeError('bad stats passed')
            save(TEST/'reloaded.json',dict(pid=os.getpid(),saved_pid=info['pid'],step=start,lr=sched.rates(),
                step_error=0,lr_error=0,ema_max_abs_error=0,stats_rejected=True,fields=sorted(raw)))
        del raw
    if full and rank==0:
        restore_curve(log,start)
    if not full and rank==0: assert not log.exists()
    dist.barrier()
    sampler=Batches(rank,mb,start,goal)
    loader=torch.utils.data.DataLoader(ds,batch_size=None,sampler=sampler,num_workers=cfg['workers'],
        pin_memory=True,prefetch_factor=4,persistent_workers=True,multiprocessing_context='forkserver',
        generator=torch.Generator().manual_seed(SEED))
    iterator=iter(loader)
    torch.cuda.empty_cache()
    metrics=torch.zeros(5,device=dev)
    dist.barrier()
    started=time.monotonic()
    if rank==0:
        print('start',now(),mode,cfg,'step',start,flush=True)
    waiting=0.
    free=torch.cuda.mem_get_info()[0]/2**30
    def extras(step):
        if rank==0 and full and step and step%(PER_EPOCH*5)==0:
            ep=step//PER_EPOCH
            milestones(ema,step)
            p=OUT/'probes_convergence.json'
            if not p.exists() or str(ep) not in read(p)['epochs']:
                probe(net,ema,ds,text,dev,ep)
        dist.barrier()
    extras(start)

    def checkpoint_state(step):
        states=[None]*8
        dist.all_gather_object(states,rng_state())
        if rank==0:
            print(now(),'saving',step,flush=True)
            obj=state(net,ema,opt,sched,step,states,cfg,prior+time.monotonic()-started)
            entry=publish(path,obj,trial=not full)
            saved=read_training(path,cfg)
            assert saved['step']==step
            if not full:
                assert ema_hash(saved['ema_state_dict'])==ema_hash(ema)
                assert digest(path)==entry['sha256']
            print(now(),'saved',entry,flush=True)
        extras(step)

    history=[]
    for step in range(start+1,goal+1):
        tick=time.monotonic()
        j=step-start
        n=min(128,SIZE-128*((step-1)%PER_EPOCH))
        rates=sched.update(step)
        metrics.zero_()
        for part in range(acc):
            before=time.monotonic()
            cpu=next(iterator)
            waiting+=time.monotonic()-before
            b=transfer(cpu,text,dev)
            sync=part+1==acc
            with contextlib.nullcontext() if sync else runner.no_sync():
                assert runner.require_backward_grad_sync==sync
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,stats=runner(b)
                (loss*(8/n)).backward()
            metrics.add_(stats)
            del b,cpu,loss,stats
        if j==1:
            missing=[k for k,p in named.items() if p.grad is None]
            assert not missing,missing
            if rank==0:
                grads={k:p.grad.norm().item() for k,p in named.items()}
                save((C if full else TEST)/f'{mode}_gradient.json',dict(norms=grads,
                    use_gradient_checkpointing=net.video.use_gradient_checkpointing,
                    visual_checkpoint_slots=list(range(net.checkpoint_stride,31,net.checkpoint_stride)),
                    bf16=True,sdpa=True,tf32=torch.backends.cuda.matmul.allow_tf32,adamw_fused=opt.defaults['fused'],
                    find_unused_parameters=runner.find_unused_parameters,gradient_as_bucket_view=runner.gradient_as_bucket_view,
                    no_sync_microbatches=acc-1))
                for prefix in ('mot.mixtures.action.','mot.mixtures.video.','proprio_encoder.','step_condition.'):
                    assert any(g>0 for k,g in grads.items() if k.startswith(prefix))
        grad=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True,foreach=True)
        dist.all_reduce(metrics)
        total,fm,sc,nfm,nsc=metrics.tolist()
        assert nfm+nsc==n and nfm>0 and nsc>0 and all(math.isfinite(x) for x in (total,fm,sc))
        if mode=='dry' and step in (2,25,50):
            sample=torch.stack([p.grad.norm() for p in ps])
            rows=[torch.empty_like(sample) for _ in range(8)]
            dist.all_gather(rows,sample)
            assert (torch.stack(rows)-sample).abs().max().item()<1e-6
        opt.step()
        if rank==0:
            with torch.no_grad():
                torch._foreach_lerp_(ema_values,ps,1-min(.999,(step-1)/(step+9)))
        runner.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        free=min(free,torch.cuda.mem_get_info()[0]/2**30)
        sec=time.monotonic()-tick
        history.append(sec)
        if rank==0:
            row=dict(step=step,epoch=(step-1)//PER_EPOCH+1,lr_action=rates[0],lr_video=rates[1],
                     loss_total=total/n,loss_fm=fm/nfm,loss_sc=sc/nsc,grad_norm=grad.item(),step_sec=sec)
            with log.open('a') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if not f.tell(): writer.writeheader()
                writer.writerow(row)
            if j<=50 or step%10==0 or step%PER_EPOCH==0 or step==goal:
                speed=float(np.mean(history[-200:]))
                info=dict(row,utc=now(),elapsed=prior+time.monotonic()-started,valid=n,
                          min_free_gib=free,steps_s=1/speed,eta_s=speed*(goal-step),waiting=waiting)
                save((LOG if full else TEST)/f'{mode}_live.json',info)
                print(now(),mode,step,'loss',round(total/n,6),'gradient',round(grad.item(),5),
                      's/step',round(speed,3),'free GiB',round(free,2),flush=True)
        if j==5:
            warm=time.monotonic()
            wait0=waiting
        if (full and (step%1000==0 or step%PER_EPOCH==0)) or (mode=='save' and step==10):
            checkpoint_state(step)
    elapsed=time.monotonic()-started+prior
    if mode=='dry':
        span=time.monotonic()-warm
        row=dict(rank=rank,sec_step=span/45,data_wait_fraction=(waiting-wait0)/span,overall_wait=waiting/elapsed,
            min_free_gib=free,peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        rows=[None]*8
        dist.all_gather_object(rows,row)
    if rank==0:
        result=dict(config=cfg,pid=os.getpid(),step=goal,started_step=start,elapsed=elapsed,ended=now(),lr=sched.rates())
        if mode=='dry':
            speed=max(x['sec_step'] for x in rows)
            result.update(ranks=rows,sec_step=speed,steps_s=1/speed,eta_train_h=speed*STEPS/3600,
                peak_alloc_gib=max(x['peak_alloc_gib'] for x in rows),peak_reserved_gib=max(x['peak_reserved_gib'] for x in rows),
                minimum_free_gib=min(x['min_free_gib'] for x in rows),max_data_wait=max(x['data_wait_fraction'] for x in rows))
        if mode=='save':
            result['ema_sha256']=ema_hash(ema)
        if mode=='reload':
            publish(TEST/'ema.pt',evaluation_payload(ema,goal),trial=True)
        save((C if full else TEST)/f'{mode}_done.json',result)
        print('complete',result,flush=True)
    dist.barrier()

if __name__=='__main__':
    mode=sys.argv[1]
    assert os.getenv('TMUX') and read(C/'gate0.json')['status']=='PASS'
    cfg=read(C/'training_config.json')
    assert cfg['source']==OFFICIAL_SHA and cfg['stats_sha256']==OFFICIAL_STATS_SHA
    if mode=='train':
        gate=read(C/'checkpoint_gate.json')
        assert gate['status']=='PASS' and gate['dry']['config']==cfg
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8 and rank==int(os.environ['RANK'])
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[MAP[i]['visible'] for i in range(8)]
    require(rank,rank)
    configure()
    dev=torch.device('cuda',rank)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=15))
    try: run(cfg,mode,dev,rank)
    finally: dist.destroy_process_group()
