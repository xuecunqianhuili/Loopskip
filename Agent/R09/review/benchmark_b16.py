"""R09 single-device capacity check on a shared A800. No parameter updates."""
from common import *
from devices import require, env_for, occupancy, now, MAP
import subprocess, statistics, time

def run():
    import torch
    from policy09 import Experiment
    from sampling09 import Sampler
    from gates09 import amp
    from state09 import hashstate
    idx=int(os.environ['R08_GPU'])
    before=occupancy(idx)
    assert idx!=6 and before['available_mib']>22*1024
    require(idx)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    dev=torch.device('cuda',0)
    print(now(),before,flush=True)
    net=Experiment().to(dev).train()
    net.check()
    assert all(p.dtype==torch.float32 for p in net.parameters())
    s=Sampler(dev)
    output=OUT/'review'/f'capacity_b16_{os.getpid()}.json'
    data=dict(status='RUNNING',start=now(),device=before,production_optimizer_steps=0,
        uncalibrated_coefficient=1.,adapter_parameters=sum(x.numel() for x in net.lora.values()),
        batch=16,torch=str(torch.__version__),amp='BF16',weights='FP32',base=BASE_SHA,
        shared=True,ddp=False,scope='B16 data load, full forward, backward; no optimizer, no DDP',
        allocator_cap_GiB=torch.cuda.get_per_process_memory_fraction()*torch.cuda.get_device_properties(0).total_memory/2**30,
        script_sha256=digest(Path(__file__)),groups={})
    initial=hashstate([net.lora,net.head.state_dict()])
    for arm in ('C','F'):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        records=[]
        for step in range(1,5):
            torch.cuda.synchronize()
            tic=time.perf_counter()
            n,nf=s.counts(step)
            b=s.batch(step,0)
            with amp(dev):main,aux,parts=net(b,arm,1.)
            (main*(8/n)+aux*(8/nf)).backward()
            torch.cuda.synchronize()
            sec=time.perf_counter()-tic
            assert all((x.grad is not None)==x.requires_grad for x in net.parameters())
            def norm(ps):
                z=torch.stack([x.grad.float().norm() for x in ps]).norm()
                assert torch.isfinite(z) and z>0
                return z.item()
            row=dict(step=step,warmup=step==1,seconds=sec,main_sum=main.item(),future_sum=aux.item(),
                active=int(b['valid'].sum()),future_valid=int(b['future_mask'].sum()),
                grad_lora=norm(net.lora.values()),grad_head=norm(net.head.parameters()),
                alloc_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                free_GiB=torch.cuda.mem_get_info()[0]/2**30)
            print(now(),arm,row,flush=True)
            records.append(row)
            net.zero_grad(set_to_none=True)
            del b,main,aux,parts
        seconds=[r['seconds'] for r in records[1:]]
        result=dict(median_s=statistics.median(seconds),mean_s=statistics.mean(seconds),
            peak_alloc_GiB=max(v['alloc_GiB'] for v in records),peak_reserved_GiB=max(v['reserved_GiB'] for v in records))
        print(arm,result,flush=True)
        data['groups'][arm]=dict(**result,records=records)
        save(output,data)
    assert initial==hashstate([net.lora,net.head.state_dict()])
    c,f=[data['groups'][arm]['records'] for arm in ('C','F')]
    assert all(a[k]==b[k] for a,b in zip(c,f) for k in ('active','future_valid','main_sum','future_sum','grad_head'))
    assert all(a['grad_lora']!=b['grad_lora'] for a,b in zip(c,f))
    data.update(status='PASS',no_updates_verified=True,end=now(),final_free_GiB=torch.cuda.mem_get_info()[0]/2**30)
    save(output,data)
    print(output,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1: run()
    else:
        allowed=[0,1,2,3,4,5]
        free={i:occupancy(i).get('available_mib',0) for i in allowed}
        idx=2 if free[2]>=22*1024 else max(allowed,key=free.get)
        assert free[idx]>=22*1024
        env=env_for([idx])
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'worker'],env=env,start_new_session=True,check=True)
