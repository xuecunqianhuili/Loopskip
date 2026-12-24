"""Two-rank allocator and empty-rank check. No optimizer, no calibration, no train step."""
from common import *
from devices import env_for,occupancy,require,now
import subprocess,socket

def launch():
    ids=[0,1]
    assert min(occupancy(i)['available_mib'] for i in ids)>24*1024
    env=env_for(ids)
    with socket.socket() as a,socket.socket() as b:
        for sock in (a,b):sock.bind(('127.0.0.1',0))
        port=a.getsockname()[1]
        env.update(NCCL_RAS_ADDR=f'127.0.0.1:{b.getsockname()[1]}',NCCL_DEBUG='WARN',NCCL_ALGO='Ring',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    cmd=[sys.executable,'-m','torch.distributed.run','--nproc_per_node=2','--master_addr=127.0.0.1',
         f'--master_port={port}','--max_restarts=0',str(Path(__file__).resolve()),'worker']
    print(now(),cmd)
    subprocess.run(cmd,env=env,start_new_session=True,check=True)

def run():
    from train09 import torch,DDP,Experiment,Sampler,amp,dist,gather,hashstate
    import datetime,time
    rank=int(os.environ['LOCAL_RANK'])
    dev=torch.device('cuda',rank)
    require(rank,rank)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=3))
    try:
        torch.manual_seed(42)
        net=Experiment().to(dev).train()
        s=Sampler(dev)
        runner=DDP(net,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=32)
        initial=hashstate([net.lora,net.head.state_dict()])
        out=[]
        for arm in ('C','F'):
            for t in (1,2,3,4,2170):
                lane=rank if t!=2170 else 6*rank
                dist.barrier()
                torch.cuda.synchronize()
                tic=time.monotonic()
                b=s.batch(t,lane)
                with amp(dev):m,f,st=runner(b,arm,.375)
                (m/16+f/16).backward()
                torch.cuda.synchronize()
                elapsed=time.monotonic()-tic
                assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
                if t==2170 and rank==1:assert not b['valid'].any() and not b['future_mask'].any() and m.item()==0 and f.item()==0
                g=hashstate([p.grad for p in net.parameters() if p.requires_grad])
                rec=dict(gradient=g,sec=elapsed,arm=arm,step=t,lane=lane,active=int(b['valid'].sum()),future=int(b['future_mask'].sum()),
                         allocated=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30,
                         free=torch.cuda.mem_get_info()[0]/2**30,rank=rank)
                group=gather(rec,2)
                assert group[0]['gradient']==group[1]['gradient']
                if rank==0:print(now(),arm,t,max(r['reserved'] for r in group),max(r['sec'] for r in group))
                out.append(group)
                net.zero_grad(set_to_none=True)
                del b,m,f,st
        assert hashstate([net.lora,net.head.state_dict()])==initial
        if rank==0:save(OUT/'review/ddp_alloc09.json',dict(status='PASS',scope='2xB16 NCCL forward/backward only, uncalibrated test coefficient .375, no updates',records=out,source=digest(Path(__file__)),model=digest(OUT/'src/policy09.py')))
    finally:dist.destroy_process_group()
if __name__=='__main__':
    run() if len(sys.argv)>1 else launch()
