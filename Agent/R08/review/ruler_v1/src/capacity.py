import gc,os,time
import torch
from common import *
from devices import require,now
from data08 import Frames,transfer
from model08 import load

def configure():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()

def attempt(net,ds,ctx,mb,ck):
    net.video.use_gradient_checkpointing=True
    net.checkpoint_stride=ck
    batch=transfer(ds[0,list(range(mb))],ctx,'cuda')
    ps=list(net.parameters())
    # Reserve space for DDP buckets, Adam moments, rank 0 EMA and NCCL.
    reserve=torch.empty(sum(x.numel() for x in ps)*4+192*1024**2,device='cuda',dtype=torch.float32)
    for j in range(3):
        net.zero_grad(set_to_none=False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,stats=net(batch)
        (loss/mb).backward()
        missing=[k for k,p in net.named_parameters() if p.grad is None]
        assert not missing,missing
        grad=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True,foreach=True)
        assert torch.isfinite(stats).all() and grad.item()>0
        torch.cuda.synchronize()
        if not j: start=time.monotonic()
    return dict(micro=mb,recompute=True,checkpoint_stride=ck,sec=(time.monotonic()-start)/2,loss=loss.item()/mb,
        peak=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30,
        free=torch.cuda.mem_get_info()[0]/2**30)

if __name__=='__main__':
    assert os.getenv('TMUX') and read(C/'gate0.json')['status']=='PASS'
    idx=int(os.environ['R08_GPU'])
    require(idx)
    configure()
    torch.manual_seed(SEED)
    net=load('cuda').train()
    ds=Frames()
    ctx=ds.context('cuda')
    log=dict(start=now(),physical=idx,runs=[])
    for mb in [16,8,4]:
        for ck in [3,1]:
            net.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                r=attempt(net,ds,ctx,mb,ck)
                r['fit']=r['free']>=4
            except torch.cuda.OutOfMemoryError as exc:
                r=dict(micro=mb,recompute=True,checkpoint_stride=ck,fit=False,error=str(exc))
            print(r,flush=True)
            log['runs'].append(r)
            save(C/'capacity.json',log)
            if r['fit']: sys.exit(0)
    raise RuntimeError('no fitting microbatch')
