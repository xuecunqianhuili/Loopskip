"""Memory sizing on the least free card. No persistent parameter updates."""
import os,gc,sys,time,json
import torch
from common import *
from devices import require,now
from data06 import Frames,transfer
from model06 import load_model,counts

def configure():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()

def fake(step,net,b,ps):
    net.zero_grad(set_to_none=False)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss,_=net(b)
    (loss/len(b['action'])).backward()
    torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
    return loss.item()

def attempt(net,data,ctx,mb,ckpt,stage):
    net.recompute=ckpt
    batch=transfer(data[0,list(range(mb))],ctx,'cuda')
    ps=list(net.params().values())
    # Bound persistent overhead for DDP gradients and buckets, optimizer moments and EMA.
    pad=torch.empty(sum(x.numel() for x in ps)*4+128*1024**2,device='cuda',dtype=torch.float32)
    torch.cuda.synchronize()
    start=time.time()
    for i in range(3):
        loss=fake(i,net,batch,ps)
        if i==0: start=time.time()
    return dict(micro=mb,recompute=ckpt,elapsed_per_micro=(time.time()-start)/2,loss_sum=loss,
                peak=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30,free=torch.cuda.mem_get_info()[0]/2**30)

def test(stage):
    assert os.getenv("TMUX") and read(C/'step0_parity.json')['status']=='PASS'
    if stage=='P2': assert read(C/'p2_gate.json')['status']=='PASS'
    idx=int(os.environ['R06_GPU'])
    require(idx);configure()
    gb=torch.cuda.mem_get_info()[0]/2**30
    torch.manual_seed(SEED)
    net=load_model('P0' if stage=='P1' else base(),'cuda').adapters(stage).train()
    ds=Frames();ctx=ds.context('cuda')
    log=dict(start=now(),physical=idx,free_at_entry_gib=gb,stage=stage,counts=counts(net),runs=[])
    print(log)
    for mb,ck in ([(16,False),(16,True),(8,False),(8,True),(4,False),(4,True),(2,True)] if stage=='P1' else [(16,False),(8,False),(4,False)]):
        net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            r=attempt(net,ds,ctx,mb,ck,stage)
            r['fit']=r['free']>=4
        except torch.cuda.OutOfMemoryError as e:
            r=dict(micro=mb,recompute=ck,fit=False,error=str(e),peak=torch.cuda.max_memory_allocated()/2**30)
        print(r,flush=True)
        log['runs'].append(r)
        save(C/f'{stage}_sizing.json',log)
        if r['fit']: break
    assert log['runs'][-1]['fit']

if __name__=='__main__': test(sys.argv[1])
