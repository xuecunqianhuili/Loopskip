"""GPU B16 bitwise audit of checkpoint-off and checkpoint-on without an optimizer."""
from common import *
from devices import env_for,occupancy,require,now
import subprocess
def test():
    from gates09 import hashstate,amp
    from policy09 import Experiment,adapters
    from sampling09 import Sampler
    import torch,gc,time,statistics
    require(int(os.environ['R08_GPU']))
    dev=torch.device('cuda',0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    net=Experiment().to(dev).train()
    s=Sampler(dev)
    m=net.policy.action
    assert m.use_gradient_checkpointing
    counter=[0]
    original=net.policy.mot._mixed_attention
    def measured(*args,**kwargs):
        counter[0]+=1
        return original(*args,**kwargs)
    net.policy.mot._mixed_attention=measured
    out=dict(started=now(),policy=digest(OUT/'src/policy09.py'),device=os.environ['CUDA_VISIBLE_DEVICES'],
        script=digest(Path(__file__)),updates=0,scope='sandbox only, same fixed FP32 VJP test multiplier=0.375, no calibration',arms={})
    b=s.batch(1,0)
    for arm in ['C','F']:
        ref=None
        rows=[]
        for enabled in [False,True]:
            m.use_gradient_checkpointing=enabled
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for a in adapters(m).values():a.count=0
            tr={}
            with amp(dev): main,aux,parts=net(b,arm,.375,tr)
            start=counter[0]
            (main/16+aux/15).backward()
            replay=counter[0]-start
            torch.cuda.synchronize()
            calls=set(k.count for k in adapters(m).values())
            assert calls=={16}
            assert replay==((27 if arm=='C' else 51) if enabled else 0),replay
            d=dict(grad_lora=hashstate([x.grad for x in net.lora.values()]),grad_head=hashstate([x.grad for x in net.head.parameters()]),
                   main=hashstate(main),future=hashstate(aux),h4=hashstate(tr['h4']),pred=hashstate(tr['pred']),sc=hashstate(tr['sc']),fm=hashstate(tr['fm']))
            if ref is not None:assert ref==d,(ref,d)
            ref=d
            del tr,main,aux,parts
            net.zero_grad(set_to_none=True)
            rows.append(dict(checkpointing=enabled,hashes=d,peak_reserved=torch.cuda.max_memory_reserved()/2**30,
                             allocated=torch.cuda.max_memory_allocated()/2**30,attention_replays=replay,calls_including_replay=sorted(calls)))
            print(now(),arm,enabled,rows[-1]['peak_reserved'],calls)
        out['arms'][arm]=rows
    out.update(status='PASS',end=now())
    save(C/'recompute_parity.json',out)
if __name__=='__main__':
    if len(sys.argv)==1:
        gpu=0
        assert occupancy(gpu)['available_mib']>=20*1024
        env=env_for([gpu])
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'run'],check=True,env=env,start_new_session=True)
    else:test()
