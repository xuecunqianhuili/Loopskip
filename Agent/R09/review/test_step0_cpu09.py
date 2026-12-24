"""Supplemental R08/B0/C/F native path test, CPU FP32. Never publishes a GPU gate."""
from deploy09 import *
from policy09 import assign,inject,factors,adapters,INIT
import time,gc
def main():
    sys.addaudithook(deny)
    from native08 import Resident as Native
    from inference import Resident
    start=time.monotonic()
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and digest(BASE)==BASE_SHA
    ref=hashes(trace(Native('native',BASE,8,8,5,device='cpu')))
    gc.collect()
    print('reference',time.monotonic()-start)
    p=Resident('R09',BASE,8,8,5,device='cpu')
    assert hashes(trace(p))==ref
    print('B0',time.monotonic()-start)
    action=p.net.student_action
    inject(action);action.eval()
    groups={}
    for tag in ('C','F'):
        state=torch.load(INIT.with_name('init_'+tag+'.pt'),weights_only=True)
        assign(factors(action),state['lora'])
        for m in adapters(action).values():m.count=0
        got=hashes(trace(p))
        assert got==ref
        counts={k:v.count for k,v in adapters(action).items()}
        assert set(counts.values())=={60}
        groups[tag]=dict(calls=counts,per_velocity=4,bitwise=True)
        print(tag,time.monotonic()-start)
    assert not torch.cuda.is_initialized()
    save(C/'cpu_step0.json',dict(status='PASS',scope='Supplemental CPU FP32 only',hashes=ref,groups=groups,active=[4,3,1],
        labels_denied=True,elapsed=time.monotonic()-start))
if __name__=='__main__':main()
