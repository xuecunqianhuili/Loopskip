"""C3 observation-only continuation while waiting for an accepted M1. No action paths."""
from base12 import *
from protocol12 import get_spec,state11
from resources12 import guard
from shards12 import *
import sys
def gaps(spec):
    d=table(spec,False)
    d.update(table(spec,False,'vision_preparation'))
    return list(ranges(spec,d))
def go(version,i):
    spec=get_spec(version)
    assert spec['model']=='C3'
    from pair12 import Runner,Input,make_policy
    import torch
    with lock(f'runtime/gpu-{i}.lock'):
        runner=Runner(make_policy(spec,i),Input())
        for split,a,b in gaps(spec):
            try:
                with lock(f'runtime/observation-{split}-{a}.lock'):
                    if (split,a) in table(spec,False,'vision_preparation'):continue
                    out=[];t=time.time()
                    for j in range(a,b):
                        if not state11().get('pending') or guard(i) or torch.cuda.mem_get_info()[0]<16500*2**20:break
                        rows=runner.obs.batches[split][j]
                        out.append((rows,runner.batch(rows,'')))
                    if out:commit(spec,split,a,out,'',i,t,'vision_preparation')
                    if len(out)!=b-a:return
            except BlockingIOError:continue
if __name__=='__main__':go(sys.argv[1],int(sys.argv[2]))
