"""Additional single-seed check. Only complete published groups are accepted here."""
from common import *
from collections import Counter
import math,sys
import numpy as np
def compare(seed):
    assert seed in (42,43)
    records=[]
    first={}
    for model in ('C3','C6'):
        case=f'{model}_{seed}'
        folder=OUT/'results'/case;rec=read(folder/'run.json')
        assert rec['noise_seed']==seed and rec['model']==model
        assert rec['episodes']==2000 and rec['waves']==500
        assert rec['episodes_sha256']==digest(folder/'episodes.jsonl')
        keys={}
        for line in (folder/'episodes.jsonl').open():
            row=json.loads(line);key=(row['suite'],row['task_id'],row['episode'])
            assert key not in keys
            anchor=[row[k] for k in ('initial_state','initial_state_sha256','first_frame_sha256','gpu','uuid','egl','worker','wave','slot','protocol_sha256','topology_sha256','noise_sha256','env_seed')]
            assert first.setdefault(key,anchor)==anchor
            assert type(row['success']) is bool
            keys[key]=int(row['success'])
        assert set(keys)=={(s,t,i) for s in SUITES for t in range(10) for i in range(50)}
        records.append(keys)
    a,b=records
    bytask=np.array([[b[s,t,i]-a[s,t,i] for i in range(50)] for s in SUITES for t in range(10)])
    rng=np.random.default_rng(42)
    diffs=np.zeros(10000,dtype=int)
    for t in range(40):diffs+=bytask[t,rng.integers(0,50,size=(10000,50))].sum(axis=1)
    w,l=(int(np.count_nonzero(bytask==i)) for i in [1,-1])
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    result=dict(seed=seed,pairs=2000,C3=sum(a.values()),C6=sum(b.values()),W=w,L=l,p=p,net=w-l,
        interval_pp=np.percentile(diffs/20,[2.5,97.5]).tolist(),counts_by_suite=[[sum(x[k] for k in x if k[0]==s) for s in SUITES] for x in (a,b)])
    assert result['C6']-result['C3']==w-l
    save(C/f'pair_review_{seed}.json',result)
    print(result)
if __name__=='__main__':compare(int(sys.argv[1]))
