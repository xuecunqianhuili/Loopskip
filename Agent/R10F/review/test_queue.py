from common import *
from wavequeue import Locality
from collections import deque
import random
rng=random.Random(42)
waves=read(OUT/'plans/waves.json')['protocol']['waves']
assert len(waves)==500 and [w['wave'] for w in waves]==list(range(500))
nrun=nassign=0
for n in range(1,12):
 for removed in [0,15,81,411,499]:
  for i in range(4):
   expected=sorted(rng.sample(range(500),500-removed))
   queue=deque(expected);active={str(j):'loading' for j in range(n)}
   local=Locality(waves);finished=[];count=0
   while queue:
    k=rng.choice(list(active));count+=1
    w=local.pop(k,queue,active)
    if w is None:
     del active[k]
     assert active
     continue
    assert w not in finished and len(waves[w]['slots'])==4
    if i==3 and rng.random()<.05 and len(active)>1:
     del active[k]
     queue.appendleft(w)
    else:
     finished.append(w)
     active[k]=w
   assert sorted(finished)==expected
   nrun+=1;nassign+=count
obj=dict(status='PASS',random_seed=42,tests=nrun,queue_events=nassign,workers=[1,11],missing=[0,15,81,411,499],with_requeue=True,code=digest(OUT/'src/wavequeue.py'),launcher=digest(OUT/'src/dynpool.py'))
print(obj);save(C/'wave_queue.json',obj)
