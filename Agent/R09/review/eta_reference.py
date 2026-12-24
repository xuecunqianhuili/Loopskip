"""Prior R08 time measurements only. No inference speedup assumptions from parameter count."""
from common import *
from protocol09 import build
from history09 import HIST,key
from devices import now
from collections import Counter
history=read(R08/f'logs/eval_{HIST}_times.json')
train=read(R08/'checks/train_done.json')
jobs=read(R08/f'plans/{HIST}.json')['jobs']
counts={}
for j in jobs:
    s,t=j['suite'],j['task']
    for e in read(R08/f'results/{HIST}/{s}/task{t:02d}.json')['episodes']:
        counts[s,t,e['episode']]=(e['steps']+7)//8
assert len(counts)==2000
_,waves,rep=build(list(range(8)))
work=Counter()
for w in waves:
    work[w['gpu']]+=max(counts[key(x)] for x in w['slots'])
result=dict(scope='Historical R08 measurements and budget arithmetic only. No R09 formal timing yet.',
     train_R08_8gpu_h=train['elapsed']/3600,optimizer_s=train['elapsed']/65100,
     two_arm_h_at_historical_rate=train['elapsed']/65100*(2*STEPS)/3600,
     eval_8gpu_case_minutes=(history['ended']-history['started'])/60,
     six_case_h_at_historical_rate=(history['ended']-history['started'])/600,
     historical_requests=sum(counts.values()),historical_asynchronous_batches=read(C/'r08_eval_audit.json')['batches'],
     synchronous_if_historical_lengths=dict(total_batches=sum(work.values()),by_worker=work,
         padding_fraction=1-sum(counts.values())/(4*sum(work.values()))),
     caveats=['R09 adds auxiliary action paths and freezes video parameters','synchronous B4 waves differ from historical asynchronous scheduling',
         'wait, gates, self-tests, restarts, B1 and review are extra','no reliable release time from the host'])
save(OUT/'review/eta_reference.json',result)
print(result)
