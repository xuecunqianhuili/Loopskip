"""R17 immutable evidence and the unmodified R14C logical schedule. CPU-only."""
from protocol09 import *
from devices import occupancy,env_for,require,rendering,now
from itertools import combinations
from collections import Counter
import math

D=Path(__file__).resolve().parents[1]
assert D.name=='R21C' and Path.cwd()==D
BASE14=D.parent/'R14C'
LOGS=D/'logs'
W=read(BASE14/'plans/waves.json')
P=W['protocol']
REPEATS=P['repeat']
assert canonical(P)==W['protocol_sha256']=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
assert P['repeat']==[62*i for i in IDS] and P['commit']==COMMIT
assert P['settling']==SETTLING_STEPS==30 and P['horizon_limits']==MAX_STEPS
assert canonical(P['topology'])==W['topology_sha256']
PATHS=[()]+list(combinations(range(1,7),3))
PHYS=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]

def slots(u):
    assert tuple(u) in PATHS
    return [[0,1,2]+[b+2 for b in u]+list(range(21,30)),
            [0,1,2]+[b+2 for b in range(1,7) if b not in u]+list(range(9,30))]

LOGICAL=list(map(slots,PATHS))
for a,b in LOGICAL:
    assert (len(a),len(b)) in ((12,30),(15,27))
    assert a==sorted(set(a)) and b==sorted(set(b)) and set(range(9,30))<=set(b)
    assert Counter(a+b)==Counter(sum(LOGICAL[0],[]))
    assert Counter((k-3)%6+1 for k in a+b if 3<=k<27)==Counter({j:5 for j in range(1,7)})
assert LOGICAL[:2]==[read(BASE14/'plans/paths.json')[k]['steps_slots'] for k in ('P42','BS2-42')]

def region(stage):
    assert stage in ('smoke','formal','repeatA','repeatB')
    return D/'run/smoke' if stage=='smoke' else D


def make(stage='formal'):
    return read(D/'plans/deployment.json')['signature']
