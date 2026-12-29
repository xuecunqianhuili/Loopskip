"""Review both engineering traces without importing a model or touching a GPU."""
from pathlib import Path
import hashlib, json
from collections import Counter

ROOT = Path(__file__).resolve().parent
A = ROOT.parents[1]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def digest(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(domain, e, dim):
    path=ROOT/(domain+'.json')
    r=json.loads(path.read_bytes())
    require(r['domain']==domain and r['status']=='CPU_ONLY' and r['passed'] and not r['scored'] and
            not r['accepted_as_gpu_gate'] and r['device']=='cpu','scope')
    require(r['source_sha256']==sha(A/'src/paths19.py'),'path executor changed')
    weights=json.loads((A/'signatures/weights.json').read_bytes())['domains']
    require(weights[domain]==r['model'],'wrong official E')
    require([r[k] for k in ('H','E','N','B','d','seed')]==[32,e,2,1,0.5,42],'settings')
    require(r['action_noise']['shape']==[1,32,dim] and r['action_noise']['dtype']=='torch.float32','noise')
    ranges={'F60':[list(range(30))]*2,
            'U36':[list(range(3))+list(range(15,30))]*2,
            'P42':[list(range(3))+list(range(21,30)),list(range(30))],
            'BS2-42':[list(range(6))+list(range(21,30)),list(range(3))+list(range(6,30))]}
    physical=list(range(3))+list(range(3,9))*4+[9,10,11]
    require(set(r['paths'])==set(ranges),'four fixed routes')
    for key, slots in ranges.items():
        case=r['paths'][key]
        ev=case['evidence']
        require(case['byte_equal'] and case['checksums']['explicit']==case['checksums']['traversal']==digest(ev),key+' equality')
        require(ev['prefills']==1 and ev['visual_physical']==physical,'full vision')
        require(ev['real_reads']==[[[j,physical[j]] for j in row] for row in slots],key+' slots')
        require(ev['schedule']==dict(times=[1000.,500.],deltas=[-.5,-.5]),'Euler schedule')
        tensors=ev['tensors']
        require(tensors['noise']==r['action_noise'],'noise digest')
        require(all(tensors[f'{name}_{i}']['shape']==[1,32,dim] for i in (0,1) for name in ('velocity','update')),key+' solver')
        require(ev['physical']['shape']==[32,dim],'denormalized chunk')
        if domain=='robotwin':
            require(ev['commands']['shape']==[24,14],'Twin controls')
        else:
            require({k:v['shape'] for k,v in ev['commands'].items()} ==
                    {'action.'+k:[1,12,n] for k,n in [('left_arm',7),('right_arm',7),('left_hand',6),('right_hand',6),('waist',3)]},'GR1 controls')
        counts=Counter(physical[j] for stage in slots for j in stage)
        require([counts[k] for k in range(3,9)] == case['core_calls'],'physical counts')
    print(domain,sha(path),'4/4 CPU paths passed, unscored')

if __name__=='__main__':
    validate('robotwin',24,14)
    validate('robocasa_gr1',12,29)
