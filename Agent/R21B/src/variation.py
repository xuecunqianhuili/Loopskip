"""Describe observed tier decisions at equal task and equal replan index. No success labels."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,json
from evalproto import read,canonical,digest,atomic

def varied(series):
    eligible=[x for x in series.values() if sum(x.values())>=2]
    different=[x for x in eligible if len(x)>1]
    total=sum(sum(x.values())*(sum(x.values())-1)//2 for x in eligible)
    same=sum(n*(n-1)//2 for x in eligible for n in x.values())
    return dict(groups=len(eligible),varying=len(different),pairs=total,disagree=total-same)
def audit(folder):
    buckets=defaultdict(lambda:defaultdict(Counter));tiers=Counter();seen={}
    roots=set();trans=Counter();off=0;episodes=0;files={}
    for path in sorted(Path(folder).glob('wave_*.json')):
        files[path.name]=digest(path)
        w=read(path)
        assert w['sha256']==canonical(w['rows'])
        for r in w['rows']:
            episodes+=1
            tid=(r['suite'],r['task_id']);eid=tid+(r['root_key'] if 'root_key' in r else r['episode'],)
            assert eid not in roots;roots.add(eid)
            budgets=[]
            for j,t in enumerate(r['call_trace']):
                b=t['budget'];assert b==t['adaptive'] and b in (39,42,45)
                tiers[b]+=1;budgets.append(b)
                input_hash=r['input_sha256'][j]
                g=tid+(input_hash,)
                if g in seen:assert seen[g]==b,(folder,g,b)
                seen[g]=b
                buckets['task'][tid][b]+=1
                token=tid+(j,)
                buckets['ordinal'][token][b]+=1
                if j==0:buckets['first'][tid][b]+=1
                buckets['same_proposal_and_gate'][token+(t['proposal'],t['gate']>0)][b]+=1
            off+=int(len(set(budgets))>1)
            trans.update((str(a)+'_'+str(b)) for a,b in zip(budgets,budgets[1:]))
    assert sum(trans.values())+episodes==sum(tiers.values())
    return dict(source=canonical(files),episodes=episodes,switched=off,tiers={str(k):v for k,v in tiers.items()},transitions=dict(trans),
                same_input_contradictions=0,unique_inputs=len(seen),**{k:varied(v) for k,v in buckets.items()})
if __name__=='__main__':
    if '--formal' in sys.argv:
        assert Path('checks/independent_formal.json').is_file()
        v=audit('recordings/Adaptive')
        assert v['episodes']==2000
        p=Path('checks/variation.json')
        if '--readonly' not in sys.argv:atomic(p,v)
        assert read(p)==v
        print(v)
    else:
        for k in sys.argv[1:]:
            assert k in ('C1','C2','C3','C4')
            val=audit('dev/'+k)
            print(k,val['episodes'],val['first'],val['ordinal'],val['same_proposal_and_gate'])
