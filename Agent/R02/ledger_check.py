"""Post-run, offline only. Check the fixed masks, observed groups, and repeated-state comparison."""
from pathlib import Path
from statistics import mean
from collections import Counter,defaultdict
import csv, json
root=Path(__file__).resolve().parent
def rows(file):
    with (root/file).open(newline='') as stream:
        yield from csv.DictReader(stream)
def load(path):return json.loads(path.read_text())
def verify():
    masks={'X0':'45/234/0134/035','X1':'04/0234/034/035','Y0':'35/2345/135/345','Y1':'35/2345/1345/35'}
    def full(x):
        return [0,1,2]+[3+6*r+int(offset) for r,group in enumerate(masks[x].split('/')) for offset in group]+[27,28,29]
    a=[0,1,2]+list(range(15,30))
    expected={'A':[a,a],'G6':[list(range(30))]*2}
    for i in '01':
        for j in '01':
            expected['P'+i+j]=[full('X'+i),full('Y'+j)]
    assert set(full('Y0'))-set(full('Y1'))=={25} and set(full('Y1'))-set(full('Y0'))=={19}
    phys=[0,1,2]+list(range(3,9))*4+[9,10,11]
    assert Counter(phys[i] for i in full('Y0'))==Counter(phys[i] for i in full('Y1'))
    pair={(r['split'],r['idx']):r for r in rows('paired_windows.csv')}
    assert len(pair)==2560
    signs={};hold=[r for (sp,_),r in pair.items() if sp=='test']
    for key,lhs,rhs in [('Y_X0',['P01'],'P00'),('Y_X1',['P11'],'P10'),('min_four-A',['P00','P10','P01','P11'],'A')]:
        terms={}
        for group in ('task','ep','suite'):
            parts=defaultdict(list)
            for r in hold:
                parts[r[group]].append(min(float(r[p+'_mse']) for p in lhs)-float(r[rhs+'_mse']))
            terms[group]=dict(n=len(parts),positive=sum(mean(v)>0 for v in parts.values()),
                              missing_sign=sum(mean(v)==0 for v in parts.values()))
            if group=='suite':terms[group]['delta']={k:mean(v) for k,v in parts.items()}
        signs[key]=terms
    offline=Counter()
    episodes={e['eid']:e for e in rows('runs.csv') if e['kind']!='offline'}
    assert len(episodes)==112
    dev={e['eid']:e for e in episodes.values() if e['kind']=='development'}
    assert len(dev)==108
    assert sum(int(e['steps']) for e in episodes.values())==19977
    ids={e['eid'] for e in dev.values() if e['policy']=='Joint' and e['success']=='False'}
    observed=Counter(); used=Counter(); scores=[];seen=set()
    for r in rows('routing.csv'):
        slot=json.loads(r['slots']);policy=r['policy'];gear=json.loads(r['gears'])
        assert [[phys[s] for s in branch] for branch in slot]==json.loads(r['physical'])
        assert sum(map(len,slot))==int(r['blocks'])
        if r['kind']=='offline':
            assert slot==expected[policy] and gear==[6 if policy=='G6' else 4]*2
            assert r['video_depth']=='30' and r['selected']=='False'
            offline[(r['group'],r['idx'],policy)]+=1
            continue
        if policy in ('A','G6'):assert slot==expected[policy] and r['video_depth']=='30'
        if policy=='JointFull':assert r['video_depth']=='30'
        eid=r['eid'];episode=episodes[eid]
        assert eid in episodes and episode['policy']==policy
        assert (eid,r['frame']) not in seen and int(r['frame'])==8*used[eid]
        seen.add((eid,r['frame']));used[eid]+=1
        observed[(r['group'],r['call'],int(r['batch']))]+=1
        if eid in ids:
            assert r['video_depth']=='30'
            scores.append(float(r['video_gate_score']))
    assert all(offline[(sp,idx,p)]==1 for sp,idx in pair for p in expected)
    assert len(offline)==len(pair)*len(expected)
    assert all(v==k[2] for k,v in observed.items())
    assert all(used[eid]==int(e['plans'])==(int(e['steps'])+7)//8 for eid,e in episodes.items())
    counts=Counter(batch for group,call,batch in observed if not group.startswith('cal'))
    assert counts=={1:655,2:900}
    jointdirect=[r for r in map(json.loads,(root/'raw/cpu_b1.jsonl').read_text().splitlines()) if r['order']>=0 and r['policy']=='Joint']
    assert len(jointdirect)==21 and all(r['video_depth']==30 for r in jointdirect)
    hist=Counter(str(r['gears']) for r in jointdirect)
    groups=defaultdict(list)
    for r in dev.values():groups[(r['suite'],int(r['task']),int(r['init']))].append(r)
    assert all(len({r['initial_state_sha256'] for r in v})==1 and len({r['policy'] for r in v})==len(v) for v in groups.values())
    assert all(set(r['policy'] for r in v)>={'A','Joint','G6'} for v in groups.values())
    ids=set()
    for suite in ['libero_spatial','libero_object','libero_goal','libero_10']:
        ids.update((suite,k,20) for k in range(6 if suite=='libero_10' else 7))
        ids.update([(suite,0,21),(suite,1,24)])
    assert ids==set(groups)
    return dict(checks='post-run only',offline=len(offline),plans=len(seen),dev_batches=counts,grouped_initials=len(groups),
                holdout_signs=signs,direct_joint_gears=hist,joint_failed_plans=len(scores),minimum_failed_gate_score=min(scores))
if __name__=='__main__':
    d=verify()
    (root/'raw/ledger_review.json').write_text(json.dumps(d,indent=2))
    print({k:v for k,v in d.items() if k!='holdout_signs'})
