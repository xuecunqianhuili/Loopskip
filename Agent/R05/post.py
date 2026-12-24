"""Final supporting diagnostics. Requires audited, completed records. No simulator."""
from compare import *
from statistics import fmean
import csv,hashlib
def trace_data(n):
    for j in load(n)['entries']:
        for ep in json.load(open(j['task_json']))['episodes']:
            yield (j['suite'],j['task'],ep['episode']),ep
def plugin(n):
    group=collections.Counter()
    pre=[];post=[];ms=[]
    for k,e in trace_data(n):
        tr=e['trace']
        group.update(n=1,plans=len(tr),with_fast12=int(any(u['video_depth']==12 for u in tr)))
        if n=='I':
            assert tr[0]['hint']==-1 and tr[0]['action_gears']==tr[0]['proposed']
            for x,y in zip(tr,tr[1:]):
                assert y['hint']==x['proposed'][-1]
                chosen=min(max(y['hint'],y['proposed'][0]),3 if y['video_depth']==12 else 6)
                assert y['action_gears']==[chosen]*5
                group.update({f'G{chosen}':1,'first_to_last':int(x['action_gears'][-1]!=chosen),'held_steps':y['different'],'n_follow':1})
        if n=='E':group.update(held_steps=sum(r['held_steps'] for r in tr),held_plans=sum(bool(r['held_steps']) for r in tr))
        for j,r in enumerate(tr):
            assert r['overlap_changed']+r['overlap_conflict']==int(j>0)
            ms.append(r['overlap_ms'])
            if r['overlap_changed']:
                pre.append(r['overlap_before']);post.append(r['overlap_after'])
            elif j: assert r['overlap_before']==r['overlap_after']
    group.update(applied=len(pre),bypass=group['plans']-group['n']-len(pre),before=fmean(pre),after=fmean(post),post_ms=fmean(ms))
    return group
def analyze():
    counts={n:plugin(n) for n in 'CDEFGHI'}
    labels=['E1','E2','E3',*'ABCDEFGHI']
    q={n:scores(n) for n in labels}
    keys=[k for k,v in q['C'].items() if not v]
    common=[k for k in keys if all(not q[j][k] for j in labels)]
    rev=json.load(open(R/'raw/reversal_C.json'))['episodes']
    stalls=json.load(open(R/'raw/stalls_C.json'))['episodes']
    lookup={(r['s'],r['t'],r['i']):r['hits'] for r in stalls}
    overlap=collections.Counter()
    for row in rev:
        k=row['s'],row['t'],row['i']
        if k in keys:
            a=lookup[k];b=row['continued']
            overlap.update(both=int(bool(a and b)),stall_prior=int(bool(a and b) and a[0]<b[0]),same=int(bool(a and b) and a[0]==b[0]),neither=int(not(a or b)))
    cases=[]
    def read(n,s,t):
        root=R.parent/'R04' if n.startswith('E') and len(n)>1 else R
        return json.load(open(root/f'results/{n}/{s}/task{t:02d}.json'))['episodes']
    for s,t in [('libero_10',4),('libero_10',6),('libero_10',8),('libero_spatial',6),('libero_goal',2),('libero_object',0)]:
        used=set()
        for a,b in zip(read('B',s,t),read('C',s,t),strict=True):
            z=''.join(str(int(e['success'])) for e in (a,b))
            if z in used or z=='11':continue
            used.add(z)
            i=a['episode'];x,y=a['trace'],b['trace']
            assert a['initial_state_sha256']==b['initial_state_sha256']
            diff=lambda k:next((p['physical_step'] for p,r in zip(x,y) if p[k]!=r[k]),None)
            cases.append(dict(suite=s,task=t,init=i,B_C=z,stable=a['initial_state_sha256'],B_steps=a['steps'],C_steps=b['steps'],
                  first_different_chunk=diff('submitted_sha256'),first_different_image=diff('obs_hash'),first_different_route=diff('action_gears'),
                  first_alignment=next((r['physical_step'] for r in y if r['overlap_changed']),None),
                  aligned=sum(r['overlap_changed'] for r in y),stalls=len(lookup[s,t,i]),
                  E3=q['E3'][s,t,i],E1=q['E1'][s,t,i]))
    with (R/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cases[0].keys());w.writeheader();w.writerows(cases)
    prior=collections.Counter()
    for k in q['C']:
        if not q['E3'][k]:prior.update(A=q['A'][k],B=q['B'][k],both=q['A'][k]*q['B'][k])
    out=dict(mechanisms=counts,fail_all=common,C_fail_with_E3_and_E1=[k for k in keys if not (q['E1'][k] or q['E3'][k])],C_overlap=overlap,
             AB_rescued=prior,failed_by_suite=collections.Counter(s for s,t,i in keys))
    (R/'raw/final_diagnostics.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__':print(analyze())
