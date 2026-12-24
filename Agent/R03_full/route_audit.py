"""Rebuild routing independently from archived transitions, forecasts and step records."""
from collections import Counter
from pathlib import Path
import csv,sqlite3,json
R=Path(__file__).resolve().parent
CORE=[0,2,3,6,12,18,24]
BLOCK=[4,6,9,12,18,24,30]
def audit(name):
    total=Counter()
    paths=Counter()
    by_task={}
    for row in csv.DictReader((R/'raw_index.csv').open()):
        if row['config']!=name:continue
        q=json.loads(Path(row['task_json']).read_text())
        db=sqlite3.connect(Path(row['sqlite']).as_uri()+'?mode=ro&immutable=1',uri=True)
        ids=dict(db.execute("select episode_id,eid from episode_results where status!='error'"))
        c=Counter()
        for ep in q['episodes']:
            prev=None
            eid=ids[ep['episode']]
            a=[json.loads(r[0])['action'][-1] for r in db.execute('select fields from step_rows where eid=? order by step_id',(eid,))]
            assert len(a)==ep['steps']
            change={j//10 for j in range(1,len(a)) if a[j]!=a[j-1]}
            early_g0=False
            for j,t in enumerate(ep['trace']):
                g=t['action_gears']
                paths[tuple(g)]+=1
                c['n']+=1
                c['video']+=t['video_depth']
                fast=t['video_mode']=='fast12'
                c['fast']+=fast
                assert t['video_depth']==(12 if fast else 30)
                assert [BLOCK[k] for k in g]==t['action_depths']
                for i,k in enumerate(g):
                    c[f'g{i+1}_{k}']+=1
                    c[f'depth{i+1}']+=BLOCK[k]
                    c[f'core{i+1}']+=CORE[k]
                    c[f'skip{i+1}']+=k<6
                c['any_skip']+=min(g)<6
                if j in change:
                    c['change']+=1
                    c['change_g0']+=g[0]==0
                    c['change_shallow']+=g[0]<3
                    c['change_deep2']+=g[1]>=4
                    c['change_small_delta']+=t['contact_delta']<.001
                    if j<8:
                        c['early_change']+=1
                        c['early_change_g0']+=g[0]==0
                        early_g0 |= g[0]==0
                if name=='j32':continue
                r=t['anticipation']
                assert r['previous']==prev
                f=0 if not prev else prev['floor']
                p=r['preview']
                assert len(p)==10 and set(p)<={-1,0,1}
                conflict=prev is not None and prev['overlap']!=p
                h=6 if conflict else 5 if not prev and len(set(p))>1 else f
                assert r['floor']==[f,h]
                c['overlap_event']+=f==5
                c['adjacent_event']+=f==4
                c['conflict']+=conflict
                c['armed']+=h>0
                assert g==[min(3 if fast else 6,max(joint,guard)) for joint,guard in zip(r['joint'],[f,h])]
                c['changed']+=r['joint']!=g
                c['both_changed']+=all(x!=y for x,y in zip(r['joint'],g))
                for i in range(2):
                    c[f'lift{i+1}']+=r['joint'][i]<g[i]
                    c[f'added{i+1}']+=BLOCK[g[i]]-BLOCK[r['joint'][i]]
                if j in change:
                    c['change_lift1']+=r['joint'][0]<g[0]
                prev=t['forecast']
                edges=prev['edges']
                assert all(0<=v<30 for v in edges)
                assert prev['floor']==(5 if set(range(10,20))&set(edges) else 4 if edges else 0)
                assert len(prev['overlap'])==10
                assert [i for i in edges if 10<=i<20]==[10+i for i,(x,y) in enumerate(zip([prev['last']]+prev['overlap'],prev['overlap'])) if x!=y]
                start=10*j
                end=min(start+10,len(a))
                assert [i for i in edges if i<end-start]==[i-start for i in range(max(1,start),end) if a[i]!=a[i-1]]
                if end-start==10:assert prev['last']==a[end-1]
            c['early_g0_ep']+=early_g0
            c['early_g0_fail']+=early_g0 and not ep['success']
        total.update(c)
        by_task[row['suite']+'/'+row['task']]=c
        db.close()
    return dict(total=total,paths={'/'.join(map(str,k)):v for k,v in paths.items()},tasks=by_task)
if __name__=='__main__':
    out={n:audit(n) for n in ('j32','r03')}
    for n in out:print(n,out[n]['total'])
    (R/'routing.json').write_text(json.dumps(out,indent=2))
