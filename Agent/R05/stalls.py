"""Analyze one fixed definition of end-effector stagnation only after completion."""
from pathlib import Path
import json,sqlite3,collections,statistics,math,sys
from contextlib import closing
R=Path(__file__).resolve().parent
def load(n):return json.loads((R/f"raw/verified_{n}.json").read_text())
def examine(n):
    v=load(n)
    q={j:{(s,t,i):u['success'] for s,t,i,u in load(j)['episodes']} for j in ['C','D','E']}
    E=v['info']['master']['E']
    rows=[]
    for item in v['entries']:
        s,t=item['suite'],item['task']
        with closing(sqlite3.connect('file:'+item['sqlite']+'?mode=ro',uri=True)) as db:
            for i,sid,eid,steps,st in db.execute("select episode_id,sid,eid,steps,status from episode_results where status<>'error'"):
                assert st in ('success','fail')
                xs=[json.loads(f)['state'][:3] for f, in db.execute('select fields from step_rows where sid=? and eid=? and step_id%?=? and step_id<? order by step_id',(sid,eid,E,E-1,steps-1))]
                history=[]
                hit=[]
                for idx,x in enumerate(xs):
                    history.append(x);history=history[-6:]
                    if len(history)==6 and max(math.dist(a,b) for a in history for b in history)<.03:hit.append((idx+1)*E)
                rows.append(dict(s=s,t=t,i=i,success=int(st=='success'),steps=steps,hits=hit,case=''.join(str(d[s,t,i]) for d in q.values())))
    assert len(rows)==2000
    agg={}
    def summarize(label,sub):
        times=[r['hits'][0] for r in sub if r['hits']]
        left=[r['steps']-r['hits'][0] for r in sub if r['hits']]
        agg[label]=dict(n=len(sub),affected=len(times),plans=sum(len(r['hits']) for r in sub),first=statistics.median(times) if times else None,remaining=statistics.median(left) if times else None,
                        with_100_more_steps=sum(k>=100 for k in left))
    for sc in [0,1]:
        sub=[r for r in rows if r['success']==sc]
        for k in ['all','libero_spatial','libero_object','libero_goal','libero_10','Long468']:
            summarize(k+'_'+str(sc),[r for r in sub if k=='all' or r['s']==k or (k=='Long468' and r['s']=='libero_10' and r['t'] in [4,6,8])])
    for k in ['000','100','101','110','011']:summarize(k,[r for r in rows if r['case']==k])
    print(n,{i:agg[i] for i in ['all_1','all_0','Long468_0','000']})
    (R/f'raw/stalls_{n}.json').write_text(json.dumps(dict(group=n,aggregates=agg,episodes=rows),indent=1))
if __name__=='__main__':
    for n in sys.argv[1:]:examine(n)
