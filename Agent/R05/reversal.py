from compare import *
from contextlib import closing
import sqlite3
def summarize(n):
 out=collections.defaultdict(collections.Counter)
 episodes=[]
 for job in load(n)['entries']:
    s,t=job['suite'],job['task']
    episodes_in=json.load(open(R/f'results/{n}/{s}/task{t:02d}.json'))['episodes']
    with closing(sqlite3.connect('file:'+job['sqlite']+'?mode=ro',uri=True)) as db:
        for i,sid,eid,status in db.execute("select episode_id,sid,eid,status from episode_results where status<>'error'"):
            a=[json.loads(f)['action'][-1] for f, in db.execute('select fields from step_rows where sid=? and eid=? order by step_id',(sid,eid))]
            tr=episodes_in[i]['trace']
            transitions=[j for j in range(1,len(a)) if a[j]!=a[j-1]]
            q=[y for x,y in zip(transitions,transitions[1:]) if y-x<=3 and y%10==0]
            block=[y for y in q if all(r[-1]==a[y-1] for r in tr[y//10-1]['overlap_tail'])]
            episodes.append(dict(s=s,t=t,i=i,status=status,steps=len(a),reversions=q,continued=block))
            for tag,events in [('revert',q),('continued',block)]:
                out[status+'_'+tag].update(duration=len(a),n=int(bool(events)),times=len(events),repeated=int(len(events)>1),early=int(any(j<=100 for j in events)),positive=sum(a[x]>0 for x in events),adjacent=sum(x-10 in events for x in events),adjacent_ep=int(any(x-10 in events for x in events)),long=int(s=='libero_10' and len(events)>0),remaining100=int(bool(events) and len(a)-events[0]>=100))
 print(n,dict(out))
 (R/f'raw/reversal_{n}.json').write_text(json.dumps(dict(out=out,episodes=episodes),indent=1))
if __name__=='__main__':
 for n in sys.argv[1:]:summarize(n)
