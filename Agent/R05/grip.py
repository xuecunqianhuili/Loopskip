import collections,json,sqlite3,sys
from contextlib import closing
from compare import load,R
def inspect(n):
    d=load(n)
    stage=collections.defaultdict(collections.Counter)
    for job in d['entries']:
        s,t=job['suite'],job['task']
        eps=json.load(open(R/f'results/{n}/{s}/task{t:02d}.json'))['episodes']
        with closing(sqlite3.connect('file:'+job['sqlite']+'?mode=ro',uri=True)) as db:
            for i,sid,eid in db.execute("select episode_id,sid,eid from episode_results where status<>'error'"):
                e=eps[i];tr=e['trace']
                assert i==e['episode']
                a=[json.loads(f)['action'][-1] for f, in db.execute('select fields from step_rows where sid=? and eid=? order by step_id',(sid,eid))]
                transitions=[j for j in range(1,len(a)) if a[j]!=a[j-1]]
                conflicts=[j for j in range(10,len(a)-2,10) if tr[j//10]['overlap_conflict']]
                events={'sign':transitions,'conflict':conflicts,
                     'plan_1step':[x for x,y in zip(transitions,transitions[1:]) if y-x==1 and y//10==x//10],
                     'transient_3':[x for x,y in zip(transitions,transitions[1:]) if y-x<=3 and y//10==x//10],
                     'boundary_flip':[x for x,y in zip(transitions,transitions[1:]) if y-x<=3 and y//10>x//10],
                     'pulse_at_start':[x for x,y in zip(transitions,transitions[1:]) if y-x<=3 and not x%10],
                     'flip_at_boundary':[x for x in transitions if not x%10],
                     'reverted_at_boundary':[y for x,y in zip(transitions,transitions[1:]) if y-x<=3 and not y%10],
                     'grip_end':[x for x in transitions if x%10==9]}
                for tag in [str(int(e['success'])),s+'_'+str(int(e['success']))]:
                    k=stage[tag];k.update(n=1,steps=len(a))
                    for u,z in events.items():
                        k[u+'_ep']+=int(bool(z));k[u]+=len(z);k[u+'_early']+=int(bool(z) and z[0]<=100)
    print(n,{i:dict(stage[i]) for i in ('1','0')})
    (R/f'raw/grip_{n}.json').write_text(json.dumps(stage,indent=2))
if __name__=='__main__':
    for x in sys.argv[1:]:inspect(x)
