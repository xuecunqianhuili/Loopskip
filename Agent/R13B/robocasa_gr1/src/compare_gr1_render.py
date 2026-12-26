"""Supplementary comparison against the archived, unstable renderer. Never authorizes a run."""
import sys
from common13 import C,R,OUT,read,require,write
sys.path.insert(0,str(OUT/'shared/eval'))
import metrics as m
import protocol as p

conf = read(R/'pair_next.json')
old, new = conf['previous']['F'], conf['signatures']['F']
def card(sid):
    return p.gate(sid,p.L.load(p.root('cold',sid)/'primary.json'))
a,b = map(card,(old,new))
before, after = [p.L.load(p.plan(x)/'manifest.json') for x in (old,new)]
require(before['model']==after['model'], 'change of model')
for key in before['protocol']:
    if key!='deployment':require(before['protocol'][key]==after['protocol'][key],key)
changed = [k for k,v in before['protocol']['deployment'].items() if after['protocol']['deployment'].get(k)!=v]
require(changed==['Agent/R13B/shared/eval/sim_entry.py'],str(changed))
rows=[]
for cell in p.SAMPLES:
    for rep in (None,1,2):
        def record(loc):
            return loc/'step0'/f'{cell}.json' if rep is None else p.L.rowfile(loc,'C',cell,0,rep)
        if not record(b).exists():continue
        l,r = [p.L.load(record(loc)) for loc in (a,b)]
        m.identical(l['trial'],r['trial'],'trial')
        if rep is not None:
            m.compare_cold(l,r,f'{cell}/old-vs-new')
            n=l['queries']
        else:
            m.identical(l['proof'],r['proof'],f'{cell}/Step0')
            n=1
        raw_diff,unseen = [],[]
        for i in range(n):
            def frame(loc,k):
                return p.L.load(loc/'render'/f'{cell}-{k}'/f'{i*12:04d}.json')
            x,y = frame(a,rep),frame(b,rep)
            new_frame=y['frame']['ego_upright']
            if x!=y:
                raw_diff.append(i*12)
                if new_frame not in [frame(a,j)['frame']['ego_upright'] for j in ([None,1,2] if i==0 else [1,2])]:
                    unseen.append(i*12)
            for field in ['cropped','resized','padded','latest_rgb']:
                m.identical(x['frame'][field],y['frame'][field],field)
            if rep is not None:
                m.identical(frame(b,None) if not i else frame(b,1),y,f'{cell}/new raw')
        rows.append(dict(cell=cell,rep=rep,queries=n,controls=l.get('steps',0),
                         old_to_new_raw_changes=raw_diff,raw_not_observed_in_old_repeats=unseen,
                         same_policy_io=True))
result=dict(previous=old,previous_status='UNSTABLE',current=new,changed=changed,rows=rows,
            complete=len(rows)==6,score=False,previous_card=a.name,current_card=b.name)
print('F native inputs/actions compared',len(rows),sum(t['queries'] for t in rows),
      'controls',sum(t['controls'] for t in rows),'different raw vs archived',
      [(t['cell'],t['rep'],len(t['old_to_new_raw_changes']),len(t['raw_not_observed_in_old_repeats'])) for t in rows])
if len(rows)==6:
    p.L.seal(C/'pair'/new/'render_comparison.json',result)
