"""R18C immutable evidence and the unmodified R14C logical schedule. CPU-only."""
from protocol09 import *
from devices import occupancy,env_for,require,rendering,now
from itertools import combinations
from collections import Counter
import math

D=Path(__file__).resolve().parents[1]
assert D.name=='R18C' and Path.cwd()==D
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

def slots_n5(u):
    assert tuple(u) in PATHS
    pre=[0,1,2];end=list(range(21,30))
    return [pre+end,pre+end,pre+[8+b for b in u]+end,
            pre+[8+b for b in range(1,7) if b not in u]+list(range(15,30)),list(range(30))]
N5=[slots_n5(u) for u in PATHS]
for plan in N5:
    assert list(map(len,plan)) in ([12,12,12,24,30],[12,12,15,21,30])
    assert all(a==sorted(set(a)) for a in plan)
    assert Counter(sum(plan,[]))==Counter(sum(N5[0],[]))
    assert Counter((x-3)%6+1 for x in sum(plan,[]) if 3<=x<27)==Counter({j:10 for j in range(1,7)})
for i,(root,name) in enumerate([('R14B','P90-B'),('R14C','BS5-90')]):
    assert N5[i]==read(D.parent/root/'results'/name/'spec.json')['steps_slots']==read(BASE14/'plans/paths.json')[name]['steps_slots']
def region(stage):
    assert stage in ('smoke','formal','repeatA','repeatB')
    return D/'run/smoke' if stage=='smoke' else D

def target(stage,w):
    root=region(stage)
    return (root/'recordings' if stage=='formal' else root/'checks/repeat'/stage)/f'wave_{w:03d}.json'

def make(stage='formal'):
    root=region(stage)
    old=read(BASE14/'checks/protocol.json')
    assert old['status']=='PASS' and old['stats_sha256']==OFFICIAL_STATS_SHA
    files={k:digest(D/'src'/k) for k in ('check18.py','dynamic18.py','eval18.py','evalproto.py')}
    for k in ('paths14b.py','step0c.py'):
        files['R14C/'+k]=digest(BASE14/'src'/k)
    for k in ('inference','protocol09','fullbench','adapter/harness','adapter/eval_libero','adapter/rendering'):
        files['R10F/'+k]=digest(OUT/'src'/f'{k}.py')
    files['feature_source']=digest(D.parent/'R14A_F5/src/paths14.py')
    files['labels_features']=digest(D.parent/'R15/src/labels_features.py')
    files['model16']=digest(D.parent/'R16/src/model16.py')
    files['deploy']=digest(D/'plans/deployment.json')
    spec=dict(old['spec'],case='R18C-N5-90',K=4,N=5,H=8,E=8,d=.2,batch=4,action_blocks=90,
              code_sha256=canonical(files),smoke=stage=='smoke',router_sha256=digest(root/'weights/router.pt'),
              stats_sha256=OFFICIAL_STATS_SHA,slots_sha256=canonical(N5))
    assert spec['protocol_sha256']==canonical(P) and spec['env_seed']==spec['noise_seed']==42
    return dict(spec,signature_sha256=canonical(spec))

def validate_dynamic(rows,meta,wave,top):
    validate(rows,meta,wave,top)
    for i,r in enumerate(rows):
        n=r['requests']
        for k in ('input_sha256','normalized_sha256','proprio_sha256','raw_plan_sha256'):
            assert len(r[k])==n and all(len(h)==64 for h in r[k])
        assert len(r['call_trace'])==n
        assert 0<r['reset_start_ns']<r['start_ns']<r['end_ns']
        assert r['episode_s']==(r['end_ns']-r['start_ns'])*1.e-9
        assert math.isclose(r['planning_s'],sum(r['request_ms'])*.001,abs_tol=1.e-10)
        assert r['wall_s']+1.e-6>=r['episode_s']>=r['planning_s']>0
        prev=r['start_ns']
        for j,(a,b,c,e,ms) in enumerate(zip(*(r[k] for k in
                ('request_start_ns','service_start_ns','service_end_ns','request_end_ns','batch_ms')),strict=True)):
            assert prev<=a<=b<c<=e<=r['end_ns'] and (c-b)*1.e-6==ms and (e-a)*1.e-6==r['request_ms'][j]
            prev=e
            trace=r['call_trace'][j]
            assert 1<=trace['proposal']<=20 and all(math.isfinite(trace[x]) for x in ('score','gap','gate'))
            accepted=trace['gate']>0
            assert accepted==trace['accepted'] and trace['gap']>=0
            assert trace['U']==list(PATHS[trace['proposal'] if accepted else 0])
            active=r['active_slots'][j]
            masks=[set(rows[z]['call_trace'][j]['U']) for z in active]
            batch=[sorted(set().union(*(set(rows[z]['call_trace'][j]['steps_slots'][k]) for z in active))) for k in range(5)]
            real=90+len(set.union(*masks))-len(set.intersection(*masks))
            assert trace['steps_slots']==slots_n5(trace['U'])
            assert trace['last_depth']==len(trace['steps_slots'][4])==30
            assert trace['batch_slots']==batch and trace['physical_calls']==real==sum(map(len,batch)) in range(90,97)
            assert trace['logical_calls']==90
            assert all(b==rows[z]['service_start_ns'][j] and c==rows[z]['service_end_ns'][j] for z in active)

def checked(stage,w):
    x=read(target(stage,w))
    r=x['rows']
    assert x['sha256']==canonical(r)
    b=P['waves'][w]
    top=P['topology'][b['worker']]
    a=x['execution']
    phys=a['physical']
    m=make(stage)
    assert a['signature']==m and a['stage']==stage and a['topology']==top and phys==P['topology'][phys['gpu']]
    chk=region(stage)/'checks'
    card=chk/f"gpu{phys['gpu']}.json"
    cert=read(card)
    assert a['cross_sha256']==digest(card) and cert['status']=='PASS' and cert['device']==phys
    assert cert['signature']==m and cert['anchor_sha256']==digest(chk/'anchor.json')
    assert all(row['physical']==phys for row in r)
    validate_dynamic(r,m,b,top)
    return x

def comparable(rows):
    ignore={'physical','reset_start_ns','service_start_ns','service_end_ns','request_ms','batch_ms',
            'wall_s','start_ns','end_ns','episode_s','planning_s','request_start_ns','request_end_ns'}
    return canonical([{k:v for k,v in r.items() if k not in ignore} for r in rows])
