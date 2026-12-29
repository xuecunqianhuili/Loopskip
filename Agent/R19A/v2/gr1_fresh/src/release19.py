"""Release only one pilot-qualified GR1 scoring version. No episode imports."""
from base19 import *
from parallel19 import binding
import episodes19 as ep
G=ep.G
pilot=A/'checks'/G/'pilot/native-fast-01'
def qualify():
    v=signed(pilot/'pass.json')
    check(v['code']==binding() and not v['scored'] and v['status']=='PASS' and all(v['equal'].values()) and
          all(v['archive'].values()) and set(v['runs'])=={'native','fast'},'pilot validation')
    evidence={}
    traces=[];old=signed(PARENT/'results'/G/'P42/rows/000-000.json')
    for k,h in v['runs'].items():
        p=pilot/(k+'.json')
        check(sha(p)==h,'diagnostic changed')
        d=signed(p);t=d['trace'];x=d['trajectory']
        check(d['code']==v['code'] and d['scored'] is False and x['id']=='000-000' and x['queries']==60 and x['steps']==720 and
              t['counts']['real']==(60 if k=='fast' else 720) and t['counts']['deferred']==(660 if k=='fast' else 0),'RGB sampling')
        check(x['commands']==old['commands']==[q['command'] for q in t['controls']] and
            all(all(q[z]==r[z] for z in ('raw_sha256','action','chunk','noise','image','state','executed'))
                for q,r in zip(x['plans'],old['plans'],strict=True)),'historical commands')
        traces.append([t[m] for m in ('plans','poses','controls','termination','steps','success')])
        evidence[k]=dict(setup_s=x['setup_s'],episode_s=x['episode_s'],planning_s=x['planning_s'],
            simulation_wait_s=x['simulation_wait_s'],render=t['counts'],timing=t['timing'],sha256=h)
    check(traces[0]==traces[1],'control state mismatch')
    check(len(ep.b1_inputs(G))==120,'B1 input coverage')
    check(not any(next((A/'results'/G/c/'rows').glob('*.json'),None) for c in CASES),'nonzero start')
    check(read(A/'logs/prezero.json')['domains'][G]['committed']==dict.fromkeys(CASES,0),'invalid initial receipt')
    cfg=ep.sim(G).protocol()
    check(cfg==read(ep.protocol(G)) and cfg['denominator']==1200,'protocol')
    rec=dict(status='READY',mode='fast',unix=time.time(),time=now(),code=binding(),campaign='gr1_fresh',weight=model(G),
        protocol=sha(ep.protocol(G)),layout=cfg['layout'],scoring_target=4800,carry_scores=0,diagnostic=sha(pilot/'pass.json'),measurements=evidence,
        acceleration='B1 independent cameras. Full fresh BF16 T5 forward per request. Render all consumed boundary frames with the pinned EGL configuration. Preserve native sampling clock, time and physics.')
    write(A/'control/optimizations.json',dict(time=now(),native=evidence['native'],optimized=evidence['fast'],
           saved_s=evidence['native']['episode_s']-evidence['fast']['episode_s'],scope='one paired unscored trajectory'))
    ep.freeze(A/'control/RELEASE.json',rec)
    print(rec['time'],sig(rec))
if __name__=='__main__':qualify()
