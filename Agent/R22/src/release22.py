"""Freeze heads and data, then independently re-evaluate every engineering decision from saved B1 h,g."""
from common22 import *
from collections import Counter
import sim22 as s

def deployment():
    phase_check()
    a=read('checks/audit.json')
    p=read('checks/records.json')
    q=read('checks/budget_reload.json')
    m=read('weights/heads.json')
    check(p['status']==q['status']=='PASS' and p['collection_sha256']==ident() and
          p['anchors']==q['replayed']==a['anchors']==4608 and a['queued']==p['real_branches']
          and q['decision_mismatches']==q['fp32_score_mismatches']==0,'training coverage')
    check(q['signature']==m['signature'] and q['sha256']==m['sha256']==sha('weights/heads.pt')
          and q['source']==fingerprint(q['source']) and m['source']==fingerprint(m['source']),'model validation')
    files=['checks/preflight.json','checks/records.json','checks/budget_reload.json','checks/model-collect.json',
           'plans/collection.json','collection/records.jsonl','checks/audit_archives.json','src/release22.py',
           'src/fit22.py','weights/heads.json','weights/heads.pt','weights/heads_solution.npz','results/dev.json',
           'results/dev_predictions.npz','checks/budget_fit.json','checks/budget_cpu.json','checks/model_plans.json']
    doc=dict(domain='robocasa_gr1',schema=1,collection=ident(),protocol=protocol(),parent=ROUTER,E=E_SHA,
             stats=STATS,files=fingerprint(files),gate='g > 0',tie=[42,39,45],eta=m['eta'],deck=m['counts'],
             params=130,shared_tasks=24,formal_default=False,threshold_calls=.10,threshold_pp=2,
             execution='B1, visual and P42 graphs, other selected paths eager')
    doc['signature']=sig(doc)
    return doc

def verify(formal=False):
    check(deployment()==read('plans/deployment.json'),'deployment seal')
    if formal:
        release=read('checks/ready.json')
        check(release['status']=='READY_FOR_EVAL' and release['deployment']==sha('plans/deployment.json')
              and release['evidence']==fingerprint(release['evidence']),'engineering evidence')

def freeze():
    doc=deployment()
    put('plans/deployment.json',doc,True)
    verify()
    print('sealed GR1',doc['signature'])

def certify():
    verify()
    import torch
    from budget22 import Budget
    from router20 import load_router
    from journal22 import index,preflight
    preflight(index())
    b=Budget()
    router=load_router(OLD/'weights/router.pt')
    row=s.r.roots(1,'engineering')[0]
    p=s.file_for('Adaptive',row,-1)
    d=signed(p)
    f=s.tracefile(d['sim_trace'])
    tr=signed(f)
    check(sig(tr)==d['sim_trace'] and d['mode']=='Adaptive' and d['deployment']==sha('plans/deployment.json')
          and d['t']==d['j']==-1 and d['collection']==ident(),'engineering receipt')
    s.check_trace(d,tr,row)
    a='checks/admissions/'+d['token']+'.json'
    g=read(a)
    check(g['status']=='PASS' and g['phase']=='reload' and sha(a)==d['admission'] and
          g['proof']==sha('checks/model-deploy.json') and g['deployment']==d['deployment'] and
          g['uuid']==d['hardware']['uuid'] and g['pid']==d['producer_pid'] and g['birth']==d['birth'],'cold server')
    import render22
    devs=s.r.protocol()['approved_devices']
    check(d['hardware']==d['model_device'] and d['split']=='engineering' and 'deck' not in d,'independent policy')
    renders=[]
    for card,stamp in ((d['hardware'],g['render']),(d['renderer'],d['render_receipt'])):
        path=render22.receipt(card)
        check(card in devs and render22.passed(card) and sha(path)==stamp,'engineering GPU')
        renders.append(path)
    old=[signed(path) for path in read('checks/preflight.json')['receipts']]
    check(all((v['producer_pid'],v['birth'])!=(g['pid'],g['birth']) for v in old),'not a clean process')
    costs=[]
    with torch.inference_mode():
        for m in d['plans']:
            check(m['prefills']==m['action_executions']==m['visual_replays']==1 and
                  m['eager_calls']+m['graph_replays']==1 and
                  m['execution']==('cuda_graph' if m['graph_replays'] else 'eager') and
                  m['g']==m['gate'] and m['U']==list(s.PATHS[m['u']]),'selected plan only')
            h=torch.tensor([m['h']],dtype=torch.float32)
            gate=router.gate[2](h)[:,0]
            check(gate.item()==m['gate'],'frozen g')
            scores=b.score(h,gate)
            check([x.item() for x in scores]==[m[k] for k in ('q39','q42','q45','adaptive')] and
                  m['eta']==b.eta and m['adaptive']==m['calls']==m['physical_calls'],'engineering online mismatch')
            costs.append(m['calls'])
    evidence=fingerprint(renders+[str(p.relative_to(D)),str(f.relative_to(D)),a,'checks/preflight.json','checks/model-deploy.json',
                          'checks/model-collect.json','checks/budget_reload.json','plans/deployment.json','checks/records.json'])
    ready=dict(status='READY_FOR_EVAL',deployment=d['deployment'],evidence=evidence,engineering=True,scored=False,
               policy_pid=g['pid'],uuid=g['uuid'],root=row['root_key'],plans=60,steps=720,calls=costs,
               counts=[costs.count(k) for k in (39,42,45)],mean=sum(costs)/60,decision_mismatches=0)
    put('checks/ready.json',ready,True)
    verify(True)
    print('verified unscored engineering',ready)

if __name__=='__main__':
    {'freeze':freeze,'verify':verify,'certify':certify}[sys.argv[1]]()
