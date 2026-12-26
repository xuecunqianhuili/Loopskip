"""Cross-check machine-readable tables against independent raw audits before publishing."""
import collections as c,os,sys,time,math,csv,json
from pathlib import Path
import numpy as np
from evalproto import region,make,read,digest,canonical,PATHS
from labels_index import save
from latency15 import verify
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def accept(smoke=False,readonly=False):
    stage='smoke' if smoke else 'formal'
    root=region(stage);out=root/'results';checks=root/'checks'
    waves=read(checks/'waves_audit.json');offline=read(checks/'offline_audit.json')
    summary=read(out/'summary.json')
    spec=make(stage)
    assert waves['signature']==spec==summary['signature'] and waves['auditor']==digest('src/audit_waves.py')
    assert waves['status']==offline['status']=='PASS' and waves['smoke']==summary['smoke']==offline['smoke']==smoke
    assert all(digest(k)==v for k,v in offline['files'].items())
    assert offline['candidates']==(104 if smoke else 223802)
    assert read(checks/'restart.json')['status']=='PASS'
    assert read(root/'run/train.json')['step']>0 and read(root/'run/train.json')['status']=='TRAINED'
    assert read(checks/'first.json')['step']==1
    timing=verify(stage)
    assert all(z['n']==(1 if smoke else 120) for z in timing['cases'].values())
    assert timing['protocol']['deployment']==spec
    assert all(digest((checks/'repeat/smoke' if smoke else root/'recordings')/k)==v for k,v in waves['per_wave_sha256'].items())
    for k in ('episodes','success','requests','steps','batches','physical_calls','full_last','split_last','padding','switches'):
        assert summary[k]==waves[k],k
    assert waves['violations']==0 and summary['masks']==waves['mask_counts']
    assert waves['episodes']==(4 if smoke else 2000)
    tasks=rows(out/'per_task_time.csv');ep=rows(out/'episodes.csv')
    req=rows(out/'requests.csv');routes=rows(out/'routes.csv')
    assert len(ep)==waves['episodes'] and len(tasks)==(4 if smoke else 40) and len(routes)==21*len(tasks)
    assert len(req)==waves['requests']==sum(int(z['requests']) for z in tasks)
    assert sum(int(z['control_steps']) for z in tasks)==waves['steps']
    assert len({(r['suite'],r['task_id'],r['episode']) for r in ep})==len(ep)
    assert sum(int(r['success']) for r in tasks)==sum(z['success']=='True' for z in ep)==waves['success']
    assert sum(int(r['timeouts']) for r in tasks)==waves['timeout']
    assert all(int(x['last_depth']) in (27,30) and int(x['physical_calls_B4']) in range(42,49) for x in req)
    assert {m:n for m,n in waves['mask_counts'].items() if n}==dict(c.Counter(x['U'] for x in req))
    for t in tasks:
        sub=waves['per_task'][t['suite']+'/'+t['task_id']]
        for k in ['success','switches','requests']:assert int(t[k])==sub[k]
        assert math.isclose(float(t['planning_s']),sub['planning_s'])
        assert math.isclose(float(t['mean_s']),sub['episode_s']/sub['episodes'])
        tt=[float(x['episode_s']) for x in ep if (x['suite'],x['task_id'])==(t['suite'],t['task_id'])]
        assert float(t['p95_s'])==np.percentile(tt,95)
        assert {x['U']:int(x['requests']) for x in routes if (x['suite'],x['task_id'])==(t['suite'],t['task_id'])}==sub['mask_counts']
    by=rows(out/'pairs_by_episode.csv') if (out/'pairs_by_episode.csv').exists() else []
    pairs=rows(out/'paired.csv')
    assert len(pairs)==len(summary['pairs'])
    for t in pairs:
        zs=[r for r in by if r['baseline']==t['baseline'] and (t['scope']=='all' or r['suite']=='libero_10')]
        assert len(zs)==int(t['n'])
        w=sum(r['success']=='True' and r['ref_success']=='False' for r in zs)
        l=sum(r['success']=='False' and r['ref_success']=='True' for r in zs)
        assert (w,l,w-l)==tuple(int(t[k]) for k in ('W','L','net'))
        assert float(t['low95_pp'])<=float(t['high95_pp'])
        if w+l:
            from scipy.stats import binomtest
            assert math.isclose(float(t['p_exact']),binomtest(w,w+l,.5).pvalue,abs_tol=1.e-12)
        else:assert float(t['p_exact'])==1
    if not smoke:
        hist=read(checks/'history.json')
        assert len(by)==sum(v['verified'] for v in hist.values())
        for name,info in hist.items():
            zs=[x for x in by if x['baseline']==name]
            assert len(zs)==info['verified'] and len({(x['suite'],x['task_id'],x['episode']) for x in zs})==len(zs)
            if zs:assert sum(x['ref_success']=='True' for x in zs)==info['success']
        assert read('checks/repeat.json')['differences']==0 and waves['cold_start']['excluded']==64
        locked=read('plans/deployment.json')
        assert locked['spec']==spec and locked['assets']==digest('checks/assets.json') and locked['run']==digest('plans/run.json')
        for k,v in locked['releases'].items():
            f=Path('plans')/k
            assert digest(f)==v and all(digest(p)==h for p,h in read(f).items()),k
        assert read('results/binary.json')['config']['binary'] and read('results/binary.json')['selected']['n']==3372
        b=read('results/binary.json');bs=read('run/binary.json')
        assert bs['status']=='TRAINED' and b['signature']==bs['signature'] and b['config']['architecture']==[7176,256,128,1]
        assert len(b['dev_ids'])==3372 and set(b['dev_ids'])<={0,1}
        assert b['best_error']==b['selected']['E']==min(x['error'] for x in b['history'])
        assert b['best_epoch']==min(b['history'],key=lambda x:x['error'])['epoch']
        assert b['best_sha256']==digest('checkpoints/binary/best.pt')==bs['best_sha256']
        assert read('checks/first_binary.json')['delta_norm']>0
        assert read('checks/first.json')['grad_norm']>0
        assert read('checks/labels.json')['gate']==digest('checks/label_gate.json')
        assert read('results/binary.json')['source']==read('results/offline.json')['source']
        assert read('checks/labels.json')['windows']==dict(train=30598,dev=3372)
        assert read('checks/labels.json')['candidates']==dict(train=152990,dev=70812)
    files=[*sorted(out.glob('*.csv')),out/'final.md',out/'summary.json',out/'latency.json',out/'offline.json',
           checks/'waves_audit.json',checks/'offline_audit.json',checks/'restart.json',checks/'anchor.json',root/'weights/router.pt']
    if not smoke:files.extend([out/'binary.json',checks/'labels.json',checks/'history.json',checks/'repeat.json',root/'plans/deployment.json'])
    packet=dict(status='PASS',smoke=smoke,signature=spec,episodes=waves['episodes'],requests=waves['requests'],
                violations=0,full_last=waves['full_last'],split_last=waves['split_last'],files={str(k.relative_to(Path.cwd())):digest(k) for k in files})
    if readonly:assert read(checks/'acceptance.json')==packet
    else:save(checks/'acceptance.json',packet)
    print('acceptance PASS',stage,packet['episodes'],packet['requests'])
if __name__=='__main__':accept('--smoke' in sys.argv,'--readonly' in sys.argv)
