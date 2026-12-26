"""Final read-only comparisons of sealed stage results and independent proofs."""
import csv,json,sys,collections
from pathlib import Path
from common import read,digest,canonical,save
from evalproto import make,REPEATS,checked,comparable
from latency16 import verify

def rows(path):
    with open('results/'+path+'.csv',newline='') as f:return list(csv.DictReader(f))

def main():
    assert sys.argv[1:] in ([],['--readonly']) and __debug__
    run=read('plans/run.json')
    assert canonical(run['spec'])==run['signature']
    for k,h in run['spec']['releases'].items():
        file=Path('plans')/k
        assert digest(file)==h,k
        assert all(digest(f)==v for f,v in read(file).items()),k
    expected=run['spec']['inference']
    assert expected==read('plans/eval.json')==make()
    deploy=read('plans/deployment.json')
    assert run['spec']['deployment']==digest('plans/deployment.json')
    assert all(digest(k)==v for k,v in deploy['source'].items())
    w=read('checks/waves_audit.json');a=read('checks/audit_train.json')
    pair=read('checks/pairs_audit.json');s=read('results/summary.json')
    assert w['status']==a['status']==pair['status']=='PASS'
    assert w['signature']==s['signature']==expected and not w['smoke']
    assert w['auditor']==digest('src/audit_waves16.py') and pair['auditor']==digest('src/audit_pairs16.py')
    assert a['signature']==deploy['signature']==run['spec']['model']
    assert a['router_sha256']==deploy['router_sha256']==expected['router_sha256']==digest('weights/router.pt')
    assert all(digest(k)==v for k,v in a['files'].items())
    assert a['train']==a['unique_oof']==30598==a['reused']+a['missing'] and a['leakage']==0 and a['dev']==3372
    assert a['selector_steps']==sum(read('run/'+tag+'.json')['step'] for tag in ('fold0','fold1','fold2','final'))
    assert a['gate_steps']==read('run/gate.json')['step']>0
    for tag in ('selector','gate'):
        ck=read('checks/restart_'+tag+'.json')
        assert ck['status']=='PASS' and ck['steps']==6 and len(set(ck['pids']))==3
    anchor=read('checks/anchor.json')
    assert anchor['signature']==expected and anchor['R15']['status']=='PASS'
    assert len(anchor['all_paths'])==21 and len(anchor['mixed'])==4 and len(anchor['padded'])==3
    assert w['waves']==500 and w['episodes']==pair['episodes']==2000 and w['violations']==0
    assert w['success']==pair['success'] and w['long_success']==pair['long']
    assert s['suite_success']==pair['suite_success']
    for k in ('episodes','success','requests','steps','batches','physical_calls','full_last','split_last','padding','switches'):
        assert w[k]==s[k],k
    assert w['logical_calls']==42*w['requests'] and w['full_last']+w['split_last']==w['requests']
    assert w['mask_counts']==s['masks']
    assert len(w['per_wave_sha256'])==len(list(Path('recordings').glob('wave_*.json')))==500
    assert all(digest(Path('recordings')/k)==h for k,h in w['per_wave_sha256'].items())
    for i in REPEATS:assert len({comparable(checked(stage,i)['rows']) for stage in ['formal','repeatA','repeatB']})==1
    req=rows('requests')
    assert len(req)==w['requests'] and all(int(r['last_depth']) in (27,30) and int(r['physical_calls_B4']) in range(42,49) for r in req)
    assert collections.Counter(r['U'] for r in req)==collections.Counter(s['masks'])
    assert len(rows('episodes'))==2000 and len(rows('per_task_time'))==40 and len(rows('routes'))==840
    assert len(rows('offline'))==7 and len(rows('offline_masks'))==20
    assert len(rows('pairs_by_episode'))==sum(v['verified'] for v in read('checks/history.json').values())
    latency=verify()
    assert latency['protocol']['deployment']==expected and latency['protocol']['warmup']==20
    assert len(rows('b1_paired'))==21 and len(latency['cases'])==7 and all(z['n']==120 for z in latency['cases'].values())
    assert {z['case'] for z in rows('module_latency')}==set(latency['cases'])
    proof=dict(status='PASS',signature=run['signature'],deployment=deploy['signature'],router=digest('weights/router.pt'),
       waves=w['waves'],episodes=2000,success=w['success'],long=w['long_success'],requests=len(req),violations=0,
       split_last=w['split_last'],full_last=w['full_last'],physical=w['physical_calls'],logical=w['logical_calls'],
       selector_steps=a['selector_steps'],gate_steps=a['gate_steps'],best_epoch=a['best_epoch'],
       timing=latency['signature'],timing_uuid=latency['uuid'],paired_rows=len(rows('paired')),
       files={str(f):digest(f) for f in list(Path('results').glob('*.csv'))+
              [Path(x) for x in ['results/summary.json','checks/waves_audit.json','checks/audit_train.json','checks/pairs_audit.json',
                  'checks/fill.json','checks/repeat.json','results/final.md','review/diagnosis.md','reproduce_commands.sh']]})
    if sys.argv[1:]:
        assert read('checks/acceptance.json')==proof
    else:save('checks/acceptance.json',proof)
    print('R16 PASS',w['success'],w['long_success'],a['best_epoch'],latency['uuid'])
if __name__=='__main__':main()
