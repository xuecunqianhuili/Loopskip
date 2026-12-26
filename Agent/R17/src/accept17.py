"""Cross-check terminal labels, sole deployment, paired evidence and raw timing receipts."""
import csv,json,sys,collections
from pathlib import Path
from common import read,digest,canonical
from evalproto import make,REPEATS,checked,comparable,atomic
from latency17 import verify
from schedule17 import signature
from recheck_roots17 import recheck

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
    assert deploy['threshold']==0 and deploy['trainable']==['gate.2.weight','gate.2.bias']
    assert recheck()['collisions']==0 and read('checks/native_reset.json')['tasks']==40
    collection=read('checks/collection.json')
    assert collection==signature()
    empty=read('checks/empty_intervention.json');restart=read('checks/restart_collection.json')
    assert empty['status']==restart['status']=='PASS' and empty['errors']==0 and empty['nulls']==48
    from goal_gripper17 import audit
    goal=audit()
    assert goal['nulls']==12 and goal['gripper'] and goal['max_abs_error']==0
    assert restart['no_duplicate'] and restart['new_pid']!=restart['old']['pid']
    for k,h in empty['source'].items():assert digest(k)==h
    base=Path('review/smoke')/canonical(empty['source'])
    for i,t in enumerate(empty['waves']):
        assert t==read(base/f'pass{i}.json') and t['max_abs_error']==0
        for path,h in [(base/'mother'/f'{i:04d}.json',t['mother']),(base/'branch'/f'{i:04d}_1_u.json',t['intervention'])]+[
                (base/'branch'/f'{i:04d}_{j}_null.json',a) for j,a in enumerate(t['nulls'])]:
            x=read(path);assert x['sha256']==h==canonical(x['rows'])
    label=read('checks/labels.json');fit=read('checks/fit.json')
    assert label['status']==fit['status']=='PASS' and label['collection_signature']==collection['signature']
    assert label['train']['roots']==1920 and label['dev']['roots']==640 and label['total_roots']==2560
    assert label['main']==label['train']['anchors']+label['dev']['anchors']<=7680
    assert label['branches']==label['main']+label['null_roots']+label['extra_123']
    assert label['extra_123']+label['reused_123']==label['dev']['anchors']
    assert all(digest(k)==v for k,v in label['raw'].items())
    assert len(rows('labels'))==label['main'] and len(rows('branch_index'))==label['branches']
    assert len(rows('mother_index'))==2560 and len(rows('dev_selection'))==3 and len(rows('dev_methods'))==6
    ck=read('checks/restart_fit.json')
    assert ck['status']=='PASS' and ck['steps_per_phase']==6 and ck['interruption_shard']==3 and ck['identical']
    assert all(digest(k)==v for k,v in ck['files'].items())
    w=read('checks/waves_audit.json');a=read('checks/audit_fit.json')
    pair=read('checks/pairs_audit.json');s=read('results/summary.json')
    assert w['status']==a['status']==pair['status']=='PASS'
    assert w['signature']==s['signature']==expected and not w['smoke']
    assert w['auditor']==digest('src/audit_waves17.py') and pair['auditor']==digest('src/audit_pairs17.py')
    assert a['deployment']==deploy['signature']==run['spec']['model']
    assert a['fit']==deploy['fit_signature']==fit['signature'] and a['labels']==label['signature']
    assert a['trained_parameters']==65 and a['paired']==label['main'] and a['bitwise_gate_scores']
    assert a['source']['weights/router.pt']==deploy['router_sha256']==expected['router_sha256']==digest('weights/router.pt')
    assert all(digest(k)==v for k,v in a['source'].items())
    anchor=read('checks/anchor.json')
    assert anchor['signature']==expected and len(anchor['R17'])==6
    assert len(anchor['all_paths'])==21 and len(anchor['mixed'])==4 and len(anchor['padded'])==3
    assert w['waves']==500 and w['episodes']==pair['episodes']==2000 and w['violations']==0
    assert w['success']==pair['success'] and w['long_success']==pair['long']
    assert s['suite_success']==pair['suite_success']
    for k in ('episodes','success','requests','steps','batches','physical_calls','full_last','split_last','padding','switches'):
        assert w[k]==s[k],k
    assert w['logical_calls']==42*w['requests'] and w['full_last']+w['split_last']==w['requests']
    assert w['mask_counts']==s['masks'] and w['proposal_counts']==s['proposal_counts']
    assert len(w['per_wave_sha256'])==len(list(Path('recordings').glob('wave_*.json')))==500
    assert all(digest(Path('recordings')/k)==h for k,h in w['per_wave_sha256'].items())
    for i in REPEATS:assert len({comparable(checked(stage,i)['rows']) for stage in ['formal','repeatA','repeatB']})==1
    req=rows('requests')
    assert len(req)==w['requests'] and all(int(r['last_depth']) in (27,30) and int(r['physical_calls_B4']) in range(42,49) for r in req)
    assert all(int(r['first_depth'])+int(r['last_depth'])==42 and r['U']==(r['proposal'] if float(r['gate'])>0 else 'P42') for r in req)
    assert collections.Counter(r['U'] for r in req)==collections.Counter(s['masks'])
    assert len(rows('episodes'))==2000 and len(rows('per_task_time'))==40 and len(rows('routes'))==840
    latency=verify()
    assert latency['protocol']['deployment']==expected and latency['protocol']['warmup']==20
    assert len(rows('b1_paired'))==5 and len(latency['cases'])==6 and all(z['n']==120 for z in latency['cases'].values())
    assert {z['case'] for z in rows('module_latency')}==set(latency['cases'])
    proof=dict(status='PASS',signature=run['signature'],deployment=deploy['signature'],router=digest('weights/router.pt'),
       waves=w['waves'],episodes=2000,success=w['success'],long=w['long_success'],requests=len(req),violations=0,
       split_last=w['split_last'],full_last=w['full_last'],physical=w['physical_calls'],logical=w['logical_calls'],
       labels=label['signature'],paired=label['main'],fit=fit['signature'],selected_lambda=fit['lambda'],
       timing=latency['signature'],timing_uuid=latency['uuid'],paired_rows=len(rows('paired')),
       files={str(f):digest(f) for f in list(sorted(Path('results').glob('*.csv')))+
              [Path(x) for x in ['results/summary.json','checks/waves_audit.json','checks/audit_fit.json','checks/pairs_audit.json',
                  'checks/labels.json','checks/repeat.json','results/final.md','review/diagnosis.md','reproduce_commands.sh']]})
    if sys.argv[1:]:
        assert read('checks/acceptance.json')==proof and digest('RETURN.md')==digest('results/final.md')
    else:atomic(Path('checks/acceptance.json'),proof)
    print('R17 PASS',w['success'],w['long_success'],fit['lambda'],latency['uuid'])
if __name__=='__main__':main()
