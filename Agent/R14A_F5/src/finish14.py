"""Final consistency check connecting independent trajectory, offline and timing receipts."""
from status14 import D,write,bj
from report14 import table,sha,read,report
import collections,csv,json,re,os,hashlib
def finish():
    score=read('checks/rev_stats.json')
    rows=table('summary')
    status=read('STATUS.json')
    if len(rows)<10 or status.get('stage')!='complete':
        print('Open run, no final seal',status.get('stage'))
        return
    plan=read('plans/comparisons.json')
    assert score['status']=='PASS' and set(score['cases'])==set(rows)
    assert all(sha('results/'+f+'.csv')==h for f,h in score['tables'].items())
    pairs=table('paired','comparison')
    assert list(pairs)==['-'.join(v) for v in plan['contrasts_ordered']]
    assert sum(x['role']=='primary' for x in pairs.values())==1
    assert pairs['X30-R30']['role']=='primary'
    assert all(x['n']=='2000' for x in pairs.values())
    dev=collections.defaultdict(collections.Counter)
    with (D/'results/wave_devices.csv').open() as f:
        for x in csv.DictReader(f):
            dev[x['case']][x['uuid']]+=1
    tests=read('checks/step0.json')
    assert tests['status']=='PASS' and len(tests['traces'])==87
    assert read('checks/paths_review.json')['step0']['raw']==sha('checks/step0.json')
    assert read('checks/protocol.json')['spec']['model_sha256']==tests['model']==plan['weight']
    assert read('checks/rev_history.json')['status']=='PASS' and read('checks/replay_F150.json')['status']=='PASS'
    timing=read('checks/b1.json')
    assert timing['status']=='PASS' and timing['summary_sha256']==sha('results/b1.csv')
    latency=table('b1')
    offline=read('checks/offline.json')
    assert offline['status']=='PASS' and offline['summary_sha256']==sha('results/offline.json')
    assert offline['outputs']==960*(86+82)
    assert len(latency)==10
    official=0
    devices=set()
    net=wait=walls=0
    trials={}
    for case,q in rows.items():
        assert int(q['episodes'])==2000 and sum(dev[case].values())==500
        assert q['route']==latency[case]['route'] and int(latency[case]['n'])>=100
        assert q['model']=='F5' and q['action_blocks']==str(sum(map(int,q['calls'].split('+'))))
        assert sum(int(q[x]) for x in ['Spatial','Object','Goal','Long'])==int(q['success'])
        a=read(f'checks/rev_raw_{case}.json')
        assert a['status']=='PASS' and a['episodes']==2000 and a['waves']==500
        assert sha(f'checks/rev_raw_{case}.json')==score['sources'][case]
        if case=='F150':continue
        run=read(f'results/{case}/run.json')
        mark=read(f'checks/repeat_{case}.json')
        assert mark['status']=='PASS' and mark['excluded']==64 and mark['differences']==0
        assert run['model_sha256']==plan['weight'] and run['noise_sha256']==offline['noise_sha256']
        assert run['signature_sha256']==mark['spec']['signature_sha256']
        assert len(list((D/'recordings'/case).glob('wave_*.json')))==500
        assert len(list((D/'checks/repeat'/case).glob('*/wave_*.json')))==16
        official+=run['episodes']
        devices.update(dev[case])
        net+=run['net_execution_s'];wait+=run['wait_s'];walls+=run['full_elapsed_s']
        trials[case]=dict(waves_by_uuid=dev[case],net_s=run['net_execution_s'],wall_s=run['full_elapsed_s'],wait_s=run['wait_s'],
           sha256=run['signature_sha256'],gate=sha(f'checks/repeat_{case}.json'),episodes_sha256=run['episodes_sha256'])
    assert official==18000 and len(trials)==9
    with (D/'results/infrastructure.csv').open() as f:
        faults=list(csv.DictReader(f))
        assert all(r['resolution'] in ('committed_before_exit','recovered','outside_wave') for r in faults)
    assert all(sum(int(r['episodes']) for r in csv.DictReader((D/'results/per_task_time.csv').open()) if r['case']==k)==2000 for k in rows)
    assert score['verified']['rows']['per_task_time']==400
    assert all(sha(f'plans/{f.stem}.json')==f.read_text().split()[0] for f in (D/'plans').glob('*.sha256'))
    receipt=dict(status='PASS',completed_new=official,history=2000,excluded_new_cold_starts=64*len(trials),
            history_replay_distinct_episodes=32,offline_outputs=offline['outputs'],score=sha('checks/rev_stats.json'),
            timing=sha('checks/b1.json'),offline=sha('checks/offline.json'),sources=trials,
            full_formal_net_s=net,formal_elapsed_sum_s=walls,formal_wait_s=wait,
            gpu_uuids=sorted(devices),infrastructure_events=len(faults),comparisons=len(pairs),
            code={str(f.relative_to(D)):sha(f) for f in sorted([*list((D/'src').glob('*.py')),*list((D/'src').glob('*.sh')),D/'reproduce_commands.sh',D/'env.sh'])})
    write(D/'checks/acceptance.json',receipt)
    import time
    stamp=status.get('finished_beijing',bj())
    status.update(finished_beijing=stamp,beijing=bj(),verified_beijing=bj(),eta=stamp,net_s=net,wait_s=wait,formal_elapsed_sum_s=walls,
        throughput_waves_h=4500*3600/net,throughput_episodes_h=official*3600/net,total_new_episodes=official,
        offline_outputs=offline['outputs'],actual_gpu_uuids=sorted(devices),accepted_sha256=sha('checks/acceptance.json'),
        resume='complete; bash reproduce_commands.sh verify',audit_elapsed_s=time.time()-status['start'])
    write(D/'STATUS.json',status)
    report()
    text=(D/'RETURN.md').read_text()
    for dest in re.findall(r'\]\(([^)]*)\)',text):assert (D/dest).exists(),dest
    print('PASS',len(rows),'full cases,',official,'new episodes,',len(pairs),'contrasts,',offline['outputs'],'offline predictions')
if __name__=='__main__':finish()
