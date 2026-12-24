"""Test-only CPU fixture for mixed fixed and migrated waves, no environment or GPU access."""
import csv
import json
import shutil
from common import OUT,read,save,digest,canonical


def migrate(root):
    pl=read(root/'plans/waves.json')['protocol']
    stage=root/'checks/repeat/F5_42/repeatB/wave_000.json'
    base=root/'checks/repeat/F3_42/repeatA'
    plan=read(OUT/'plans/dynamic.json')
    files=[*plan['code'],'plans/dynamic_request.md']
    for rel in files:
        shutil.copyfile(OUT/rel,root/rel)
    plan['prior_files']={str(p.relative_to(root)):digest(p) for p in (root/'checks/repeat').glob('*/*/wave_*.json') if p!=stage}
    save(root/'plans/dynamic.json',plan)
    dyn=plan['dynamic_sha256']
    gate=root/'checks/transfer_gpu4.json'
    def process(case,phase,attempt,worker,parts):
        manager=int(attempt)+10000
        pid=manager+100
        key=str(worker)
        physical=dict(pl['topology'][4],worker=worker)
        job=root/f'logs/eval/{case}/{phase}/{attempt}/execution.json'
        command=[pl['version']['executable'],'src/dynworker.py',case,phase,attempt,str(manager),'15',key]
        target=dict(gpu=4,pid=pid,cmd=command)
        save(job,dict(attempt=attempt,case=case,stage=phase,manager=manager,elapsed=0.,
            adapter_sha256=plan['adapter_sha256'],dynamic_sha256=dyn,processes={key:target},
            planned={key:list(parts)},transfer_sha256={key:digest(gate)} if gate.exists() else {}))
        with (job.parent/f'gpu{key}_events.jsonl').open('w') as stream:
            def log(event,**kwargs):
                print(json.dumps(dict(phase=event,gpu=4,pid=pid,**kwargs)),file=stream)
            log('check_device',physical=physical,protocol_sha256=plan['protocol_sha256'],dynamic_sha256=dyn)
            for wave,(src,dst) in parts.items():
                data=read(src)
                rows=data['rows']
                for r in rows:
                    r.update(physical=physical)
                ex=data['execution']
                ex.update(attempt=attempt,physical=physical,dynamic_sha256=dyn,worker_pid=pid,started='2026-12-23T03:00:00+00:00')
                log('wave_start',physical=physical,wave=wave,logical=ex['topology'])
                for j in range(max(r['requests'] for r in rows)):
                    live=[r for r in rows if r['requests']>j]
                    log('dispatched',wave=wave,plan=j,active=[r['slot'] for r in live],
                        hashes=[r['plan_sha256'][j] for r in live],batch_ms=live[0]['batch_ms'][j],call_trace=live[0]['call_trace'][j])
                data.update(end='2026-12-23T02:59:59+00:00' if phase=='transfer' else '2026-12-23T03:00:03+00:00',sha256=canonical(rows))
                if phase=='transfer':
                    ex.update(started='2026-12-23T02:59:00+00:00')
                save(dst,data)
        return str(job.relative_to(root)),pid
    transfer={w:(base/f'wave_{w:03d}.json',root/f'checks/transfer/F3_42/gpu4/wave_{w:03d}.json') for w in (0,62)}
    process('F3_42','transfer','1004',4,transfer)
    save(gate,dict(status='PASS',waves=[0,62],gpu=4,utc='2026-12-23T03:00:00+00:00',dynamic_sha256=dyn,
        protocol_sha256=plan['protocol_sha256'],topology_sha256=plan['logical_topology'],
        files={str(w):digest(b) for w,(a,b) in transfer.items()},history={str(w):digest(a) for w,(a,b) in transfer.items()}))
    summary=root/'checks/repeat_F5_42.json'
    _,pid=process('F5_42','repeatB','1044','4.1',{0:(stage,stage)})
    r=read(summary)
    wave=r['waves'][0]
    wave['attempts'][1]='1044'
    wave['files'][1]=digest(stage)
    wave['workers'][1]=pid
    save(summary,r)
    restart=root/'checks/restart_F5_42.json'
    save(restart,dict(read(restart),repeat_sha256=digest(summary)))
    formal=root/'recordings/F5_42/wave_000.json'
    path,_=process('F5_42','formal','1045','4.2',{0:(formal,formal)})
    eps=root/'results/F5_42/episodes.jsonl'
    old=eps.read_text().splitlines(keepends=True)
    eps.write_text(''.join(json.dumps(r)+'\n' for r in read(formal)['rows'])+''.join(old[4:]))
    run=eps.parent/'run.json'
    meta=read(run)
    meta['attempts'].append(path)
    meta['episodes_sha256']=digest(eps)
    save(run,meta)
    receipt=root/'checks/G4_F5_42.json'
    proof=read(receipt)
    proof['cases']['F5_42'].update(run_sha256=digest(run),episodes_sha256=digest(eps),
        repeat_sha256=digest(summary),restart_sha256=digest(restart))
    save(receipt,proof)
    final=root/'checks/G4.json'
    data=read(final)
    data['cases']['F5_42']=digest(receipt)
    save(final,data)


def make_time_receipts(root):
    """Synthetic elapsed records exercising overlapping stages, older launchers and queue signatures."""
    from datetime import datetime,timedelta,timezone
    import durationsf as dur
    for src in ('durationsf.py','dynpool.py','wavequeue.py','rollingf.py'):
        shutil.copyfile(OUT/'src'/src,root/'src'/src)
    legacy='f38e1cc86f4dd371c4499c096d75a6955cbe35eb05da9fd81dafec5b007cd337'
    backup=f'review/dyn_versions/{legacy}.txt'
    (root/backup).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(OUT/backup,root/backup)
    # Only the test tree contains these artificial timestamps.
    ref=datetime(2026,12,23,3,0,0,tzinfo=timezone.utc)
    def t(offset):
        return (ref+timedelta(seconds=offset)).isoformat()
    def lines(file,data):
        (root/'logs'/file).write_text(''.join(json.dumps(d)+'\n' for d in data))
    fake=[dict(label='TRAIN',started=t(-15010),ended=t(-10060),rc=0,elapsed=4950.),
          dict(label='G3_verify',started=t(-15500),ended=t(-15460),rc=0,elapsed=40.),
          dict(label='B1_EARLY',started=t(-10190),ended=t(-10050),rc=0,elapsed=140.)]
    lines('execution.jsonl',fake)
    lines('commands.jsonl',fake)
    lines('stages.jsonl',[dict(stage='WAIT_HISTORY',utc=t(-10200)),dict(stage='G4',utc=t(-9950))])
    design=read(root/'plans/design.json')
    cases=design['reference']+design['formal']
    for p in sorted((root/'logs/eval').glob('*/*/*/execution.json')):
        r=read(p)
        c=cases.index(r['case'])
        start=0
        if r['stage']=='transfer':
            start=-60
            r['elapsed']=60.
        elif r['stage']=='formal':
            start=4000*(c-3)
            if r['attempt']=='1045':
                start+=3604
                r['elapsed']=20.
            if r['attempt']=='1040':
                r['elapsed']-=20.
        else:
            start=-9500+c*50+int(r['attempt'][-1])*10
            if r['attempt']=='1003': start=-3600
            if r['attempt']=='1044':
                start=0
                r['elapsed']=60.
            if r['attempt']=='1043':
                r['elapsed']-=60.
        if r.get('dynamic_sha256') and r['stage']!='transfer':
            if r['stage']=='repeatB':
                # A failed resident returned no commit. A second resident completed the identical unit.
                worker='4.3'
                bad=dict(r['processes']['4.1'])
                bad.update(pid=887766,cmd=bad['cmd'][:-1]+[worker])
                r['processes'][worker]=bad
                r['transfer_sha256'][worker]=r['transfer_sha256']['4.1']
                r['planned']={worker:[0],**r['planned']}
                r.update(infrastructure_failure=True,faults={worker:dict(code=1,wave=0,reason='CUDA out of memory')})
                source=p.parent/f'gpu{worker}_events.jsonl'
                slots=read(root/'plans/waves.json')['protocol']['waves'][0]['slots']
                events=[dict(phase='wave_start',slots=slots),dict(phase='dispatched',plan=0),dict(phase='interrupted')]
                source.write_text(''.join(json.dumps(dict(e,pid=bad['pid'],gpu=4,wave=0))+'\n' for e in events))
                (p.parent/f'gpu{worker}.log').write_text('Synthetic CUDA out of memory')
            r['launcher_sha256']=legacy
            if r['stage']=='formal':
                r.update(launcher_sha256=digest(root/'src/dynpool.py'),queue_sha256=digest(root/'src/wavequeue.py'))
            r['assignments']=[dict(wave=w,worker=k,sec=1.) for k,ids in r['planned'].items() for w in ids]
        if r['case']=='C5_42' and r['stage']=='formal':
            r.update(launcher_sha256=digest(root/'src/rollingf.py'),gate_sha256=digest(root/'checks/restart_C5_42.json'),admissions=[])
        for q in r['processes'].values():
            q.update(start_s=.1,end_s=r['elapsed']-.25)
        r.update(utc=t(start),finished=t(start+r['elapsed']),status='COMPLETE')
        save(p,r)
    d=dur.estimate(root)
    assert d['resource_wait_s']==100. and d['transfer_s']==60. and d['transfer_overlap_s']==60.
    assert d['g4_union_s']<d['g4_s'] and len(d['staggered'])==1
    assert d['eval_interruption_s']==100.
    save(root/'checks/durations.json',d)
