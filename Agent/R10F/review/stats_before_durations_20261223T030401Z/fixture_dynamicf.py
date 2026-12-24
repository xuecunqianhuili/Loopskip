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
