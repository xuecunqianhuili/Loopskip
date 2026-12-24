"""Queue timing and accepted-worker journal checks, independent of the scheduler."""
from collections import defaultdict
import json,math,datetime
from rev_history import OUT, read, digest, canonical


def sessions(case,spec,run):
    root=OUT/'logs'/case/'formal'
    files=sorted(root.glob('*/session.json'))
    signed={str(f.relative_to(OUT)):digest(f) for f in files}
    assert signed==run['sessions'] and files
    records=[]
    for f in files:
        rec=read(f)
        assert rec['signature']==spec and rec['case']==case and rec['stage']=='formal'
        assert rec['net_s']>=0 and rec['wait_s']>=0 and rec['last']>=rec['start']
        records.append(rec)
    net=sum(r['net_s'] for r in records)
    wait=sum(r['wait_s'] for r in records)
    wall=records[-1]['last']-records[0]['start']
    assert all(math.isclose(run[k],t,rel_tol=1.e-12) for k,t in (
        ('net_execution_s',net),('full_elapsed_s',wall),('interruption_s',wall-net),
        ('episodes_per_hour',7200000/net),('wait_s',wait)))
    logs={str(f.relative_to(OUT)):digest(f) for f in sorted(root.glob('*/gpu*_events.jsonl'))}
    assert logs
    return canonical(dict(sessions=signed,journals=logs))


class Journal:
    def __init__(self):
        self.events=defaultdict(list)
        self.sessions={}

    def inspect(self,case,x,stage,w):
        e=x['execution']
        g=e['physical']['gpu']
        pid=e['worker_pid']
        folder=OUT/'logs'/case/stage/str(e['attempt'])
        file=folder/f'gpu{g}_events.jsonl'
        if file not in self.sessions:
            self.sessions[file]=read(folder/'session.json')
            with file.open() as stream:
                for line in stream:
                    if not line.endswith('\n'): break
                    event=json.loads(line)
                    if event['phase'] in ('wave_start','dispatched','slot_end','committed'):
                        self.events[file,event['pid'],event['wave']].append(event)
        accepted=self.events[file,pid,w]
        rec=self.sessions[file]
        assert rec['signature']==e['signature']
        assert rec['workers'][str(pid)]['gpu']==g
        # A crash after atomic publication but before manager acknowledgement can lose the final assignment snapshot.
        dispatched=[r for r in rec['assignments'] if (r['worker'],r['device'],r['wave'])==(pid,g,w)]
        assert len(dispatched)<=1
        assert accepted and accepted[0]['phase']=='wave_start'
        assert accepted[0]['logical']==e['topology'] and accepted[0]['physical']==e['physical']
        rows=x['rows']
        sent=[z for z in accepted if z['phase']=='dispatched']
        assert len(sent)==max(r['requests'] for r in rows)
        for j,z in enumerate(sent):
            active=[r for r in rows if r['requests']>j]
            assert z['active']==[r['slot'] for r in active] and z['plan']==j
            assert z['call_trace']==active[0]['call_trace'][j] and z['batch_ms']==active[0]['batch_ms'][j]
            assert z['hashes']==[r['plan_sha256'][j] for r in active]
        done=[z for z in accepted if z['phase']=='slot_end']
        assert sorted(z['slot'] for z in done)==list(range(4))
        for item in done:
            assert all(rows[item['slot']][k]==item[k] for k in ('terminal','steps','action_sha256'))
        commits=[z for z in accepted if z['phase']=='committed']
        assert len(commits)<=1 and all(z['sha256']==x['sha256'] for z in commits)
        assert math.isclose(x['wave_s'],(x['end_unix_ns']-x['start_unix_ns'])*1.e-9,rel_tol=1.e-12)
        return len(commits),len(dispatched)


def failure_index(finished):
    """Journal-only infrastructure events. No outcomes, partial success counts or inferred timeouts."""
    records=[]
    for file in sorted((OUT/'logs').glob('*/*/*/session.json')):
        item=read(file)
        case=item['case']
        stage=item['stage']
        for error in item['errors']:
            w=error.get('wave')
            g=error['gpu']
            log=file.parent/f'gpu{g}.log'
            snippet=error.get('log','').lower()
            cause='CUDA OOM' if 'out of memory' in snippet else 'EGL' if 'egl_bad_alloc' in snippet else 'process_or_IPC'
            row=dict(case=case,stage=stage,attempt=file.parent.name,utc=error['time'],gpu=g,rc=error['rc'],
                     wave=w,category=cause,log=str(log.relative_to(OUT)),resolution='outside_wave',
                     accepted_gpu='NA',accepted_worker_pid='NA',accepted_wave_sha256='NA')
            if type(w) is int:
                base=OUT/'recordings'/case if stage=='formal' else OUT/'checks/repeat'/case/stage
                path=base/f'wave_{w:03d}.json'
                row['resolution']='uncommitted'
                if path.is_file():
                    wave=read(path)
                    ex=wave['execution']
                    assert ex['signature']==item['signature'] and wave['sha256']==canonical(wave['rows'])
                    failed=[a['worker'] for a in item['assignments'] if a['device']==g and a['wave']==w and a['start']<=datetime.datetime.fromisoformat(error['time']).timestamp()]
                    existing=ex['attempt']==file.parent.name and failed and failed[-1]==ex['worker_pid']
                    row.update(resolution='committed_before_exit' if existing else 'recovered',
                               accepted_gpu=ex['physical']['gpu'],accepted_worker_pid=ex['worker_pid'],accepted_wave_sha256=digest(path))
                elif case in finished:
                    raise AssertionError(f'{case} lacks recovery evidence for {path}')
            records.append(row)
    return records
