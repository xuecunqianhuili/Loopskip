"""Drive training, clean reload, cold starts, scoring and inference timing."""
from pathlib import Path
from collections import Counter,defaultdict
import datetime,sys,os,time,json
from evalproto import D,REPEATS,digest,read,canonical,atomic,now,MAP

def hours(replace):
    # Count overlapping GPU processes separately and also merge intervals by UUID.
    stages=Counter();by_gpu=defaultdict(list);starts={};ledger=[]
    for line in Path('logs/jobs.jsonl').read_text().splitlines():
        x=json.loads(line)
        if x['gpu'] is None:continue
        if 'argv' in x:starts[x['log']]=x
        else:
            y=starts.pop(x['log'])
            assert y['pid']==x['pid'] and y['gpu']==x['gpu']
            begin=y['unix']
            if x['job']=='production':
                lines=Path(x['log']).read_text(errors='replace').splitlines()
                if any('waiting without CUDA' in line for line in lines):
                    admitted=[float(line.split()[-1]) for line in lines if line.startswith('R21 admission ready') and 'unix' in line]
                    if not admitted and not any('certified ' in line for line in lines):continue
                    if admitted:begin=admitted[0]
            ledger.append(dict(pid=x['pid'],gpu=x['gpu'],stage=x['job'],start=begin,end=x['unix'],rc=x['rc'],log=x['log']))
    # Standalone GPU qualification, prior to the main supervisor.
    if Path('checks/preflight3.json').exists():
        f=Path('logs/preflight3.log')
        ledger.append(dict(pid=2683176,gpu=3,stage='preflight',start=float(os.popen('stat -c %W logs/preflight3.log').read().strip()),
            end=Path('checks/preflight3.json').stat().st_mtime,rc=0,log=str(f)))
    # The four starter servers remain resident for production.
    if Path('logs/heartbeat.jsonl').exists():
        boundaries=[datetime.datetime.fromisoformat(x['phase_start']).timestamp()
                    for x in map(json.loads,Path('logs/heartbeat.jsonl').read_text().splitlines())
                    if x['stage']=='production']
        for v in list(ledger):
            start=next((t for t in boundaries if v['start']<t<v['end']),None)
            if start and v['stage']=='smoke':
                ledger.append(dict(v,stage='production',start=start))
                v['end']=start
    for v in ledger:
        stages[v['stage']]+=(v['end']-v['start'])/3600
        by_gpu[v['gpu']].append((v['start'],v['end']))
    merged={}
    for g,ints in by_gpu.items():
        s=0;stop=0
        for a,b in sorted(ints):
            s+=max(0,b-max(a,stop));stop=max(stop,b)
        merged[str(g)]=s/3600
    replace('results/gpu_hours.json',dict(total=sum(stages.values()),by_stage=dict(stages),by_gpu=merged,
        union=sum(merged.values()),processes=ledger,unclosed=list(starts),note='Process wall hours including startup. Preflight approximate. Union merges overlapping same-card leases. In-flight or incomplete process records excluded.'))

def advance(fleet,c,phase,beat,update,replace,S):
    import eval21,admission21
    c.sup.runnable=admission21.runnable
    gate=Path('src/sitecustomize.py')
    if gate.exists() and 'reserve21' in gate.read_text():
        gate.replace('review/initial_controller_admission.py')
    phase('LABELS')
    import fcntl
    with open('run/control_audit.lock','a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        c.run('per_control',['src/control_audit21.py'])
    c.run('labels',['src/labels21.py'])
    c.run('label_check',['src/labels21.py','--readonly'])
    assert read('checks/labels.json')['status']=='PASS'
    phase('FIT')
    c.run('fit',['src/fit21.py','fit'],True)
    locked=read('plans/deployment.json');receipt=read('checks/reload.json')
    assert receipt['status']=='PASS' and receipt['signature']==locked['signature']
    signatures={k:eval21.signature(k) for k in eval21.CASES}
    spec=dict(name='R21',deployment=locked['signature'],inference=signatures,
              protocol=digest('plans/protocol.json'),evidence=digest('checks/reload.json'),
              old=digest('checks/old.json'),labels=digest('checks/labels.json'),history=digest('checks/history.json'))
    atomic(D/'plans/run.json',dict(spec=spec,signature=canonical(spec)))
    update(deployment=locked['signature'],dev_mean=locked['dev_mean'],dev_proportions=locked['proportions'])
    timing_done=False;timing_failures=0
    def timing():
        nonlocal timing_done,timing_failures
        p=fleet.timing
        if p is not None:
            if p.poll() is None:
                if time.time()-p.path.stat().st_mtime<1800:return
                r=c.terminate(p)
            else:r=c.finish(p,False)
            fleet.timing=None
            if r['rc']:
                timing_failures+=1
                c.cooling[p.card]=time.time()+120
                update(timing='B1_PENDING',timing_failure=r['log'])
                if not c.transient(r):timing_done=True
        if timing_done:return
        if Path('results/latency.json').exists():
            c.run('timing_check',['src/latency21.py','--verify'])
            update(timing='PASS');timing_done=True;return
        candidates=c.ready(fleet.dev,11700)
        pin=Path('results/latency_raw/device.json')
        if pin.exists():candidates=[g for g in candidates if g==read(pin)['gpu']]
        if not candidates or (S['stage']!='B1_PENDING' and not fleet.workers and len(candidates)<2):return
        def rank(g):
            n=len(list(Path('results/latency_raw',str(g)).glob('plain_*.json')))
            return (n,-fleet.dev[g]['util'],fleet.dev[g]['free'])
        g=max(candidates,key=rank)
        fleet.timing=c.spawn('timing',['src/latency21.py'],g)
        update(timing='RUNNING',timing_gpu=g)
    fleet.poll_timing=timing
    for stage in ('repeatA','repeatB'):
        fleet.scan=0
        fleet.group(stage,[(k,w) for w in REPEATS for k in eval21.CASES])
    c.run('cold_check',['src/eval21.py','audit_repeat'])
    assert read('checks/repeat.json')['status']=='PASS'
    fleet.scan=0
    fleet.group('formal',[(k,w) for w in range(500) for k in eval21.CASES])
    assert S['waves']==1000
    phase('VERIFY')
    c.run('control_recheck',['src/control_audit21.py','--readonly'])
    c.run('old_recheck',['src/old21.py','--readonly'])
    c.run('labels_recheck',['src/labels21.py','--readonly'])
    c.run('repeat_recheck',['src/eval21.py','audit_repeat','--readonly'])
    c.run('fit_recheck',['src/fit21.py','verify'],True)
    def report():
        hours(replace)
        c.run('report',['src/report21.py'])
        c.run('report_check',['src/report21.py','--readonly'])
        text=Path('RETURN.md').read_text()
        assert 'Adaptive' in text and 'Shuffle' in text and 'R17' in text
        update(report_sha256=digest('RETURN.md'))
        print('Report read back',text[:1800])
    timing()
    if S['timing']!='PASS':
        phase('B1_PENDING');report()
        while not timing_done:
            fleet.dev=c.scan();timing()
            if not timing_done:time.sleep(25)
        if S['timing']!='PASS':raise RuntimeError('B1_PENDING, closed-loop report committed. See timing logs.')
    phase('FINAL_AUDIT')
    report()
    assert read('checks/report.json')['status']=='PASS'
    c.run('independent',['src/final21.py'])
    assert read('checks/independent.json')['status']=='PASS'
    paths=[Path(s) for s in ('RETURN.md','env.sh','launch.sh','run_all.sh','reproduce.sh','status.sh')]
    for root in ('src','plans','weights','results','checks','recordings','collection','checkpoints'):
        paths.extend(p for p in Path(root).rglob('*') if p.is_file() and p.suffix not in ('.lock','.tmp','.pyc'))
    atomic(Path('DONE'),''.join(f'{digest(p)}  {p}\n' for p in sorted(paths)).encode(),raw=True)
    c.sp.run(['sha256sum','--status','-c','DONE'],check=True)
    update(stage='DONE',verified=now(),timing='PASS',eta=None,episodes=4000,report_sha256=digest('RETURN.md'))
    beat()
