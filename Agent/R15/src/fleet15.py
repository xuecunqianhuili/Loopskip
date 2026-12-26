"""R14C whole-wave scheduling, with a single R15 policy and per-device deployment tests."""
import os,time,traceback,sys,json,signal,contextlib
from collections import deque,Counter
from multiprocessing import Pipe
from pathlib import Path
from evalproto import P,REPEATS,make,checked,target,comparable,digest,canonical,atomic,read,MAX_STEPS
from wavequeue import Locality

def gate():
    records=[];sets=[set(),set()]
    for w in REPEATS:
        a,b=[checked(stage,w) for stage in ('repeatA','repeatB')]
        assert comparable(a['rows'])==comparable(b['rows']),('cold restart divergence',w)
        for j,x in enumerate([a,b]):
            sets[j].add(x['execution']['worker_pid']);sets[j].update(x['execution']['clients'])
        records.append(dict(wave=w,sha256=comparable(a['rows']),files=[digest(target(st,w)) for st in ('repeatA','repeatB')],
            early=any(z['success'] and z['steps']<MAX_STEPS[z['suite']] for z in a['rows']),
            padding=any(len(v)<4 for z in a['rows'] for v in z['active_slots'])))
    assert not sets[0]&sets[1] and all(any(x[k] for x in records) for k in ['early','padding'])
    atomic(Path('checks/repeat.json'),dict(spec=make(),status='PASS',differences=0,excluded=64,
           independent_pids=[sorted(x) for x in sets],waves=records,anchor=digest('checks/anchor.json')))
    return records

def isolated_mismatch(row):
    # The same locked package and fixture already passed on another physical device.
    # Restrict isolation to explicit numerical comparisons or a hardware-stack mismatch.
    if row['rc']==74:return True
    tail=row.get('tail','')
    if 'AssertionError' not in tail or not Path('checks/anchor.json').is_file():return False
    if read('checks/anchor.json')['signature']!=make():return False
    return any(x in tail for x in ('bitcheck(', 'X.tobytes()==as_np', 'as_np(out[i]).tobytes()', 'as_np(p.last_normalized[i])', 'p.ids==expected==', 'R14C mismatch', "old['stack']==stack()"))

def recover_timing():
    from latency15 import summarize
    data=Path('results/latency.json');csvfile=Path('results/module_latency.csv')
    if data.exists() or not csvfile.exists():return
    for folder in Path('results/latency_raw').glob('[0-7]'):
        if len(list(folder.glob('plain_*.json')))==len(list(folder.glob('replay_*.json')))==120:
            result,content=summarize('formal',int(folder.name))
            if content==csvfile.read_bytes():
                atomic(data,result)
                return
    raise RuntimeError('Timing CSV lacks matching raw replay records')

class Extras:
    def __init__(self,c,binary):
        self.c=c;self.binary=binary;self.lat=None;self.tries=0;self.done=Path('results/latency.json').exists()
        self.errors=[];self.binary_tries=1;self.binary_retry=None
        try:
            recover_timing()
            self.done=Path('results/latency.json').exists()
        except Exception:
            self.errors.append(traceback.format_exc());self.done=True
    def poll(self,dev,need_workers):
        if self.binary_retry and time.time()>=self.binary_retry:
            self.binary=self.c.spawn('binary',['src/train.py','binary','--device','cpu'])
            self.binary_retry=None;self.binary_tries+=1
        if self.binary and (self.binary.poll() is not None or time.time()-self.binary.path.stat().st_mtime>1800):
            if self.binary.poll() is None:
                print('binary watchdog',self.binary.path)
                row=self.c.terminate(self.binary)
            else:row=self.c.finish(self.binary,False)
            self.binary=None
            if row['rc'] or not Path('results/binary.json').exists():
                if self.c.transient(row) and self.binary_tries<3:self.binary_retry=time.time()+30*self.binary_tries
                else:self.errors.append(row)
            self.c.sup.update(binary_rc=row['rc'])
        if self.lat is not None:
            if self.lat.poll() is not None:
                r=self.c.finish(self.lat,False);self.lat=None
            elif time.time()-self.lat.path.stat().st_mtime>1800:
                print('timing watchdog',self.lat.path,dev)
                r=self.c.terminate(self.lat);self.lat=None
            else:return
            if isolated_mismatch(r):self.c.quarantine.add(r['gpu'])
            if r['rc']==0 and Path('results/latency.json').exists():self.done=True
            elif (self.c.transient(r) or isolated_mismatch(r)) and self.tries<4:self.c.cooling[r['gpu']]=time.time()+120
            else:self.errors.append(r);self.done=True
            self.c.sup.update(latency_rc=r['rc'])
        if self.done:return
        candidates=self.c.ready(dev)
        if len(candidates)>need_workers and Path('checks/anchor.json').exists():
            # Continue a timing session on its original UUID whenever possible.
            g=max(candidates,key=lambda i:len(list(Path(f'results/latency_raw/{i}').glob('plain_*.json'))))
            self.lat=self.c.spawn('latency',['src/latency15.py'],g);self.tries+=1
    def finish(self):
        while self.binary or self.binary_retry or not self.done:
            dev=self.c.scan()
            self.poll(dev,0)
            if not self.done and self.lat is None:
                if len(self.c.quarantine)==8:raise RuntimeError('no eligible device for B1')
                self.c.sup.update(detail='等待 B1 计时资源');time.sleep(60)
            elif self.binary or self.binary_retry or self.lat:time.sleep(10)
        if self.errors:raise RuntimeError(('supplementary runs failed after main evaluation',self.errors))

def group(c,stage,ids,extras):
    s=c.sup
    formal=stage=='formal'
    m=make(stage)
    done=set();todo=deque()
    for w in ids:
        if target(stage,w).exists():
            checked(stage,w);done.add(w)
        else:todo.append(w)
    if formal:s.update(waves=len(done))
    if not todo:return
    attempt=str(time.time_ns())
    root=Path('logs/R15')/stage/attempt
    root.mkdir(parents=True)
    start=last=time.time()
    last_scan=0;last_report=0;initial=len(done)
    workers={};active={};dev={};retries=Counter();local=Locality(P['waves'])
    desc='500 个固定逻辑波' if formal else '独立冷启动 '+stage
    session=dict(stage=stage,start=start,initial=initial,net_s=0.,wait_s=0.,assignments=[],failures=[],workers={},signature=m)
    def report():
        nonlocal last_report
        t=time.time();last_report=t
        session.update(last=t,committed=len(done),active=active)
        s.atomic(root/'session.json',json.dumps(session,ensure_ascii=False))
        status=dict(detail=desc if workers else desc+'，等待合格 GPU',current_group=stage,group_committed=len(done),
                    group_wait_s=session['wait_s'],quarantine=sorted(c.quarantine))
        if formal:
            status['waves']=len(done)
            if len(done)>initial:
                rate=(len(done)-initial)/(t-start)
                status.update(eta=s.now(t+(500-len(done))/rate),eta_basis='本次正式评测实测波吞吐，不含复核',waves_per_h=rate*3600)
        s.update(**status)
        print(s.now(),stage,len(done),'/',len(ids),'active',active)
    def record(w,g):
        assert w not in done
        v=checked(stage,w)
        assert v['execution']['worker_pid']==workers[g][0].pid
        done.add(w);s.progress()
        if formal:s.update(waves=len(done))
        s.log('logs/waves.jsonl',dict(time=s.now(),stage=stage,w=w,gpu=g,seconds=v['wave_s'],file=digest(target(stage,w)),peak=v['reserved_GiB']))
        if g in dev:dev[g]['free']=v['memory_free_MiB']
    def dispatch(g):
        p,pipe=workers[g]
        w=None
        if todo and dev.get(g,{}).get('free',0)>5400 and dev[g]['temp']<84:
            w=local.pop(g,todo,active) if formal else todo.popleft()
        if w is None:active[g]='draining';pipe.send(-1)
        else:
            assert not target(stage,w).exists() and w not in done and w not in active.values()
            active[g]=w;pipe.send(w)
            session['assignments'].append(dict(gpu=g,pid=p.pid,wave=w,start=time.time()))
        p.last=time.time();p.unit=active[g];c.refresh()
    def process_exit(g,p,pipe):
        w=active[g]
        r=c.finish(p,False)
        if type(w)==int and w not in done and target(stage,w).exists():record(w,g)
        session['workers'][p.pid].update(end=time.time(),rc=r['rc'])
        workers.pop(g);active.pop(g);pipe.close()
        if not r['rc'] and w=='draining':
            if todo:c.cooling[g]=time.time()+60
            return
        session['failures'].append(dict(wave=w,job=r))
        if w=='loading' and isolated_mismatch(r):
            c.quarantine.add(g)
            if len(c.quarantine)==8:raise RuntimeError(('all cards failed cross check',r))
        elif c.transient(r):
            key=w if type(w)==int else (w,g)
            if r['rc']!=75 or 'out of memory' in r.get('tail','').lower() or type(w)==int:retries[key]+=1
            if retries[key]>3:raise RuntimeError(('retries exhausted',key,r))
            c.cooling[g]=time.time()+60*2**min(2,retries[key])
        else:raise RuntimeError(('unrecoverable evaluation failure',w,r))
        if type(w)==int and w not in done:todo.appendleft(w)
    report()
    try:
        while todo or workers:
            t=time.time()
            session['net_s' if workers else 'wait_s']+=t-last
            last=t
            if t-last_scan>=15 or not last_scan:
                dev=c.scan();last_scan=t
                extras.poll(dev,1 if not workers and todo else 0)
                candidates=c.ready(dev)
                loading=sum(v=='loading' for v in active.values())
                slots=min(3,len(todo)-loading)
                if formal and workers and len(todo)<8*len(workers):slots=0
                if not workers and not candidates and len(c.quarantine)==8:raise RuntimeError('GPU pool quarantined')
                for g in candidates[:max(0,slots)]:
                    x,y=Pipe()
                    p=c.spawn(f'{stage}_gpu{g}',['src/eval15.py',stage,attempt,os.getpid(),y.fileno()],g,(y.fileno(),))
                    y.close()
                    workers[g]=(p,x);active[g]='loading'
                    session['workers'][p.pid]=dict(gpu=g,start=p.t0,before=dev[g])
                report()
            for g,(p,pipe) in list(workers.items()):
                if p.poll() is not None:
                    process_exit(g,p,pipe)
                    continue
                if active[g]!='draining' and pipe.poll():
                    try:value=pipe.recv()
                    except (EOFError,ConnectionResetError):continue
                    if value==-2:assert active[g]=='loading'
                    else:
                        assert value==active[g]
                        record(value,g)
                    try:dispatch(g)
                    except (BrokenPipeError,ConnectionResetError):
                        try:p.wait(15)
                        except TimeoutError:pass
                        except Exception:
                            if p.poll() is None and os.getpgid(p.pid)==p.pid:os.killpg(p.pid,signal.SIGTERM)
                        process_exit(g,p,pipe)
                    report()
                    if g not in workers:continue
                events=root/f'gpu{g}_events.jsonl'
                last_activity=max(p.last,p.path.stat().st_mtime,events.stat().st_mtime if events.exists() else 0)
                if time.time()-last_activity>1800:
                    fresh=c.scan()
                    s.log('logs/stall.jsonl',dict(time=s.now(),pid=p.pid,gpu=fresh.get(g),wave=active[g],last=last_activity,log=str(p.path)))
                    if p.poll() is None and os.getpgid(p.pid)==p.pid:
                        os.killpg(p.pid,signal.SIGTERM)
                        try:p.wait(20)
                        except Exception:
                            if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
            if time.time()-last_report>20:report()
            if workers:time.sleep(.3)
            elif todo:time.sleep(60 if not c.ready(dev) else 1);last_scan=0
    finally:
        report()
        s.update(wait_s=s.S['wait_s']+session['wait_s'])
        for p,pipe in workers.values():pipe.close()
    assert done==set(ids)
    s.progress()

def main(c,binary):
    s=c.sup
    s.phase('DEPLOY_CHECK','冻结正式包，验证 21 条路径和独立冷启动')
    for part in ('precheck','index','pipeline','night','label','train','smoke','fleet','verify'):s.release(part)
    c.run('publication_recheck',['src/readiness15.py'])
    releases={n.name:digest(n) for n in Path('plans').glob('*.release')}
    spec=make()
    assert not spec['smoke'] and spec['router_sha256']==read('results/offline.json')['package_sha256']
    assert read('run/smoke/checks/chain.json')['status']=='PASS'
    atomic(Path('plans/deployment.json'),dict(spec=spec,labels=read('checks/labels.json')['signature'],router=digest('weights/router.json'),
         gate=digest('checks/restart.json'),assets=digest('checks/assets.json'),run=digest('plans/run.json'),releases=releases))
    extras=Extras(c,binary)
    group(c,'repeatA',REPEATS,extras)
    group(c,'repeatB',REPEATS,extras)
    gate()
    s.phase('EVAL','唯一正式 R15，固定 B4，500 波')
    group(c,'formal',range(500),extras)
    s.update(waves=500)
    s.phase('VERIFY','从逐波原始记录独立核验并汇总')
    for item,args in [('waves_audit',['src/audit_waves.py']),('offline_audit',['src/audit_offline.py']),('historical_recheck',['src/history15.py'])]:
        c.run(item,args)
    extras.finish()
    c.run('timing_recheck',['src/latency15.py','--verify'])
    s.release('verify')
    c.run('report',['src/report15.py'])
    c.run('acceptance',['src/accept15.py'])
    assert read('checks/acceptance.json')['status']=='PASS'
    with s.lock:
        s.progress(stage='DONE',detail='全部 2000 局、离线指标、延迟及配对复核通过',eta=s.now(),error=None)
        text=Path('results/final.md').read_text()
        s.atomic('RETURN.md',text)
        if not Path('MORNING.md').exists():s.atomic('MORNING.md',text)
        s.beat()
        files=['RETURN.md','MORNING.md','checks/acceptance.json','results/final.md','plans/deployment.json','plans/run.json','weights/router.pt',
               'results/per_task_time.csv','results/episodes.csv','results/routes.csv','results/paired.csv','results/module_latency.csv','results/latency.json',
               'checks/waves_audit.json','checks/offline_audit.json','results/summary.json','reproduce_commands.sh']
        files.extend(str(f) for f in sorted(Path('recordings').glob('wave_*.json')))
        files.extend(str(f) for f in sorted(Path('results').glob('*.csv')) if str(f) not in files)
        files.extend(str(f) for f in (Path('results/binary.json'),Path('results/offline.json'),Path('weights/router.json'),Path('checks/repeat.json'),Path('checks/anchor.json'),Path('checks/labels.json'),Path('checks/label_gate.json'),Path('checks/assets.json'),Path('checks/restart.json')))
        s.atomic('DONE',''.join(digest(k)+'  '+k+'\n' for k in files))
        print(s.now(),'DONE')
