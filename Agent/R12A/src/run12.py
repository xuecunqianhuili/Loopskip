"""Resume control for gates and generation. No services or network rendezvous."""
from base12 import *
from protocol12 import *
from manage12 import *
from shards12 import *
import signal
def recovery_test(spec,routes):
    d=gate_dir(spec,routes,'initial')
    path=tree(spec['version'],routes)
    assert complete_g1(spec,routes)
    while not (d/'G3.json').exists():
        elig=launchable()
        if not elig:
            status(stage='G3_WAIT_CAPACITY',devices=[],blocked=['reserve or B1'])
            time.sleep(90);continue
        dev=elig[0];i=dev['i']
        mode='restart' if (path/'before.json').exists() else 'crash'
        status(stage='G3_'+mode.upper(),devices=[dev],blocked=[],recovery='bash reproduce_commands.sh resume')
        if mode=='crash':os.environ['R12A_CRASH_TEST_CHILD']=str(os.getpid())
        child=spawn('worker12',[spec['version'],routes,i,mode],dev,'recovery_'+mode)
        os.environ.pop('R12A_CRASH_TEST_CHILD',None)
        code=child.wait()
        log('logs/restart.jsonl',dict(mode=mode,code=code,pid=child.pid,gpu=i))
        if code==75:
            if state11()['routes']!=routes or state11()['model']!=spec['model']:return False
            time.sleep(15);continue
        assert code==(-signal.SIGKILL if mode=='crash' else 0),(mode,code)
        assert (path/'before.json').exists()
    status(stage='G3_PASS',devices=[],workers={})
    return True
def rebuild(spec,routes):
    version=spec['version']
    queue=local(OUT/'runtime'/version/'queue'/'x').parent
    done=table(spec,rehash=True,recover=True)
    old=sorted(queue.glob('*.json'))
    if old:
        dest=local(queue.parent/f'old-{time.time_ns()}'/'x').parent
        for p in old:os.rename(p,dest/p.name)
    for split,a,b in ranges(spec,done):
        save(queue/f'{split}-{a:05d}.json',dict(version=version,routes=routes,first=a,end=b,split=split))
    fsdir(queue)
    return queue
def progress(spec,routes,workers,stage,blocked=None):
    version=spec['version']
    done=table(spec,False)
    shards=list({(m['split'],m['first']):m for m in done.values()}.values())
    now_s=time.time()
    count=sum(m['count'] for m in shards)
    start=min((m['started'] for m in shards),default=now_s)
    elapsed=now_s-start
    rate=count/max(elapsed,1e-6)
    recent=[m for m in shards if m['completed']>=now_s-120]
    current=sum(m['count'] for m in recent)/max(1,min(elapsed,120))
    routes_done={r:sum(m['count'] for m in shards if r in m['routes']) for r in 'SAB'}
    routes_done.update(dev_audit=sum(m['count'] for m in shards if m['split']=='dev'),features=count)
    per=read('checks/probe.json')['samples_s']
    remaining=read('plans/index.json')['windows']-count
    effective=current or per*len(workers)
    eta=now(now_s+remaining/effective) if effective else None
    active={str(i):w.pid for i,(w,_) in workers.items() if w.poll() is None}
    peak=max([read('checks/probe.json')['observed_MiB']]+[read(x)['reserved_MiB'] for x in (OUT/'runtime'/version).glob('live-*.json')])
    status(stage=stage,workers=active,devices=[d for w,d in workers.values() if w.poll() is None],R11=state11(),current_version=version,
      weights={spec['model']:spec['sha256'],'stats':STAT_SHA},routes=routes,progress=routes_done,committed_batches=len(done),committed_shards=len(shards),
      samples_s=rate,recent_samples_s=current,peak_MiB=peak,ETA=eta,blocked=blocked or [],recovery=dict(command='bash reproduce_commands.sh resume',next=next(ranges(spec,done),None)),wall_s=now_s-read('logs/start.json')['started'])
    print(now(),stage,active,len(done),count,rate,eta)
    return count
def schedule(spec,routes):
    assert read(gate_dir(spec,routes,'initial')/'G3.json')['status']=='PASS'
    queue=rebuild(spec,routes);version=spec['version']
    active={};backoff={};next_snapshot=0;next_report=0;fail=[];last=''
    while True:
        s=state11()
        change=s['model']!=spec['model'] or s['routes']!=routes or s.get('stop') or s.get('pending')
        for i,(w,dev) in list(active.items()):
            code=w.poll()
            if code is None:continue
            del active[i]
            log('logs/processes.jsonl',dict(event='exit',pid=w.pid,gpu=i,code=code))
            if code not in [0,75,76]:fail.append((i,code))
            backoff[i]=time.monotonic()+(90 if code==75 else 10)
            next_report=0
        todo=list(queue.glob('*.json'))
        if not active:
            if fail:raise RuntimeError(f'worker failures {fail}')
            if change:return False
            if not todo:
                total=progress(spec,routes,active,'CANDIDATE_VALIDATION')
                assert total==read('plans/index.json')['windows']
                return True
        tick=time.monotonic()
        if todo and tick>=next_snapshot and not change and not fail:
            for d in launchable():
                i=d['i']
                if len(active)>=len(todo):break
                if i in active or tick<backoff.get(i,0):continue
                w=spawn('worker12',[version,routes,i,'generate'],d,'main')
                active[i]=(w,d);next_report=0
                time.sleep(2)
            next_snapshot=tick+90
        if tick>=next_report:
            stage='GENERATING' if active else 'WAIT_CAPACITY'
            progress(spec,routes,active,stage,[] if active else ['R11/R10F memory reserve, B1 or cooldown'])
            next_report=tick+90
        time.sleep(3 if active else 30)
def run(spec,routes):
    if not g1(spec,routes):return False
    if not recovery_test(spec,routes):return False
    return schedule(spec,routes)
if __name__=='__main__':
    with lock('runtime/manager.lock'):
        s=state11();assert not s.get('pending') and not s.get('stop')
        spec=get_spec(read('STATUS.json')['current_version'])
        assert s['model']==spec['model']
        run(spec,s['routes'])
