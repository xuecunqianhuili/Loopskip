"""tmux controller. Only local child processes are managed here."""
import fcntl,shutil,subprocess,time,traceback,threading
from common import *
from devices import now,snapshot
from dispatch08 import launch,gate
from watch08 import journal
from progress08 import update

def stage(name):
    print(now(),name,flush=True)
    row=dict(stage=name,utc=now(),controller=os.getpid())
    save(LOG/'pipeline.json',row)
    journal(LOG/'stages.jsonl',row)
    update()

def script(log,*args):
    with (LOG/log).open('a') as f:
        print(now(),args,file=f,flush=True)
        subprocess.run([sys.executable,*args],check=True,stdout=f,stderr=f)

def ready(gib):
    while True:
        snap=snapshot()
        free=[x.get('available_mib',0)/1024 for x in snap['devices']]
        if min(free)>=gib and shutil.disk_usage(OUT).free/2**30>=80: return
        print(now(),'waiting for shared resources',free,'need',gib,flush=True)
        time.sleep(60)

def failure(log,start):
    with log.open('rb') as f:
        f.seek(max(start,log.stat().st_size-128*1024))
        text=f.read().decode(errors='replace')
    for term in ['OutOfMemoryError','CUDA out of memory','No space left on device','Input/output error',
                 'non-finite','AssertionError','RuntimeError','Traceback','Signal','NCCL error','SIGKILL']:
        matches=[s for s in text.splitlines() if term in s]
        if matches: return matches[0][:700]
    return text[-600:]

def train():
    from state08 import LATEST,JOURNAL,registered,finish_publish,read_training
    gateinfo=read(C/'checkpoint_gate.json')
    assert gateinfo['status']=='PASS' and gateinfo['dry']['config']==read(C/'training_config.json')
    assert digest(OFFICIAL_MODEL)==OFFICIAL_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    assert digest(OUT/'audit_architecture.md')==read(C/'gate0.json')['report']
    if (C/'train_done.json').exists():
        assert registered(LATEST)['step']==STEPS
        return
    stage('train')
    log=LOG/'train.log'
    minimum=gateinfo['dry']['peak_reserved_gib']+6.5
    failures=0
    while True:
        if JOURNAL.exists(): finish_publish(recover=True)
        if LATEST.exists():
            rec=registered(LATEST)
            assert read_training(LATEST,gateinfo['dry']['config'])['step']==rec['step']
        ready(minimum)
        start=log.stat().st_size if log.exists() else 0
        try:
            result=launch('train')
            assert result['step']==STEPS and registered(LATEST)['step']==STEPS
            break
        except subprocess.CalledProcessError as err:
            reason=failure(log,start)
            failures+=1
            last=read(OUT/'manifest.json')['files']['checkpoints/latest.pt']['step'] if (OUT/'manifest.json').exists() else 0
            journal(LOG/'restarts.jsonl',dict(utc=now(),reason=reason,exit_code=err.returncode,
                    resume_step=last,source=str(LATEST if last else OFFICIAL_MODEL),
                    live=read(LOG/'train_live.json') if (LOG/'train_live.json').exists() else None))
            print(now(),'interrupted',reason,'resume',last,flush=True)
            # A failed torchrun group has already exited. Never signal co-resident processes.
            time.sleep(min(600,30*failures))
            if failures>=3:
                repeats=[json.loads(x) for x in (LOG/'restarts.jsonl').read_text().splitlines()][-3:]
                if len({x['resume_step'] for x in repeats})==1 and any(x in reason for x in ['AssertionError','non-finite']):
                    raise

def progress(stop):
    while not stop.wait(60):
        try: update()
        except Exception: traceback.print_exc()

def run():
    if (LOG/'pipeline.json').exists() and read(LOG/'pipeline.json')['stage']=='done':
        script('verify.log','src/report08.py','verify')
        return
    for name in ('health','cache_hashes','windows','task_inputs','gate0'):
        assert (C/f'{name}.json').exists()
    if not (C/'capacity.json').exists():
        stage('capacity')
        script('gate0.log','src/size08.py')
    if not (C/'checkpoint_gate.json').exists():
        stage('gate1')
        gate()
    assert read(C/'checkpoint_gate.json')['status']=='PASS'
    if not (C/'deterministic_ruler.json').exists():
        stage('ruler')
        ready(15)
        script('ruler.log','src/ruler08.py')
    if not (C/'train_done.json').exists():
        with (LOG/'watch.log').open('a') as f:
            watcher=subprocess.Popen([sys.executable,'src/watch08.py'],stdout=f,stderr=f)
            try: train()
            finally:
                if watcher.poll() is None: watcher.terminate()
                watcher.wait()
    assert read(C/'train_done.json')['step']==STEPS
    assert read(C/'deterministic_ruler.json')['status']=='PASS'
    stage('evaluation')
    ready(15)
    script('matrix.log','src/eval08.py','matrix')
    stage('report')
    script('final.log','src/report08.py','final')
    stage('verify')
    script('verify.log','src/report08.py','verify')
    stage('done')

if __name__=='__main__':
    assert os.getenv('TMUX') and Path.cwd()==OUT
    lock=(LOG/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=threading.Event()
    thread=threading.Thread(target=progress,args=(stop,),daemon=True)
    thread.start()
    try: run()
    except Exception:
        journal(LOG/'errors.jsonl',dict(utc=now(),error=traceback.format_exc()))
        stage('interrupted')
        raise
    finally:
        stop.set()
        thread.join()
