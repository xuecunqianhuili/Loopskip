"""Single R11 supervisor, inherited filesystem lease, idempotent stages and no public ports."""
from protocol11 import *
from status11 import get,status
from devices import env_for
import fcntl,traceback,shlex,contextlib
EA=os.environ['EASY']
RUN=OUT/'runtime'
DEC=P/'decision_42.json'
def busy(name):
    with (RUN/(name+'.lock')).open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
last=0
prev=None
def update(stage,case=None,err=None):
    global last,prev
    live=get(LOG/'eval_live.json') if case else {}
    tag=(stage,case,err,live.get('stage'),live.get('waiting_gpus'),get(LOG/'train_live.json').get('mode'))
    if prev!=tag or time.monotonic()-last>=1000:
        status(stage,case,err);last=time.monotonic();prev=tag
        print(now(),stage,case,live.get('completed_waves'),err,flush=True)
def invoke(stage,script,*args,case=None,environment=None):
    cmd=[EA,'src/'+script+'.py',*map(str,args)]
    while True:
        update(stage,case)
        output=LOG/f'{stage}_{time.time_ns()}.log'
        with output.open('xb') as f:
            proc=subprocess.Popen(cmd,env=environment,stdout=f,stderr=f,start_new_session=True,pass_fds=(lease.fileno(),))
        entry=dict(stage=stage,case=case,command=shlex.join(cmd),cwd=str(OUT),pid=proc.pid,pgid=proc.pid,log=str(output),started=now())
        save(LOG/'current.json',entry);log(LOG/'commands.jsonl',entry)
        while proc.poll() is None:
            update(stage,case)
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:pass
        log(LOG/'execution.jsonl',dict(**entry,rc=proc.returncode,ended=now()))
        if proc.returncode==0:return
        if proc.returncode<0 or proc.returncode==75:
            update('WAIT_'+stage,case,'infrastructure / admission rc '+str(proc.returncode));time.sleep(90)
            continue
        raise RuntimeError(f'{stage} rc={proc.returncode}, see {output}')
def gates(model):
    gate=C/f'gates_{model}.json'
    if not gate.exists():
        while True:
            choices=[i['i'] for i in resources()['devices'] if i['i']!=7 and i['free_MiB']>=7400]
            if choices:break
            update('WAIT_G1_G2');time.sleep(90)
        invoke('G1_G2_'+model,'gates11',model,model_path(model),environment=env_for(choices[:1]))
    x=read(gate)
    assert x['sha256']==digest(model_path(model)) and x['status']==x['G1']==x['G2']=='PASS'
    assert x['paths_sha256']==digest(OUT/'src/paths11.py') and x['source']==digest(OUT/'src/gates11.py')
def group(case):
    while busy('eval') or busy('precheck'):
        current=get(RUN/'eval.lock')
        assert current.get('case')==case or (RESULTS/case/'run.json').exists(),current
        update('EVAL',current.get('case'));time.sleep(8)
    invoke('EVAL','eval11',case,case=case)
    if case in ('C3_S42','C3_S43'):
        assert read(C/f'history_{case}.json')['status']=='PASS','historical drift'
    invoke('RAW_'+case,'raw_review11',case)
def timing(model,seed):
    while busy('timing11'):
        update('B1_EXISTING');time.sleep(10)
    invoke(f'B1_{model}_{seed}','timing11','--weight',model,'--seed',seed,'--gpu',0)
    invoke(f'B1_AUDIT_{model}_{seed}','audit_b1_11',model,seed)
def run():
    # Initial setup can be resumed independently from committed rollouts.
    if not (C/'G0.json').exists():invoke('G0','protocol11','audit')
    gates('C3')
    if not MAN.with_suffix('.sha256').exists():invoke('LOCK','protocol11','lock')
    m=verified()
    assert make_manifest()==m
    for r in 'SCAB':group('C3_'+r+'42')
    invoke('DECISION','decision11','decide')
    timing('C3',42)
    models=['C3']
    if locked(DEC)['trigger']:
        invoke('TRAIN_M1','repair11')
        gates('M1')
        models.append('M1')
        for r in 'SCAB':group('M1_'+r+'42')
        timing('M1',42)
    invoke('SELECT','decision11','select')
    locked(SEL)
    for model in models:
        for r in 'BACS':group(model+'_'+r+'43')
        timing(model,43)
    invoke('STATS','stats11')
    invoke('REPORT','report11')
    invoke('VERIFY','verify11')
    update('COMPLETE')
def main(mode):
    if mode=='inspect':
        print(json.dumps(dict(status=get(OUT/'STATUS.json'),live=get(LOG/'eval_live.json'),busy={k:busy(k) for k in ('master','precheck','eval','timing11')}),ensure_ascii=False,indent=2))
        return
    global lease
    with (RUN/'master.lock').open('a+') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('R11 already active. Joining monitor.',flush=True)
            while busy('master'):
                print(get(LOG/'eval_live.json'),flush=True)
                time.sleep(90)
            if get(OUT/'STATUS.json').get('stage')!='COMPLETE':raise SystemExit(75)
            return
        lease.seek(0);lease.truncate()
        json.dump(dict(root=str(OUT),pid=os.getpid(),mode=mode,utc=now()),lease);lease.flush()
        if mode=='verify':
            invoke('VERIFY','verify11');update('COMPLETE');return
        assert mode in ('eval','resume')
        if get(OUT/'STATUS.json').get('stage')=='COMPLETE':
            invoke('VERIFY','verify11');update('COMPLETE');return
        run()
if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as exc:
        log(LOG/'exceptions.jsonl',dict(utc=now(),error=repr(exc),trace=traceback.format_exc()))
        update('NEEDS_REVIEW',get(LOG/'eval_live.json').get('case'),repr(exc));raise
