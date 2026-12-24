"""Single-instance, standard library only between phases. No CUDA initialization in the watcher."""
from base12 import *
from protocol12 import state11,MAN,SEL,HAND,DEC
import signal,subprocess,sys,traceback
SUP=OUT/'runtime/supervisor.lock'
def busy(p):
    if not p.exists():return False
    with p.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def alive():
    for p in [OUT/'runtime/manager.lock',OUT/'runtime/views.lock',OUT/'runtime/index.lock',*(OUT/'runtime').glob('gpu-*.lock')]:
        if busy(p):return True
    return False
def pulse():
    s=state11()
    key_items=[s.get(k) for k in ('decision','model','routes','pending','stop','selection_sha256')]
    key_items.extend([s['stage'] in ('COMPLETE','REVIEW_REQUIRED'),*[digest(p) if p.is_file() else None for p in
        (MAN,SEL,DEC,HAND,R11/'checks/final_validation.json',R11/'checks/gates_M1.json',R11/'checks/merge_M1.json')]])
    return s,sig(key_items)
def inspect():
    s=read('STATUS.json');r=state11()
    print(json.dumps(dict(stage=s['stage'],directory=str(OUT),beijing=now(),last_status=s['beijing'],current_version=s.get('current_version'),
        progress=s.get('progress'),windows=s.get('windows'),splits=s.get('splits'),ETA=s.get('ETA'),samples_s=s.get('recent_samples_s'),
        blocked=s.get('blocked'),workers=s.get('workers'),additional=s.get('additional_worker'),shared=s.get('shared_gpu_0'),R11=r,
        manager=alive(),supervisor_pid=read(SUP) if busy(SUP) else None,report=str(OUT/'RETURN.md'),next_check=s.get('next_check_bjt')),indent=2,ensure_ascii=False))
def monitor(once=False):
    supervisor=dict(pid=os.getpid(),lock=str(SUP),log=str(OUT/'logs/supervisor.log'),interval_s=180)
    status(supervisor=supervisor)
    print(now(),'watch',supervisor,flush=True)
    while alive():
        print(now(),'attached to existing generation',read('STATUS.json').get('progress'),flush=True)
        time.sleep(30)
    prev=None
    while True:
        s,token=pulse()
        current=read('STATUS.json')
        print(now(),'poll',s,current['stage'],flush=True)
        log('logs/handoff_checks.jsonl',dict(R11=s,token=token,stage=current['stage'],pid=os.getpid()))
        if s.get('stop'):
            from report12 import report
            message='R11 已明确停止或无合格组合，保留已有候选并停止等待。'
            status(stage=s['stop'],blocked=[message],devices=[],workers={},R11=s,next_check_bjt=None)
            report(s['stop'],(current.get('summary') or {}).get('path'),message)
            return
        if current['stage'] in ('READY','REVIEW_REQUIRED') and current.get('release'):
            print(now(),'already sealed',current['stage'])
            return
        if prev!=token or current['stage'] not in ('CANDIDATES_READY_PENDING_R11','PENDING_M1') or current.get('outstanding_feature_batches',0)>0:
            while alive():time.sleep(10)
            child=subprocess.Popen([sys.executable,'-B','src/phase12.py'],cwd=OUT)
            print(now(),'phase pid',child.pid,flush=True)
            code=child.wait()
            if code!=0:
                error='phase failed, see logs/errors.jsonl'
                status(stage='HANDOFF_CONFLICT' if s.get('handoff') else 'NEEDS_REVIEW',blocked=[error],devices=[],workers={},next_check_bjt=None)
                raise RuntimeError(error)
            current=read('STATUS.json')
            if current['stage']=='R11_CHANGED':continue
            if current['stage'] not in ('CANDIDATES_READY_PENDING_R11','PENDING_M1'):return
            prev=token
            if pulse()[1]!=token:continue
        if once:return
        delay=90 if current.get('outstanding_feature_batches',0)>0 else 180
        status(R11=s,supervisor=supervisor,next_check_bjt=now(time.time()+delay),devices=[],workers={},ETA=None)
        time.sleep(delay)
def main():
    task=sys.argv[1]
    if task=='inspect' or busy(SUP):
        inspect();return
    try:
        with lock(SUP):
            try:monitor(task=='finalize')
            except Exception as e:
                log('logs/errors.jsonl',dict(message=repr(e),trace=traceback.format_exc()))
                if read('STATUS.json')['stage']!='NEEDS_REVIEW':
                    status(stage='HANDOFF_CONFLICT',blocked=[repr(e)],next_check_bjt=None)
                raise
            finally:
                status(supervisor=None,next_check_bjt=None)
    except BlockingIOError:inspect()
if __name__=='__main__':main()
