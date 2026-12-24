"""Recover a failed logical shard promptly while other formal shards still run."""
import time,sys,fcntl,subprocess,os
from common import OUT, LOG, read
from monitor09 import log
from devices import now
from status11 import status
run=OUT/'runtime'
def busy(name):
    with (run/(name+'.lock')).open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def watch():
    previous=None
    while busy('master'):
        time.sleep(8)
        if not (LOG/'eval_live.json').exists() or busy('precheck'):continue
        live=read(LOG/'eval_live.json')
        case=live['case']
        if live['stage']!='formal' or live['completed_waves']>=500:continue
        if len(sys.argv)>1 and case==sys.argv[1]:continue
        for p in sorted((LOG/'eval'/case/'formal').glob('*/execution.json'),reverse=True):
            obj=read(p)
            if 'parent' in obj or not obj.get('infrastructure_failure') or not obj.get('active') or 'end_ns' in obj:continue
            workers=[]
            for k,rc in obj['exit_codes'].items():
                if rc in (0,None):continue
                if any(not (OUT/'recordings'/case/f'wave_{w:03d}.json').exists() for w in obj['planned'][k]['waves']):
                    workers.append(k)
            if not workers:continue
            tag=(case,obj['attempt'],workers)
            if previous==tag and time.monotonic()-end<70:continue
            previous=tag
            cmd=[sys.executable,'src/recover11.py',case,obj['attempt'],*workers]
            status('EVAL',case,'Infra recovery in place, workers '+str(workers))
            dest=LOG/f'recover_{case}_{time.time_ns()}.log'
            with dest.open('xb') as out:
                child=subprocess.Popen(cmd,start_new_session=True,stdout=out,stderr=out)
                log(LOG/'infra_watch.jsonl',dict(utc=now(),case=case,cmd=cmd,pid=child.pid,log=str(dest)))
                rc=child.wait()
            end=time.monotonic()
            log(LOG/'infra_watch.jsonl',dict(utc=now(),case=case,cmd=cmd,rc=rc,log=str(dest)))
            break
if __name__=='__main__':
    with (run/'infra_watch.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
