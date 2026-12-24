"""Early N5 queue and supplementary EMA15 entry. Reuse the frozen harness runner."""
import argparse
import fcntl
import time
import traceback
import os
import eval_cases
from common import OUT, C, LOG, SUITES, read, save, digest
from devices import now,snapshot
SUPPLEMENT="H8_ep15_N5"
EARLY=("H8_ep10_N5",SUPPLEMENT,"H8_ep20_N5")
if SUPPLEMENT not in eval_cases.CASES:
    eval_cases.CASES += (SUPPLEMENT,)

def reserve():
    lock=(LOG/'eval_matrix.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    return lock

def write_progress(stage,case,scores,**extra):
    save(LOG/'early_queue.json',dict(updated=now(),stage=stage,current=case,
         order=EARLY,completed=scores,controller=os.getpid(),**extra))

def early():
    from matrix08 import run
    assert os.getenv('TMUX') and read(C/'deterministic_ruler.json')['status']=='PASS'
    assert read(C/'checkpoint_gate.json')['status']=='PASS'
    with reserve():
        scores={}
        try:
            for case in EARLY:
                path,*cfg=eval_cases.spec(case)
                assert cfg==[8,8,5] and path.is_file()
                record=read(OUT/'manifest.json')['files'][str(path.relative_to(OUT))]
                assert record['size_bytes']==path.stat().st_size
                while min(x.get('available_mib',0) for x in snapshot()['devices'])<15*1024:
                    write_progress('waiting_for_gpu_memory',case,scores)
                    time.sleep(30)
                write_progress('running',case,scores,sha256=record['sha256'])
                print(now(),'start',case,flush=True)
                total=run(case)
                summary=read(LOG/f'eval_{case}_times.json')
                assert summary['total']==2000 and not summary['errors']
                scores[case]=dict(successes=total,trials=2000,wall_s=summary['ended']-summary['started'],
                    by_suite=summary['counts'],sha256=record['sha256'])
                write_progress('completed_case',case,scores)
            write_progress('done',None,scores)
        except Exception:
            write_progress('failed',case,scores,error=traceback.format_exc())
            raise

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('case',nargs='?',choices=[SUPPLEMENT])
    args.add_argument('--plan',action='store_true')
    a=args.parse_args()
    if a.case:
        import evaluate
        if a.plan:
            path=OUT/'plans'/f'{a.case}.json'
            plan=evaluate.plan(a.case)
            if path.exists(): assert read(path)==plan
            else: save(path,plan)
        else: evaluate.run(a.case)
    else: early()
