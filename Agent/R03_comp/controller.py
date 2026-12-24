"""Parent for actual FullEval workers. No score gating. Wait for pool drain."""
import os,time,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from evaluator import R,acquire,read,save,plan,taskfile
from mapping import ref

def main():
    lock=acquire(R/'raw/controller.lock')
    assert lock and sys.flags.optimize==0
    run=sys.argv[1]
    tasks=plan('comp')['tasks']
    active=[int(g) for g in sys.argv[2:]]
    assert active and len(set(active))==len(active)
    assert (R/'raw/pre32.json').is_file()
    def one(arg):
        offset,g=arg
        d=read(R/f'raw/smoke_{g}.json')
        assert d['physical']==g and d['visible']==ref[g]['visible']=='GPU-'+d['gl_uuid']=='GPU-'+d['cuda_uuid']
        assert d['egl']==ref[g]['egl']
        # While the first experiment holds these cards, wait on its controller exit.
        if g not in (3,7):
            import ctypes,select
            other=R.parent/'R03_full'/'raw'
            cfg=read(other/'current.json')
            if 'exit_code' not in cfg:
                fd=ctypes.CDLL(None).syscall(434,int(cfg['controller']),0)
                if fd>=0:
                    try:select.select([fd],[],[])
                    finally:os.close(fd)
            if all(taskfile('comp',j['suite'],j['task']).exists() for j in tasks):return 0
            import fcntl
            with (other/f'resident_{g}.lock').open('r') as handle:
                fcntl.flock(handle,fcntl.LOCK_SH)
        time.sleep(2*offset)
        log=R/f'logs/{run}_worker_{g}.log'
        with log.open('x') as f:
            w=subprocess.Popen(['bash','worker.sh',str(g)],cwd=R,stdout=f,stderr=subprocess.STDOUT)
            start=time.time()
            def meta(rc=None):
                save(R/f'raw/{run}_worker_{g}.json',dict(gpu=g,pid=w.pid,start=start,rc=rc,end=None if rc is None else time.time()))
            meta()
            rc=w.wait()
            meta(rc)
            return rc
    with ThreadPoolExecutor(len(active)) as ex:
        codes=list(ex.map(one,enumerate(active)))
    missing=[j['eval_id'] for j in tasks if not taskfile('comp',j['suite'],j['task']).exists()]
    print('worker exit',codes,'missing',missing,flush=True)
    return 2 if missing else 0
if __name__=='__main__':sys.exit(main())
