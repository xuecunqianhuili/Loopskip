"""Parent for actual FullEval workers. No score gating. Wait for pool drain."""
import os,time,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from evaluator import R,acquire,read,save,plan,taskfile
from mapping import ref

def main():
    lock=acquire(R/'raw/controller.lock')
    assert lock and sys.flags.optimize==0
    run=sys.argv[1]
    name=sys.argv[2]
    tasks=plan(name)['tasks']
    active=[int(g) for g in sys.argv[3:]]
    assert active and len(set(active))==len(active)
    assert set(active)<=set(range(7))
    def one(arg):
        offset,g=arg
        d=read(R/f'raw/smoke_{g}.json')
        assert d['physical']==g and d['visible']==ref[g]['visible']=='GPU-'+d['gl_uuid']=='GPU-'+d['cuda_uuid']
        assert d['egl']==ref[g]['egl']
        # Stagger initial CUDA and EGL setup as in FullEval.
        time.sleep(2*offset)
        log=R/f'logs/{run}_worker_{g}.log'
        with log.open('x') as f:
            w=subprocess.Popen(['bash','worker.sh',str(g),name],cwd=R,stdout=f,stderr=subprocess.STDOUT)
            start=time.time()
            def meta(rc=None):
                save(R/f'raw/{run}_worker_{g}.json',dict(gpu=g,pid=w.pid,start=start,rc=rc,end=None if rc is None else time.time()))
            meta()
            rc=w.wait()
            meta(rc)
            return rc
    with ThreadPoolExecutor(len(active)) as ex:
        codes=list(ex.map(one,enumerate(active)))
    missing=[j['eval_id'] for j in tasks if not taskfile(name,j['suite'],j['task']).exists()]
    print('worker exit',codes,'missing',missing,flush=True)
    return 2 if missing else 0
if __name__=='__main__':sys.exit(main())
