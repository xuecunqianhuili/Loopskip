"""Run a no-policy diagnostic through the same private simulator isolation and GPU lock."""
import os,sys,time,signal,subprocess,tempfile,contextlib,json,fcntl
from pathlib import Path
d=Path(os.environ['D'])
sys.path.insert(0,str(d.parents[1]/'shared/eval'))
import run as c
from types import SimpleNamespace
import protocol as p
sid=c.read(p.R/'eval_F.json')['sig']
devices=c.render_map()
def main():
    for _ in range(140):
        rows=sorted(c.cuda_query(),key=lambda x:(x['id']==2,x['free_mib']),reverse=True)
        for row in rows:
            i=row['id']
            if i not in (0,2,6) or i not in devices or c.training_wait() or c.excluded(devices[i],row,[]) or row['free_mib']<10800:continue
            dev=devices[i]
            with contextlib.ExitStack() as st:
                try:lock=c.card_lock(st,i)
                except BlockingIOError:continue
                tmp=st.enter_context(tempfile.TemporaryDirectory(dir=d/'tmp'))
                env=p.simulator_env(tmp,dict(sid=sid,device=dev,kind='cold',cell=0,rep=1))
                now=next(x for x in c.cuda_query() if x['id']==i)
                if now['free_mib']<10800 or c.excluded(dev,now,[]):continue
                f=st.enter_context((d/'logs'/f'expert-{time.time_ns()}.log').open('x'))
                proc=subprocess.Popen(['bash','-c','source "$OUT/src/twin_env.sh"; exec "$A/env/twin/bin/python" -u "$D/diag/native_prefix.py"'],cwd=tmp,env=env,pass_fds=(lock.fileno(),),start_new_session=True,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                print('started',c.stamp(),i,proc.pid,f.name,flush=True)
                try:
                    while proc.poll() is None:
                        row=next(x for x in c.cuda_query() if x['id']==i)
                        use=c.own_mib(dev,proc.pid)
                        print(c.stamp(),row["free_mib"],use,flush=True)
                        if c.excluded(dev,row,[SimpleNamespace(proc=proc)]) or c.training_wait() or row['free_mib']<3072+max(0,6700-sum((use or {}).values())):
                            print('pressure',i,c.stamp(),flush=True)
                            break
                        time.sleep(3)
                    if proc.poll() is not None:
                        print('diagnosis finished',proc.returncode,c.stamp(),flush=True)
                        return proc.returncode
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait()
        time.sleep(7)
    return 75
if __name__=='__main__':
    with c.locked(d/'run/trace.lock',False):sys.exit(main())
