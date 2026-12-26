"""Signed scoped releases at first availability, each newly verified group and 18:55 BJT."""
from edition1900 import *
import shutil,subprocess,sys,os,fcntl
from verify1900 import verify
def archive(name,final=False):
    base=D/'review/first_1900'
    dest=base/name
    if dest.exists():return
    tmp=base/('.'+name+str(os.getpid()))
    tmp.mkdir(parents=True,exist_ok=True)
    files=['STATUS.json','checks/closed_1900.json','checks/acceptance_1900.json','checks/bench_b1.json','plans/update_1900.md',
        'results/summary.csv','results/paired.csv','results/paired_time.csv','results/paired_1900.csv','results/b1.csv',
        'results/per_task_time.csv','results/scope_times.csv','results/module_latency.csv','results/action_steps.csv','checks/bench.json']
    files.append('RETURN.md' if final else 'RETURN_1900.md')
    hashes={}
    for rel in files:
        p=D/rel
        if p.exists():
            (tmp/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,tmp/rel)
            hashes[rel]=digest(tmp/rel)
    write(tmp/'snapshot.json',dict(bjt=bj(),files=hashes))
    tmp.rename(dest)
    print(bj(),'archived',dest,flush=True)
def watch():
    with (RT/'release_1900.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(RT/'release_1900.json',dict(pid=os.getpid(),started=bj()))
        stamp=None
        while True:
            try:
                current=(digest(C/'rev_stats.json'),(C/'bench.json').exists(),digest(D/'src/verify1900.py'))
                if stamp!=current:
                    out=verify()
                    stamp=current
                    refresh()
                    archive(f"verified_{len(out['cases'])}_"+('modules' if current[1] else 'b1'),time.time()>=limit)
                now=time.time()
                for seconds,name in [(16*60,'1844'),(5*60,'1855'),(55,'1859')]:
                    if now>=limit-seconds and not (D/'review/first_1900'/name).exists():
                        refresh()
                        archive(name)
                if now>=limit and out['status']=='PASS':return
            except Exception:
                import traceback
                traceback.print_exc()
                time.sleep(50)
            time.sleep(10)
if __name__=='__main__':watch()
