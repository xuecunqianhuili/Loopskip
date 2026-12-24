"""Wait for the scheduler PID. Wall-clock deadlines only trigger telemetry."""
import time,os,sys,subprocess,sqlite3
from evaluator import R,acquire,save,read,plan,db_name,directory
import json

def health(run,proc,t0):
    n=errors=0
    for j in plan('comp')['tasks']:
        p=db_name(directory('comp',j['suite'],j['task']),j['eval_id'])
        if not p.exists():continue
        with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=2) as conn:
            if conn.execute("select count(*) from sqlite_master where name='episode_results'").fetchone()[0]:
                done,bad=conn.execute("select count(distinct case when status in ('success','fail') then episode_id end),count(case when status='error' then 1 end) from episode_results").fetchone()
                n+=done
                errors+=bad
        conn.close()
    workers={}
    for p in sorted((R/'raw').glob(run+'_worker_*.json')):
        x=read(p)
        stat=R.__class__(f"/proc/{x['pid']}/stat")
        workers[x["gpu"]]=[x["pid"],stat.read_text().split()[2] if x['rc'] is None and stat.exists() else x['rc']]
    events=R/'raw/events.jsonl'
    exceptions=sum('"event": "exception"' in ln for ln in events.open()) if events.is_file() else 0
    dt=time.monotonic()-t0
    return dict(utc=time.strftime('%FT%TZ',time.gmtime()),elapsed_s=round(dt,1),complete=n,controller=proc.pid,
                workers=workers,framework_errors=errors,exceptions=exceptions,episodes_h=round(3600*n/dt,2),
                eta_s=round((2000-n)*dt/n) if n else None)

def main():
    hold=acquire(R/'raw/supervisor.lock')
    assert hold
    run=str(time.time_ns())
    start=time.time()
    t0=time.monotonic()
    with (R/f'logs/{run}_controller.log').open('x') as f:
        proc=subprocess.Popen([sys.executable,'-u','controller.py',run,*sys.argv[1:]],cwd=R,stdout=f,stderr=subprocess.STDOUT)
        meta=dict(run=run,started=start,controller=proc.pid,supervisor=os.getpid(),physical=sys.argv[1:])
        save(R/f'raw/run_{run}.json',meta)
        save(R/'raw/current.json',meta)
        deadline=t0+1200
        while True:
            try:
                code=proc.wait(timeout=max(0,deadline-time.monotonic()))
                break
            except subprocess.TimeoutExpired:
                try:row=health(run,proc,t0)
                except Exception as e:row=dict(controller=proc.pid,health_error=repr(e))
                with (R/'logs/health.jsonl').open('a') as log:print(json.dumps(row),file=log,flush=True)
                print(row,flush=True)
                deadline+=1200
    meta.update(exit_code=code,end=time.time(),elapsed_s=time.monotonic()-t0)
    save(R/f'raw/run_{run}.json',meta)
    save(R/'raw/current.json',meta)
    print(meta,flush=True)
    return code
if __name__=='__main__':sys.exit(main())
