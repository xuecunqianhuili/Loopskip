"""Wait for the scheduler PID. Wall-clock deadlines only trigger telemetry."""
import time,os,sys,subprocess,sqlite3
from evaluator import R,acquire,save,read,plan,db_name,directory
import json

def evaluation(name,run,proc,t0,baseline):
    n=errors=0
    for j in plan(name)['tasks']:
        p=db_name(directory(name,j['suite'],j['task']),j['eval_id'])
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
    exceptions=sum('"event": "exception"' in ln and ('"name": "'+name+'"') in ln for ln in events.open()) if events.is_file() else 0
    dt=time.monotonic()-t0
    return dict(utc=time.strftime('%FT%TZ',time.gmtime()),elapsed_s=round(dt,1),complete=n,controller=proc.pid,
                workers=workers,framework_errors=errors,exceptions=exceptions,episodes_h=round(3600*(n-baseline)/dt,2),
                eta_s=round((2000-n)*dt/(n-baseline)) if n>baseline else None)

def main():
    from mapping import ref
    from evaluator import db_counts
    hold=acquire(R/'raw/supervisor.lock')
    assert hold and not sys.flags.optimize
    run=str(time.time_ns())
    name=sys.argv[1]
    cards=list(map(int,sys.argv[2:]))
    assert cards and len(cards)==len(set(cards))
    for g in cards:
        x=read(R/f'raw/smoke_{g}.json')
        assert ref[g]['visible']=='GPU-'+x['gl_uuid']=='GPU-'+x['cuda_uuid'] and g==x['physical']
        assert ref[g]['visible'] in (R.__class__('/proc/driver/nvidia/gpus')/ref[g]['pci']/'information').read_text()
    env=os.environ.copy()
    env['CUDA_VISIBLE_DEVICES']=','.join(ref[g]['visible'] for g in cards)
    if name in ('P1','E1','E2','E3'):
        cmd=[sys.executable,'-u','controller.py',run,name,*sys.argv[2:]]
        interval,check,baseline=1200,evaluation,sum(db_counts(name))
    else:
        from progress import training,router,initial
        assert name in ('train','router')
        cmd=['bash','training/resume.sh'] if name=='train' else ['bash','router/run.sh',str(R/'training/checkpoints/epoch_10.pt')]
        interval,check,baseline=1800,(training if name=='train' else router),initial(name)
    start=time.time()
    t0=time.monotonic()
    with (R/f'logs/{run}_controller.log').open('x') as f:
        proc=subprocess.Popen(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
        meta=dict(run=run,name=name,started=start,controller=proc.pid,supervisor=os.getpid(),physical=cards,devices=env['CUDA_VISIBLE_DEVICES'],
                  command=cmd,interval=interval,baseline=baseline)
        save(R/f'raw/run_{run}.json',meta)
        save(R/'raw/current.json',meta)
        print(meta,flush=True)
        deadline=t0+interval
        while True:
            try:
                code=proc.wait(timeout=max(0,deadline-time.monotonic()))
                break
            except subprocess.TimeoutExpired:
                try:row=check(name,run,proc,t0,baseline)
                except Exception as e:row=dict(controller=proc.pid,health_error=repr(e))
                row.update(name=name,run=run,ts=time.time())
                with (R/'logs/health.jsonl').open('a') as log:print(json.dumps(row),file=log,flush=True)
                print(row,flush=True)
                deadline+=interval
    meta.update(exit_code=code,end=time.time(),elapsed_s=time.monotonic()-t0)
    save(R/f'raw/run_{run}.json',meta)
    save(R/'raw/current.json',meta)
    print(meta,flush=True)
    return code
if __name__=='__main__':sys.exit(main())
