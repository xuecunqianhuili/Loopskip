import time,datetime,json,sys,os,sqlite3
from zoneinfo import ZoneInfo
from evaluator import R,read,rows,db_name,save,directory,taskfile,acquire
def iso(ts):return datetime.datetime.fromtimestamp(ts,ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def events():
    log=R/'raw/events.jsonl'
    if log.exists():
        for line in log.read_text().splitlines():
            try:yield json.loads(line)
            except ValueError:continue
def summarize(name,rec):
    p=read(R/'plans'/(name+'.json'));s={};errs=[];times=[];steps=0;nt=0;w=0;ep=0;active={};dupes=0
    rs=[r for r in rec if r.get('name')==name]
    if not rs:return dict(phase='not_started')
    for task in p['tasks']:
        suite=task['suite'];t=task['task'];ev=task['eval_id']
        z=s.setdefault(suite,[0,0,0])
        d=directory(name,suite,t)
        try:done,er=rows(d,ev)
        except Exception as exc:
            errs.append([suite,t,str(exc)[:350]]);continue
        for x in er:
            z[2]+=1
            errs.append([suite,t,x['episode_id'],x['failure_reason'],str(x['failure_detail'])[:300]])
        for i,r in done.items():
            z[int(r['status']!='success')]+=1
            steps+=r['steps'];w+=int(r['status']=='success');ep+=1
        if taskfile(name,suite,t).is_file():nt+=1
        elif (d/'task.lock').exists():
            stamp=[x for x in rs if x['event']=='assign' and x.get('eval_id')==ev]
            if stamp:
                l=acquire(d/'task.lock')
                leased=l is None
                if l:l.close()
                active[suite+'_'+str(t)]=[stamp[-1]['gpu'],len(done),leased]
    start=min(x['t'] for x in rs)
    now=max(x['t'] for x in rs if x['event'] in ('task_done','released')) if nt==40 else time.time()
    elapsed=now-start
    failures=ep-w
    batches=[x for x in rs if x['event']=='batch']
    final=nt==40 and ep==2000
    return dict(phase='needs_final_audit' if final else 'in_progress',start=iso(start),valid=ep,wins=w,failures=failures,missing=2000-ep,
        submitted_tasks=nt,suites=s,active=active,physical_steps=steps,errors=errs,threshold_out=failures>=31,
        seconds=round(elapsed,2),rate=round(ep*3600/max(elapsed,.001),2),eta=iso(now+elapsed*(2000-ep)/ep) if ep else None,
        last=iso(rs[-1]['t']),peak_MiB=round(max((x['peak'] for x in batches),default=0)/2**20,2))
def update(write=False):
    rec=list(events())
    snap=dict(beijing=iso(time.time()),unix=int(time.time()),load=os.getloadavg(),
              smoke=sorted(int(x.stem.split('_')[1]) for x in (R/'raw').glob('smoke_?.json')),
              runs={k:summarize(k,rec) for k in ['j32','j8','act8','fast8']})
    if write:
        for name,r in snap['runs'].items():
            if r.get('threshold_out'):
                block=R/'raw'/('over30_'+name+'.json')
                if not block.exists():save(block,dict(time=snap['beijing'],stats=r,verdict='cannot reach 1970'))
                if name not in ('j32','j8'):(R/'raw'/('stop_'+name)).touch(exist_ok=True)
        save(R/'status.json',snap)
        with (R/'raw/heartbeats.jsonl').open('a') as f:print(json.dumps(snap),file=f)
    return snap
def show(snap):
    print(snap['beijing'],'load',round(snap['load'][0],1),'tested',snap['smoke'])
    for name,r in snap['runs'].items():
        if r['phase']=='not_started':continue
        print(name,r['wins'],'/',r['valid'],'fail',r['failures'],'tasks',r['submitted_tasks'],'rate',r['rate'],'ETA',r['eta'],'errors',len(r['errors']),'latest',r['last'],'active',r['active'])
if __name__=='__main__':
    if '--watch' in sys.argv:
        lock=acquire(R/'raw/watch.lock');assert lock
        while not (R/'raw/close').exists():
            try:show(update(True))
            except Exception:
                import traceback;traceback.print_exc()
            time.sleep(15)
    else:show(update('--save' in sys.argv))
