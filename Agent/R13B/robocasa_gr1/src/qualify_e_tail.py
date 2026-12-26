"""Preflight E on idle secondary cards while the last F tasks are running."""
from gr1_capacity import ctl, configure, D, R, stamp, signal, sha, read, write, locked, require, os, time, cuda_query
from common13 import maybe
from early_gr1 import context

def no_backlog(done,services):
    running = [s['cell'] for s in services.values() if s['kind']=='full']
    return bool(running) and done.union(running)==set(range(24))

def eligible(keys):
    if not context(keys):return False
    p=read(R/'pair.json')
    return (p['signatures']==keys and p['stage']=='MONITOR_F'
            and not (ctl.root('cold',keys['F'])/'drift.json').exists())

def idle_cards(state,devices,primary):
    busy={s['uuid'] for s in state['services'].values()}
    return {i:d for i,d in devices.items() if d!=primary and
            d['uuid'] in state['qualified'] and d['uuid'] not in busy}

def ready(keys):
    s=read(R/'eval.json')
    early=maybe(R/'parallel_E.json',{})
    if early.get('stage')!='HANDOFF' or early.get('sig')!=keys['E']:return False
    if s.get('phase')!='SCORED' or s.get('sig')!=keys['F']:return False
    done,n=ctl.progress(keys['F'])
    return 760<=n<1199 and no_backlog(done,s['services'])

def note(stage,keys,**extra):
    data=dict(pid=os.getpid(),time=stamp(),stage=stage,scored=False,keys=keys,script=sha(__file__),**extra)
    write(R/'qualify_E_tail.json',data)
    if stage!='WAITING':print(data,flush=True)

def secondary_job(e,d,primary):
    require(d!=primary,'cannot dispatch primary')
    job=ctl.next_gate(e,d,primary)
    if job is not None:
        require(job['kind'] in ('cold','step0') and not job['timing'] and job['sid']==e,'only secondary checks')
        job['lane']=0
    return job

def preflight(keys):
    require(sha(D/'src/gr1_capacity.py')==read(R/'resource_plan.json')['script'],'scheduler changed')
    require(configure()==keys,'signature changed')
    e=keys['E']
    require(read(R/'prestage_E.json')['stage']=='PASS','missing E primary')
    require(ctl.validate(e)['model']['candidate']=='E','model mismatch')
    primary=ctl.L.load(ctl.root('cold',e)/'primary.json')
    devices=ctl.render_map()
    certified=set(ctl.verified_cards(e))
    peaks=ctl.previous_peaks(e)
    active={}
    cooldown={}
    last=None
    try:
        while eligible(keys):
            state=read(R/'eval.json')
            done,n=ctl.progress(keys['F'])
            if n>=1200:break
            backlog=not no_backlog(done,state.get('services',{}))
            offer=idle_cards(state,devices,primary)
            rows={g['id']:g for g in cuda_query()}
            for i,job in list(active.items()):
                if job.proc.poll() is None:
                    ctl.observe(job,rows.get(i),peaks)
                    ctl.release_pressure(devices[i],rows.get(i),[job],peaks,ctl.training_wait() or backlog or i not in offer)
                if job.proc.poll() is not None:
                    del active[i]
                    if not job.finish():cooldown[i]=time.monotonic()+75
            if not backlog and not ctl.training_wait() and n<1199:
                for i,d in offer.items():
                    if d['uuid'] in certified or i in active or time.monotonic()<cooldown.get(i,0):continue
                    spec=secondary_job(e,d,primary)
                    if spec is None:
                        ctl.verify_card(e,d,primary,True)
                        certified.add(d['uuid'])
                        continue
                    if not ctl.admitted(spec,rows.get(i),[],peaks):continue
                    if not eligible(keys) or not ready(keys):break
                    try:active[i]=ctl.Service(spec,None,peaks)
                    except BlockingIOError:cooldown[i]=time.monotonic()+20
            summary=dict(verified=sorted(certified),services={i:[s.proc.pid,s.job['kind'],s.job['cell']] for i,s in active.items()})
            if summary!=last:
                note('CHECKS',keys,**summary)
                last=summary
            if not active and set(state.get('qualified',[])) <= certified:break
            time.sleep(3 if active else 10)
    finally:
        for s in active.values():s.stop('release E preflight for main controller')
        for s in active.values():s.finish()

def main():
    keys=read(R/'pair_next.json')['signatures']
    note('WAITING',keys)
    while eligible(keys):
        if ready(keys):
            try:
                with locked(R/'prestage_E.lock',False):
                    if eligible(keys) and ready(keys):preflight(keys)
                break
            except BlockingIOError:
                pass
            except ctl.Drift as exc:
                path=ctl.root('cold',keys['E'])/'drift.json'
                if not path.exists():ctl.L.seal(path,dict(candidate='E',reason=str(exc),time=stamp()))
                note('UNSTABLE',keys,why=str(exc))
                raise
            except Exception as exc:
                note('BLOCKED',keys,why=str(exc))
                raise
        time.sleep(20)
    note('HANDOFF',keys)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,ctl.stopped)
    signal.signal(signal.SIGINT,ctl.stopped)
    with locked(R/'qualify_E_tail.lock',False):main()
