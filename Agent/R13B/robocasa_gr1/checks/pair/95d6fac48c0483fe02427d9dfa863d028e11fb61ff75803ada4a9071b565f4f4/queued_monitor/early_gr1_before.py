"""Opportunistic E work on its certified primary only, behind F's frozen scenes.

Use the same E lease as the queued baseline. Complete only original, fixed
50-trial cells where F has already committed all 50 trials. The regular E
dispatcher subsequently imports the signed prefixes with run.progress.
"""
from gr1_capacity import *
from common13 import maybe
import metrics as m

def select(ordered, complete_f, complete_e):
    for worker,cell in ordered:
        if cell in complete_e:continue
        return (worker,cell) if cell in complete_f else None
    return None

def context(keys):
    f,e=keys['F'],keys['E']
    s=read(R/'eval.json')
    return (not ctl.interrupted() and not (R/'stop_pair').exists()
            and not (R/'baseline.json').exists()
            and s.get('stage') in ('WAITING','RUNNING') and s.get('sig')==f
            and read(R/'eval_E.json')['sig']==e
            and not (ctl.root('cold',e)/'drift.json').exists())

def report(stage,keys,**fields):
    count=ctl.progress(keys['E'])[1]
    x=dict(time=stamp(),pid=os.getpid(),stage=stage,committed=count,sig=keys['E'],**fields)
    write(R/'parallel_E.json',x)
    print(x,flush=True)

def frozen_cell(f,e,cell,rows):
    require((ctl.plan(f)/'full').samefile(ctl.plan(e)/'full'),'scene bank')
    root=ctl.root('full',f)/'C'
    primary=ctl.L.load(ctl.root('cold',f)/'primary.json')
    noise=ctl.L.load(ctl.gate(f,primary)/'gate.json')['cases'][0]['noise']
    seen=set()
    for row in rows:
        if row['cell']!=cell: continue
        name=ctl.L.logid(cell,row['trial'])+'.json'
        scene=ctl.L.load(ctl.plan(f)/'full'/name)
        trial=ctl.L.trialkey(row,scene)
        rec=ctl.L.load(root/name)
        m.check_record(rec,trial,f,'full',None,noise)
        m.check_accel(rec)
        seen.add(row['trial'])
    require(seen==set(range(50)),'incomplete F cell')

def launch(keys):
    f,e=keys['F'],keys['E']
    require(read(R/'prestage_E.json')['stage']=='PASS','E independent checks required')
    for k,sid in keys.items():
        require(ctl.validate(sid)['model']['candidate']==k,'identity mismatch')
    primary=ctl.L.load(ctl.root('cold',e)/'primary.json')
    card=primary['id']
    require(ctl.render_map().get(card)==primary,'ineligible device')
    require(primary['uuid'] in ctl.verified_cards(e),'unverified E GPU')
    rows=ctl.full_rows()
    allocation=sorted(((i,c) for i,cells in enumerate(ctl.shards()) for c in cells), key=lambda x:x[1])
    require([c for w,c in allocation]==list(range(24)),'wrong sharding')
    peaks=ctl.previous_peaks(e)
    job=None
    prior=None
    try:
        while context(keys):
            done,n=ctl.progress(f)
            finished,count=ctl.progress(e)
            if job is not None:
                row=cuda_query()[card]
                if job.proc.poll() is None:
                    ctl.observe(job,row,peaks)
                    ctl.release_pressure(primary,row,[job],peaks,ctl.training_wait())
                if job.proc.poll() is None:
                    if n>=1100: break
                    if prior!=count:
                        report('SCORED',keys,worker=job.job['worker'],cell=job.job['cell'],device=primary,
                               service_pid=job.proc.pid,peak_mib=job.peak_mib)
                        prior=count
                    time.sleep(3)
                    continue
                prior=None
                old,job=job,None
                if not old.finish():
                    report('YIELDED',keys)
                    time.sleep(90)
                    continue
                report('CELL_COMMITTED',keys,cell=old.job['cell'])
                continue
            # Leave the end of the run exclusively to the main E controller.
            if n>=760:break
            choice=select(allocation,done,finished)
            row=cuda_query()[card]
            if choice is None or ctl.training_wait() or row['free_mib']>=16384:
                report('WAITING',keys,F_committed=n,device=primary)
                time.sleep(60)
                continue
            worker,cell=choice
            spec=dict(sid=e,device=primary,cell=cell,worker=worker,kind='full',rep=None,lane=0)
            if not ctl.admitted(spec,row,[],peaks):
                report('WAITING_MEMORY',keys,free_mib=row['free_mib'])
                time.sleep(60)
                continue
            frozen_cell(f,e,cell,rows)
            if not context(keys):break
            try:job=ctl.Service(spec,None,peaks)
            except BlockingIOError:time.sleep(45);continue
            report('SCORED',keys,worker=worker,cell=cell,device=primary,service_pid=job.proc.pid)
            prior=count
        report('HANDOFF',keys)
    except Exception as exc:
        is_drift=isinstance(exc,ctl.Drift)
        if is_drift:
            ctl.L.seal(ctl.root('cold',e)/'drift.json',dict(reason=str(exc),time=stamp(),candidate='E'))
        report('UNSTABLE' if is_drift else 'BLOCKED',keys,why=str(exc)[:1200])
        raise
    finally:
        if job:
            job.stop('handover or stop')
            job.finish()

if __name__=='__main__':
    signal.signal(signal.SIGTERM,ctl.stopped)
    signal.signal(signal.SIGINT,ctl.stopped)
    with locked(R/'prestage_E.lock',False):
        keys=read(R/'pair_next.json')['signatures']
        require(context(keys),'F not active or E already assigned')
        require(sha(D/'src/gr1_capacity.py')==read(R/'resource_plan.json')['script'],'resource policy changed')
        require(configure()==keys,'signature')
        launch(keys)
