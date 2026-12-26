"""Run independent non-timing GPU replay gates for the existing controller only."""
import sys, time, signal, math, os
from common13 import OUT, D, R, read, locked, require, stamp, write, BENCH, cuda_query
sys.path.insert(0,str(OUT/'shared/eval'))
import run as ctl
require(BENCH=='robocasa_gr1',"GR1 only")
native_budget=ctl.payload

def replay_budget(kind,peaks):
    # A secondary Step-0 never loads two models for timing. Use even the
    # two-model measured peak plus 20% and the scheduler's separate 4096 MiB guard.
    require(kind in ('cold','step0'),"gate-only job")
    return max(10240,math.ceil(1.2*max(peaks.values())))

def run(ids):
    target=read(R/'pair_next.json')['signatures']
    sid=target['F']
    state=read(R/'eval.json')
    require(state['phase']=='SCORED' and state['sig']==sid and state['candidate']=='F','F not active')
    primary=ctl.L.load(ctl.root("cold",sid)/"primary.json")
    ctl.verified_cards(sid)
    ctl.validate(sid,False)
    devices=ctl.render_map()
    require(all(i in devices and devices[i]!=primary for i in ids),"need eligible secondary GPU")
    peaks=ctl.previous_peaks(sid)
    require(peaks.get('step0',0)>0 and peaks.get('cold',0)>0,'no measured gate')
    ctl.payload=replay_budget
    active={}
    done=set()
    started=time.monotonic()
    wait={}
    path=R/'qualification.json'
    try:
        while len(done)<len(ids) and not ctl.interrupted():
            state=read(R/'eval.json')
            if state.get('sig')!=sid or state['stage'] not in ('WAITING','RUNNING') or ctl.training_wait():break
            try:os.kill(state['pid'],0)
            except ProcessLookupError:break
            rows={x['id']:x for x in cuda_query()}
            for i,service in list(active.items()):
                if service.proc.poll() is None:
                    ctl.observe(service,rows.get(i),peaks)
                    ctl.release_pressure(devices[i],rows.get(i),[service],peaks,False)
                if service.proc.poll() is not None:
                    del active[i]
                    if not service.finish():wait[i]=time.monotonic()+90
            for i in sorted(set(ids)-done-set(active)):
                if time.monotonic()<wait.get(i,0):continue
                dev=devices[i]
                job=ctl.next_gate(sid,dev,primary)
                if job is None:
                    # The live run.py controller verifies, certifies and dispatches.
                    ctl.verify_card(sid,dev,primary,False) if (ctl.gate(sid,dev)/"gate.json").exists() else None
                    done.add(i)
                    continue
                if time.monotonic()-started>1800:done.add(i);continue
                require(not job['timing'] and job['kind'] in ('step0','cold'),'not a secondary gate')
                job['lane']=0
                if not ctl.admitted(job,rows.get(i),[],peaks):continue
                if ctl.artifact(job).exists():continue
                try:active[i]=ctl.Service(job,None,peaks)
                except BlockingIOError:continue
            write(path,dict(time=stamp(),pid=os.getpid(),sid=sid,peaks=peaks,submitted=sorted(done),
                            services={i:[s.proc.pid,s.job['kind'],s.job['cell'],s.peak_mib] for i,s in active.items()}))
            time.sleep(4)
    finally:
        for s in active.values():s.stop("end gate helper")
        for s in active.values():s.finish()

if __name__=="__main__":
    signal.signal(signal.SIGTERM,ctl.stopped)
    signal.signal(signal.SIGINT,ctl.stopped)
    with locked(R/'qualify.lock',False):run([int(v) for v in sys.argv[1:]])
