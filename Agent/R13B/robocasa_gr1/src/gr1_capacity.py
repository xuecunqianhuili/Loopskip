"""Resource planning only. One gated GR1 controller, immutable B1 jobs and signatures."""
import sys, math, os, time, signal
from common13 import OUT,D,R,A,BENCH,write,read,locked,stamp,require,cuda_query,sha
sys.path.insert(0, str(OUT/'shared/eval'))
import run as ctl

def budget(measured, kind, peaks):
    use = ("cold","full","step0") if kind=="step0" else ("cold","full")
    high = max([int(measured.get(k,0)) for k in use]+[int(peaks.get(k,0)) for k in use])
    # Keep an extra 4 GiB beyond projected peaks via ctl.admitted. The 3 GiB
    # release and in-child checks, GPU lease and training priority stay enabled.
    return max(10240, math.ceil(1.20*high))

def configure():
    require(BENCH=="robocasa_gr1" and D.samefile("."),"GR1 only")
    keys=read(R/'pair_next.json')['signatures']
    f=keys['F']
    require(f==read(R/'eval_F.json')['sig'],"F signature changed")
    require(ctl.L.digest(dict(protocol=ctl.protocol(),model=ctl.receipt('E',False)))==keys['E'],
            "unexpected E signature")
    high=ctl.previous_peaks(f)
    require(high.get("step0") and high.get("cold"),"missing measurements")
    reference=read(A/'checks/gr1_capacity.json')
    require(reference["cold"] and reference["t5"]=="0","wrong capacity")
    high["full"]=max(high.get("full",0), reference["peak"],read(R/'eval.json').get('gpu_mib_high_water',{}).get("full",0))
    ctl.payload=lambda kind,peaks:budget(high,kind,peaks)
    write(R/'resource_plan.json',dict(time=stamp(),observed=high,source=f,expected=keys['E'],
          script=sha(__file__),guard_mib=ctl.GUARD,release_mib=ctl.PRESSURE,requested_gpus=list(range(8)),
          estimated={k:ctl.payload(k,{}) for k in ['full','step0','cold']},per_card=ctl.MAX_PER_CARD))
    return keys

def prestage(keys):
    """Use otherwise unavailable short headroom for E checks. Never starts a full worker."""
    f,e=keys['F'],keys['E']
    devs=ctl.render_map()
    sid=None
    gpu=None
    job=None
    peaks={}
    status=R/'prestage_E.json'
    def log(stage,**extra):
        v=dict(time=stamp(),stage=stage,pid=os.getpid(),gpu=gpu,sig=e,scored=False,**extra)
        print(v,flush=True)
        write(status,v)
    log('QUEUED')
    stop_at=time.monotonic()+3600
    try:
        while not ctl.interrupted() and time.monotonic()<stop_at:
            state=read(R/'eval.json')
            if state.get('sig')!=f or state['stage'] not in ('RUNNING','WAITING') or state.get('committed',0)>900:
                break
            if (R/'baseline.json').exists() or (R/'stop_pair').exists():break
            if ctl.training_wait():
                if job:break
                time.sleep(60)
                continue
            rows={g["id"]:g for g in cuda_query()}
            if gpu is None:
                # Only idle, already F-qualified GPUs falling short of the
                # stock full-worker reservation. Avoid taking a slot from F.
                choices=[i for i,d in devs.items() if d["uuid"] in state.get("qualified",[])
                         and not ctl.excluded(d,rows[i],[]) and
                         ctl.payload("step0",peaks)+ctl.GUARD<=rows[i]["free_mib"]<16384]
                if not choices:
                    time.sleep(20)
                    continue
                gpu=max(choices,key=lambda i:rows[i]['free_mib'])
                require(not (R/'eval_E.json').exists(),"E already initialized")
                sid=ctl.create('E')
                require(sid==e,"E signature changed")
                require((ctl.plan(f)/'full').samefile(ctl.plan(e)/'full'),"scene bank mismatch")
                log('CHECKED')
            d=devs[gpu]
            if job is not None:
                if job.proc.poll() is None:
                    ctl.observe(job,rows[gpu],peaks)
                    ctl.release_pressure(d,rows[gpu],[job],peaks,False)
                if job.proc.poll() is None:
                    time.sleep(3)
                    continue
                finished=job
                job=None
                if not finished.finish():
                    log("YIELDED")
                    time.sleep(90)
                    continue
            spec=ctl.next_gate(e,d,d)
            if spec is None:
                proof=ctl.verify_card(e,d,d,True)
                ctl.publish_gate(e,'E',{d["uuid"]:proof},d)
                log('PASS',speed=proof['speed'])
                return
            require(spec["kind"] in ("step0","cold"),"no early E scoring")
            if not ctl.admitted(spec,rows.get(gpu),[],peaks):
                time.sleep(45)
                continue
            spec["lane"]=0
            try:job=ctl.Service(spec,None,peaks)
            except BlockingIOError:
                time.sleep(20)
                continue
            ctl.L.seal(ctl.root('cold',e)/"primary.json",d)
            log('GATES',kind=spec['kind'],cell=spec['cell'],rep=spec['rep'],worker=job.proc.pid)
            time.sleep(3)
        log('DEFERRED')
    except Exception as exc:
        drift=isinstance(exc,ctl.Drift) or 'drift' in str(exc) or 'first difference' in str(exc)
        if drift and sid:
            ctl.L.seal(ctl.root('cold',e)/'drift.json',dict(reason=str(exc),time=stamp(),candidate='E'))
        log('UNSTABLE' if drift else 'BLOCKED',why=str(exc)[:1600])
        raise
    finally:
        if job is not None:
            job.stop("end of gate preparation")
            job.finish()

def main():
    if sys.argv[1:]==['prestage']:
        signal.signal(signal.SIGTERM,ctl.stopped)
        signal.signal(signal.SIGINT,ctl.stopped)
        with locked(R/'prestage_E.lock',False):
            prestage(configure())
        return 0
    require(sys.argv[1:]==['baseline'],'prestage | baseline')
    with locked(R/'prestage_E.lock',False):
        configure()
        require(read(R/'eval.json')['stage']=='COMPLETE' and read(R/'stage.json')['stage']=='DONE',
                "F not verified")
        return ctl.main()

if __name__=="__main__":
    raise SystemExit(main())
