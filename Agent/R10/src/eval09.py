"""R09 six-case controller. One ordered matrix, immutable wave commits, two independent repeats."""
from protocol09 import *
from devices import env_for,now,require
from common import LOG
from monitor09 import resources,log
from history09 import compare
import argparse, fcntl, signal, os, contextlib, traceback


def controlled_exit(signum,frame):
    signal.signal(signum,signal.SIG_IGN)
    raise SystemExit(75)


def claim(lock):
    """A live R09 controller or its inherited worker lock defers this attempt."""
    ident=dict(root=str(OUT),task='R09-evaluation',uid=os.getuid(),base=BASE_SHA,
               boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    inode=os.fstat(lock.fileno())
    assert inode.st_uid==ident['uid'] and Path(lock.name).resolve().parent==OUT/'runtime'
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        owner={}
        for _ in range(5):
            try:
                lock.seek(0)
                owner=json.load(lock)
                break
            except json.JSONDecodeError:
                time.sleep(.1)
        if owner.get('identity')!=ident or owner.get('inode')!=inode.st_ino:
            raise RuntimeError('foreign eval lock, no takeover')
        log(LOG/'eval_lock_wait.jsonl',dict(utc=now(),waiting_pid=os.getpid(),owner=owner))
        raise SystemExit(75)
    lock.seek(0)
    lock.truncate()
    json.dump(dict(identity=ident,inode=inode.st_ino,pid=os.getpid(),started=now()),lock)
    lock.flush()
    os.fsync(lock.fileno())


def recover_orphans():
    """Called only once all inherited eval.lock descriptors have been released."""
    for file in sorted((LOG/'eval').glob('*/*/*/execution.json')):
        rec=read(file)
        if rec.get('finished') or rec.get('orphan_recovered'): continue
        assert rec['attempt']==file.parent.name and rec['case'] in CASES
        # The manager is unavailable after SIGKILL. Use the last worker evidence and
        # retain the original heartbeat instead of attributing the entire outage.
        last=max(p.stat().st_mtime_ns for p in file.parent.iterdir() if p.is_file())
        delta=max(0.,(last-int(rec['attempt']))*1.e-9)
        prev=rec['elapsed']
        rec.update(status='ORPHANED',orphan_recovered=now(),last_observation_ns=last,
                   manager_heartbeat_s=prev,elapsed=max(prev,delta),
                   orphan_elapsed_s=max(0.,delta-prev),estimate='last durable worker or manager evidence')
        log(LOG/'eval_orphans.jsonl',rec)
        save(file,rec)


def infrastructure(rc,err):
    if rc<0 or rc==75: return True
    return any(s in err for s in ('CUDA out of memory','TimeoutError:','Input/output error',
            'No space left on device','ConnectionResetError:','BrokenPipeError:',
            'CUDA error: device is busy','CUDA error: unspecified launch failure'))


def admit(gpus,label):
    res=resources()
    field='exclusive' if label=='B1' else 'eligible'
    allowed=res.get(field,[])
    log(LOG/'eval_admission.jsonl',dict(label=label,rule=field,requested=gpus,resources=res))
    if not set(gpus)<=set(allowed):
        print('admission deferred',label,field,gpus,allowed)
        raise SystemExit(75)


def progress(case,stage,ids,elapsed):
    done=sum(wave_path(case,stage,w).is_file() for w in ids)
    save(LOG/'eval_live.json',dict(case=case,stage=stage,utc=now(),completed_waves=done,
        total_waves=len(ids),episodes=4*done,wall_s=elapsed,eta_s=elapsed*(len(ids)-done)/done if done else None,
        episodes_per_hour=4*done*3600/elapsed if elapsed else None))
    return done


def attempts(case,stage):
    return sorted((LOG/'eval'/case/stage).glob('*/execution.json'))


def span(case,stage):
    return sum(read(p)['elapsed'] for p in attempts(case,stage))


def launch(case,stage,ids,pl,lock):
    waves=pl['protocol']['waves']
    todo=sorted({waves[i]['gpu'] for i in ids if not wave_path(case,stage,i).is_file()})
    if not todo: return
    admit(todo,f'{case}_{stage}')
    attempt=str(time.time_ns())
    folder=LOG/'eval'/case/stage/attempt
    folder.mkdir(parents=True,exist_ok=False)
    prior=span(case,stage)
    job=dict(case=case,stage=stage,attempt=attempt,utc=now(),elapsed=0,processes={},status='STARTED')
    start=time.monotonic()
    processes={}
    job.update(manager=os.getpid(),planned={str(g):[i for i in ids if waves[i]['gpu']==g
               and not wave_path(case,stage,i).is_file()] for g in todo})
    save(folder/'execution.json',job)
    try:
        for g in todo:
            cmd=[sys.executable,'src/worker09.py',case,stage,attempt,str(os.getpid())]
            with (folder/f'gpu{g}.log').open('xb') as f:
                proc=subprocess.Popen(cmd,stdout=f,stderr=f,env=env_for([g]),start_new_session=True,pass_fds=(lock,))
            job['processes'][str(g)]=dict(pid=proc.pid,cmd=cmd)
            processes[g]=proc
            save(folder/'execution.json',job)
        while True:
            codes={str(g):proc.poll() for g,proc in processes.items()}
            job.update(elapsed=time.monotonic()-start,exit_codes=codes)
            job['waves']=progress(case,stage,ids,job['elapsed']+prior)
            save(folder/'execution.json',job)
            if any(rc not in (0,None) for rc in codes.values()):
                job['status']='INTERRUPTED'
                # No normal failure is a retry candidate. Only process death or explicit
                # infrastructure failures leave incomplete waves available for recovery.
                faults=[]
                for g,rc in codes.items():
                    if rc in (None,0): continue
                    err=(folder/f'gpu{g}.log').read_text(errors='replace')[-10000:]
                    faults.append(infrastructure(rc,err))
                job['infrastructure_failure']=all(faults)
                if faults and all(faults): raise SystemExit(75)
                raise RuntimeError(f'worker error {codes} in {folder}')
            if all(rc==0 for rc in codes.values()):
                assert job['waves']==len(ids)
                job['status']='COMPLETE'
                break
            time.sleep(5)
    except BaseException as exc:
        job.update(status='INTERRUPTED',reason=repr(exc))
        raise
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGTERM)
        for proc in processes.values():
            try: proc.wait(15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        job.update(elapsed=time.monotonic()-start,finished=now(),
                   final_codes={str(g):proc.returncode for g,proc in processes.items()},
                   uncommitted=[i for i in ids if not wave_path(case,stage,i).is_file()])
        save(folder/'execution.json',job)


def repeat(case,pl,meta,lock):
    ids=pl['protocol']['repeat']
    for stage in ('repeatA','repeatB'):
        launch(case,stage,ids,pl,lock)
    records=[]
    pad=set()
    for w in ids:
        stages=['repeatA','repeatB']
        inputs=[read(wave_path(case,st,w)) for st in stages]
        a,b=[committed(case,st,meta,pl,w) for st in stages]
        ia,ib=(x['execution'] for x in inputs)
        assert ia['attempt']!=ib['attempt'] and ia['worker_pid']!=ib['worker_pid']
        assert set(ia['clients']).isdisjoint(ib['clients'])
        def fixed(rows):
            return [{k:v for k,v in row.items() if k not in ('request_ms','batch_ms','wall_s')} for row in rows]
        if canonical(fixed(a))!=canonical(fixed(b)):
            diff=[[k for k in x if canonical(x[k])!=canonical(y[k])] for x,y in zip(fixed(a),fixed(b))]
            save(C/f'repeat_{case}_failure_{time.time_ns()}.json',dict(wave=w,differences=diff))
            raise AssertionError(f'non-deterministic wave {w}: {diff}')
        if len(set(r['requests'] for r in a))>1: pad.add(a[0]['gpu'])
        records.append(dict(wave=w,sha256=canonical(fixed(a)),files=[digest(wave_path(case,st,w)) for st in stages],
                     gpu=a[0]['gpu'],attempts=[ia['attempt'],ib['attempt']],workers=[ia['worker_pid'],ib['worker_pid']]))
    assert pad==set(t['gpu'] for t in pl['protocol']['topology'])
    assert len(ids)==len(records)>0
    atomic(C/f'repeat_{case}.json',dict(status='PASS',spec=meta,waves=records,padding_gpus=sorted(pad),
              differences=0,excluded_from_formal=4*len(records)*2,ignored=['wall_s','batch_ms','request_ms']))


def publish(case,meta,pl):
    folder=RESULTS/case
    rows=[]
    peak=0.
    for w in range(500):
        current=committed(case,'formal',meta,pl,w)
        if w in pl['protocol']['repeat']:
            reference=committed(case,'repeatA',meta,pl,w)
            for x,y in zip(current,reference,strict=True):
                assert all(canonical(x[k])==canonical(y[k]) for k in x if k not in
                           ('wall_s','request_ms','batch_ms')),('repeat/formal mismatch',case,w,key(x))
        rows.extend(current)
        peak=max(peak,read(wave_path(case,'formal',w))['peak_GiB'])
    assert len(set(map(key,rows)))==len(rows)==2000
    assert peak>0
    if case=='B0_42':
        compare(rows,pl)
    else:
        with (RESULTS/'B0_42'/'episodes.jsonl').open() as f:
            for ref,r in zip(f,rows,strict=True):
                a=json.loads(ref)
                fields=('gpu','egl','worker','wave','slot','initial_state_sha256','first_frame_sha256')
                assert key(a)==key(r) and all(r[k]==a[k] for k in fields),(case,key(r))
    raw=b''.join((json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode() for r in rows)
    path=folder/'episodes.jsonl'
    atomic(path,raw,raw=True)
    wall=span(case,'formal')
    total=time.time()-min(int(p.parent.name) for p in attempts(case,'formal'))*1.e-9
    assert wall>0
    run=dict(**meta,episodes=2000,waves=500,peak_GiB=peak,wall_s=wall,
             attempts=[str(p.relative_to(OUT)) for p in attempts(case,'formal')],
             episodes_per_hour=7200000/wall,episodes_sha256=digest(path),
             full_elapsed_s=(read(folder/'run.json')['full_elapsed_s'] if (folder/'run.json').exists() else total))
    atomic(folder/'run.json',run)
    progress(case,'formal',range(500),wall)
    print(case,run)


def matrix(case,lock):
    pl=verified()
    for previous in CASES[:CASES.index(case)]:
        folder=RESULTS/previous
        done=read(folder/'run.json')
        assert done['protocol_sha256']==pl['protocol_sha256'] and done['episodes']==2000
        assert digest(folder/'episodes.jsonl')==done['episodes_sha256']
    meta=spec(case,pl)
    atomic(RESULTS/case/'spec.json',meta)
    repeat(case,pl,meta,lock)
    launch(case,'formal',range(500),pl,lock)
    publish(case,meta,pl)


def exclusive(g):
    import xml.etree.ElementTree as ET
    node=ET.fromstring(subprocess.check_output(['nvidia-smi','-i',MAP[g]['visible'],'-q','-x'],timeout=30)).find('gpu')
    assert node.findtext('uuid')==MAP[g]['visible']
    pids={int(p.findtext('pid')) for p in node.findall('processes/process_info')}
    if pids!={os.getpid()}:
        log(LOG/'b1_conflicts.jsonl',dict(gpu=g,pids=sorted(pids),utc=now()))
        raise SystemExit(75)


def b1(gpus):
    for case in CASES: assert read(RESULTS/case/'run.json')['episodes']==2000
    path=RESULTS/'b1.json'
    if path.exists():
        assert read(path)['protocol_sha256']==verified()['protocol_sha256']
        return
    if gpus is None: gpus=[read(PLAN)['protocol']['topology'][0]['gpu']]
    assert len(gpus)==1
    g=gpus[0]
    admit(gpus,'B1')
    # Set the single UUID before importing torch or loading any dependency that can query CUDA.
    os.environ.update(env_for(gpus))
    pl=verified()
    import torch
    import numpy as np
    assert not torch.cuda.is_initialized()
    require(g)
    from inference import Resident, DEFAULT_PROMPT
    from adapter.eval_libero import to_libero_actions,format_views
    inputs=C/'b1_inputs.npz'
    with np.load(inputs,allow_pickle=False) as arr:
        data=[(a,w,s,str(t)) for a,w,s,t in zip(*(arr[k] for k in ('agentview','wrist','states','tasks')),strict=True)]
    assert len(data)==4
    for (a,w,s,t),r in zip(data,read(wave_path('B0_42','repeatA',0))['rows'],strict=True):
        assert hashlib.sha256(a.tobytes()+w.tobytes()).hexdigest()==r['first_frame_sha256']
    result=dict(gpu=g,uuid=MAP[g]['visible'],observations_sha256=digest(inputs),models={},
               protocol_sha256=pl['protocol_sha256'],topology_sha256=pl['topology_sha256'],
               seed=42,device=torch.cuda.get_device_name(),start=now(),
               units='ms',sequence='B0_42 repeatA wave 0 slots 0..3 cyclic',cuda_graph=False)
    for model in ('B0','C','F'):
        meta=spec(model+'_42',pl)
        policy=Resident(model,model_path(model),8,8,5,noise_seed=42)
        stamps=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        fields=('total','preprocess','vae','vision','action','postprocess')
        part={k+'_ms':[] for k in fields}
        torch.cuda.reset_peak_memory_stats()
        for j in range(120):
            if j%10==0: exclusive(g)
            a,w,s,t=data[j%4]
            torch.cuda.synchronize()
            tick=time.perf_counter_ns()
            x=format_views((a,w))
            args=policy.inputs(x[None],torch.as_tensor(s)[None],[DEFAULT_PROMPT.format(task=t)])
            torch.cuda.synchronize()
            t1=time.perf_counter_ns()
            pred=policy.plan(args,stamps)
            torch.cuda.synchronize()
            t2=time.perf_counter_ns()
            cmd=to_libero_actions(pred[0].cpu().numpy())
            torch.cuda.synchronize()
            end=time.perf_counter_ns()
            assert cmd.shape==(8,7) and np.isfinite(cmd).all()
            if j>=20:
                values=((end-tick)*1.e-6,(t1-tick)*1.e-6,stamps[0].elapsed_time(stamps[1]),
                         stamps[1].elapsed_time(stamps[2]),stamps[2].elapsed_time(stamps[4]),(end-t2)*1.e-6)
                for field,val in zip(fields,values,strict=True): part[field+'_ms'].append(val)
        exclusive(g)
        result['models'][model]=dict(**part,model_sha256=meta['model_sha256'],warmup=20,
                    iterations=100,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        del policy
        torch.cuda.empty_cache()
    result.update(end=now(),status='PASS')
    atomic(path,result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['plan','matrix','b1'])
    parser.add_argument('--gpus')
    parser.add_argument('--case')
    args=parser.parse_args()
    gpus=list(map(int,args.gpus.split(','))) if args.gpus else None
    # Match the R08 serving process. Training-only workspace pinning does not alter deployment.
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
    signal.signal(signal.SIGTERM,controlled_exit)
    with (OUT/'runtime/eval.lock').open('a+') as lock:
        claim(lock)
        recover_orphans()
        if args.action=='plan':
            p=plan(gpus or list(IDS))
            atomic(PLAN,p)
            print('locked protocol',p['protocol_sha256'])
        elif args.action=='matrix':
            cases=[args.case.replace('-','_')] if args.case else CASES
            for case in cases: matrix(case,lock.fileno())
        else: b1(gpus)


if __name__=='__main__':
    main()
