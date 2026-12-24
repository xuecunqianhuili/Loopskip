"""R10F controller. Only prechecked R09 can be reused, never an incomplete or different case."""
from protocolf import *
from devices import env_for,now,require
from common import LOG
from monitor09 import resources,log
from monitor09 import queued
import argparse, fcntl, signal, os, contextlib, traceback


def controlled_exit(signum,frame):
    signal.signal(signum,signal.SIG_IGN)
    raise SystemExit(75)


def claim(lock):
    """A live R10F controller or its inherited worker lock defers this attempt."""
    ident=dict(root=str(OUT),task='R10F-evaluation',uid=os.getuid(),base=BASE_SHA,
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
    if "devices.py" in err and "assert free > 6 * 2**30" in err:return True
    return any(s in err for s in ('CUDA out of memory','TimeoutError:','Input/output error',
            'No space left on device','ConnectionResetError:','BrokenPipeError:',
            'CUDA error: device is busy','CUDA error: unspecified launch failure'))


def admit(gpus,label):
    res=resources()
    field='eligible'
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
    meta=read(RESULTS/case/'spec.json')
    adapter=read(EVAL_PLAN)['adapter_sha256']
    saved={}
    # Validate *every* existing commit, including workers that have no remaining work.
    for i in ids:
        path=wave_path(case,stage,i)
        if not path.is_file():continue
        committed(case,stage,meta,pl,i)
        entry=read(path)
        execution=entry['execution']
        assert execution['signature']==meta and execution['topology']==pl['protocol']['topology'][waves[i]['worker']]
        origin=read(LOG/'eval'/case/stage/execution['attempt']/'execution.json')
        assert origin['adapter_sha256']==adapter and i in origin['planned'][str(waves[i]['gpu'])]
        saved[str(i)]=digest(path)
    todo=sorted({waves[i]['gpu'] for i in ids if str(i) not in saved})
    if not todo: return
    admit(todo,f'{case}_{stage}')
    attempt=str(time.time_ns())
    folder=LOG/'eval'/case/stage/attempt
    folder.mkdir(parents=True,exist_ok=False)
    prior=span(case,stage)
    job=dict(case=case,stage=stage,attempt=attempt,utc=now(),elapsed=0,processes={},status='STARTED')
    start=time.monotonic()
    processes={}
    job.update(manager=os.getpid(),preserved=saved,adapter_sha256=read(EVAL_PLAN)["adapter_sha256"],ports=[],planned={str(g):[i for i in ids if waves[i]['gpu']==g
               and not wave_path(case,stage,i).is_file()] for g in todo})
    save(folder/'execution.json',job)
    try:
        for g in todo:
            cmd=[sys.executable,'src/workerf.py',case,stage,attempt,str(os.getpid())]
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
                assert all(digest(wave_path(case,stage,int(i)))==sha for i,sha in saved.items())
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
            return [strip_times(row) for row in rows]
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
              differences=0,excluded_from_formal=4*len(records)*2,ignored=list(IGNORED)))


def init_checks(case,meta,pl):
    """Save the first half of repeatA. A different controller resumes the same stage by discovery."""
    assert case in CASES and meta==read(RESULTS/case/'spec.json')
    first=pl['protocol']['repeat'][:4]
    print(now(),case,'partial repeatA',first)
    return first


def restart_check(case,pl,meta,lock):
    path=C/f'restart_{case}.json'
    first=pl['protocol']['repeat'][:4]
    last=pl['protocol']['repeat'][4:]
    def receipt(w):
        f=wave_path(case,'repeatA',w)
        vals=read(f)
        assert vals['execution']['signature']==meta
        assert canonical(vals['rows'])==vals['sha256']
        folder=LOG/'eval'/case/'repeatA'/vals['execution']['attempt']
        rec=read(folder/'execution.json')
        assert rec['adapter_sha256']==read(EVAL_PLAN)['adapter_sha256']
        return dict(wave=w,sha256=digest(f),mtime_ns=f.stat().st_mtime_ns,inode=f.stat().st_ino,
                    manager=rec['manager'],attempt=rec['attempt'],worker=vals['execution']['worker_pid'])
    if not all(wave_path(case,'repeatA',i).exists() for i in first):
        cmd=[sys.executable,'src/evalf.py','bootstrap',case,str(lock),str(os.getpid())]
        ans=subprocess.run(cmd,start_new_session=True,pass_fds=(lock,))
        if ans.returncode==75 or ans.returncode<0:raise SystemExit(75)
        ans.check_returncode()
    before=[receipt(w) for w in first]
    repeat(case,pl,meta,lock)
    assert before==[receipt(w) for w in first]
    after=[receipt(w) for w in last]
    assert {x['manager'] for x in before}.isdisjoint(x['manager'] for x in after)
    assert {x['worker'] for x in before}.isdisjoint(x['worker'] for x in after)
    assert {x['attempt'] for x in before}.isdisjoint(x['attempt'] for x in after)
    atomic(path,dict(status='PASS',case=case,stage='repeatA',preserved=before,resumed=after,
            recovered=len(before),new=len(after),overwritten=0,protocol_sha256=pl['protocol_sha256'],
            full_repeats=2,excluded_from_formal=64,repeat_sha256=digest(C/f'repeat_{case}.json')))


def decide(case,pl,meta):
    """A historical mismatch triggers a *full* fresh run. No mixed reuse and no score selection."""
    dst=C/f'reuse_{case}.json'
    if dst.exists():
        x=read(dst)
        assert x['spec']==meta and x['repeat_sha256']==digest(C/f'repeat_{case}.json')
        return x
    cnd=C/f'candidate_{case}.json'
    assert digest(cnd)==read(C/'eval_prepared.json')['candidates'][case]['sha256']
    candidate=read(cnd)
    assert candidate['spec']==meta and candidate['status'] in ('PASS','FALLBACK')
    source=case[0]+'_'+case[-2:]
    previous=R09/'results'/source
    changed=[]
    if candidate['status']=='PASS':
        if not (previous/'episodes.jsonl').exists() or digest(previous/'episodes.jsonl')!=candidate['episode_sha256']:
            changed.append(dict(field='episodes.jsonl sha256',cause='historical file unavailable or changed'))
        if not (previous/'run.json').exists() or digest(previous/'run.json')!=candidate['run_sha256']:
            changed.append(dict(field='run.json sha256',cause='historical manifest unavailable or changed'))
        for w in range(500):
            path=R09/f'recordings/{source}/wave_{w:03d}.json'
            if not path.exists() or digest(path)!=candidate['wave_sha256'][w]:
                changed.append(dict(field='historical wave sha256',wave=w)); continue
            if w not in pl['protocol']['repeat']:continue
            rows=[normalized(r,meta) for r in read(path)['rows']]
            current=committed(case,'repeatA',meta,pl,w)
            for hist,fresh in zip(rows,current,strict=True):
                diff=[k for k in sorted(set(hist)|set(fresh)) if k not in IGNORED and k!='call_trace' and canonical(hist.get(k))!=canonical(fresh.get(k))]
                if diff:
                    reason='trajectory'
                    for subset,cause in [(('gpu','worker','egl','wave','slot','uuid'),'topology'),
                            (('initial_state','initial_state_sha256'),'state'),
                            (('first_frame_sha256',),'initial rendering'),(('active_slots',),'batching')]:
                        if any(k in diff for k in subset):reason=cause;break
                    changed.append(dict(wave=w,key=list(key(fresh)),fields=diff,first_candidate_cause=reason))
    else:
        changed.append(dict(field='source audit',reason=candidate['reason'],trace=candidate['traceback']))
    rec=dict(case=case,source_case=source,spec=meta,reused=not changed,diagnostics=changed,
             candidate_sha256=digest(cnd),repeat_sha256=digest(C/f'repeat_{case}.json'),
             compared_to_history=32 if candidate['status']=='PASS' else 0)
    atomic(dst,rec)
    print(now(),case,'reuse' if rec['reused'] else 'full historical fallback',changed[:1],flush=True)
    return rec


def stage_reuse(case,pl,meta):
    candidate=read(C/f'candidate_{case}.json')
    assert candidate['status']=='PASS'
    old=candidate['source_case']
    source=R09/'results'/old
    assert digest(source/'episodes.jsonl')==candidate['episode_sha256']
    assert digest(source/'run.json')==candidate['run_sha256']
    run=read(source/'run.json')
    # Directory rename publishes exactly 500 waves. An interruption is resumable inside the private staging area.
    target=REC/case
    scratch=OUT/'runtime'/('reuse_'+case)
    stage=target if target.exists() else scratch
    stage.mkdir(parents=True,exist_ok=True)
    with (source/'episodes.jsonl').open() as stream:
        for w in range(500):
            name=f'wave_{w:03d}.json'
            p=R09/'recordings'/old/name
            assert digest(p)==candidate['wave_sha256'][w]
            x=read(p)
            rows=[normalized(r,meta) for r in x['rows']]
            assert all(canonical(normalized(json.loads(next(stream)),meta))==canonical(r) for r in rows)
            x.update(rows=rows,sha256=canonical(rows))
            x['execution']['signature']=normalized(x['execution']['signature'],meta)
            atomic(stage/name,x)
        assert not stream.read().strip()
    assert len(list(stage.glob('wave_*.json')))==500
    if stage!=target:
        stage.rename(target)
        fd=os.open(REC,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    return run


def publish(case,meta,pl,original):
    folder=RESULTS/case
    rows=[]
    peak=0.
    for w in range(500):
        current=committed(case,'formal',meta,pl,w)
        if w in pl['protocol']['repeat']:
            ref=committed(case,'repeatA',meta,pl,w)
            compare=legacy if original else strip_times
            assert all(canonical(compare(x))==canonical(compare(y)) for x,y in zip(current,ref,strict=True)),(case,w)
        rows.extend(current)
        peak=max(peak,read(wave_path(case,'formal',w))['peak_GiB'])
    assert list(map(key,rows))==slot_order(pl) and len(set(map(key,rows)))==len(rows)==2000
    assert peak>0
    if case!='F3_42':
        with (RESULTS/'F3_42'/'episodes.jsonl').open() as f:
            for ref,r in zip(f,rows,strict=True):
                a=json.loads(ref)
                fields=('gpu','uuid','egl','pci','worker','wave','slot','initial_state','initial_state_sha256','first_frame_sha256')
                assert key(a)==key(r) and all(canonical(r[k])==canonical(a[k]) for k in fields),(case,key(r))
    raw=b''.join((json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode() for r in rows)
    path=folder/'episodes.jsonl'
    atomic(path,raw,raw=True)
    if original:
        assert original['peak_GiB']==peak and original['episodes']==len(rows)
        run=dict(original,**meta,reused=True,source_case=original['case'],episodes_sha256_source=original['episodes_sha256'],
                 episodes_sha256=digest(path),reuse_evidence_sha256=digest(C/f'reuse_{case}.json'))
    else:
        wall=span(case,'formal')
        first=min(int(p.parent.name) for p in attempts(case,'formal'))
        last=max(p.stat().st_mtime_ns for p in attempts(case,'formal'))
        total=max(wall,(last-first)*1.e-9)
        assert wall>0
        run=dict(**meta,episodes=2000,waves=500,peak_GiB=peak,wall_s=wall,reused=False,
                 interruption_s=total-wall,net_execution_s=wall,full_episodes_per_hour=7200000/total,
                 attempts=[str(p.relative_to(OUT)) for p in attempts(case,'formal')],
                 episodes_per_hour=7200000/wall,episodes_sha256=digest(path),
                 full_elapsed_s=(read(folder/'run.json')['full_elapsed_s'] if (folder/'run.json').exists() else total))
        progress(case,'formal',range(500),wall)
    atomic(folder/'run.json',run)
    print(now(),case,'verified',len(rows),'episodes',run['reused'],run['episodes_sha256'],flush=True)


def aggregate(cases,path):
    hashes={case:digest(C/f'G4_{case}.json') for case in cases}
    for case in cases:
        rec=read(C/f'G4_{case}.json')
        assert rec['status']=='PASS' and rec['model']==case.split('_')[0]
        assert rec['protocol_sha256']==PROTOCOL and rec['topology_sha256']==TOPOLOGY
        assert rec['adapter_sha256']==read(EVAL_PLAN)['adapter_sha256']
        assert rec['cases'][case]['run_sha256']==digest(RESULTS/case/'run.json')
        assert rec['cases'][case]['episodes_sha256']==digest(RESULTS/case/'episodes.jsonl')
    atomic(path,dict(status='PASS',cases=hashes,protocol_sha256=PROTOCOL,topology_sha256=TOPOLOGY,
        adapter_sha256=read(EVAL_PLAN)['adapter_sha256'],excluded_from_formal=64*len(cases),
        real_selfcheck_per_seed=64,episodes=2000*len(cases)))


def run_case(case,lock):
    assert case in CASES
    pl=verified()
    prep=read(C/'eval_prepared.json')
    assert prep['status']=='PASS' and prep['plan_sha256']==digest(EVAL_PLAN)
    for prior in CASES[:CASES.index(case)]:
        gate=read(C/f'G4_{prior}.json')
        assert gate['status']=='PASS' and gate['cases'][prior]['run_sha256']==digest(RESULTS/prior/'run.json')
    folder=RESULTS/case
    meta=spec(case,pl)
    atomic(folder/'spec.json',meta)
    if not (folder/'run.json').exists():
        restart_check(case,pl,meta,lock)
        original=None
        if case in HISTORY and decide(case,pl,meta)['reused']:
            original=stage_reuse(case,pl,meta)
        else:
            launch(case,'formal',range(500),pl,lock)
        publish(case,meta,pl,original)
    run=read(folder/'run.json')
    assert all(run[k]==v for k,v in meta.items()) and run['episodes']==2000
    assert digest(folder/'episodes.jsonl')==run['episodes_sha256']
    assert read(C/f'repeat_{case}.json')['spec']==meta
    assert read(C/f'restart_{case}.json')['status']=='PASS'
    assert read(C/f'repeat_{case}.json')['status']=='PASS'
    record=dict(reused=run['reused'],run_sha256=digest(folder/'run.json'),
        repeat_sha256=digest(C/f'repeat_{case}.json'),restart_sha256=digest(C/f'restart_{case}.json'),
        episodes_sha256=run['episodes_sha256'],selfcheck_execution_s=span(case,'repeatA')+span(case,'repeatB'))
    atomic(C/f'G4_{case}.json',dict(status='PASS',model=meta['model'],cases={case:record},
        protocol_sha256=pl['protocol_sha256'],topology_sha256=pl['topology_sha256'],
        adapter_sha256=read(EVAL_PLAN)['adapter_sha256'],excluded_from_formal=64,real_selfcheck_per_seed=64))
    if all((C/f'G4_{k}.json').exists() for k in HISTORY):aggregate(HISTORY,C/'G4_history.json')
    if all((C/f'G4_{k}.json').exists() for k in CASES):aggregate(CASES,C/'G4.json')


def b1():
    import resource
    for case in CASES:assert read(RESULTS/case/'run.json')['episodes']==2000
    assert read(C/'G4.json')['status']=='PASS'
    path=RESULTS/'b1.json'
    if path.exists():
        assert read(path)['protocol_sha256']==verified()['protocol_sha256']
        return
    snapshot=resources()
    # Hold a pair of FP32 policies at once, allow an extra resident model on top of the B4 budget.
    candidates=[i for i in snapshot['eligible'] if snapshot['devices'][i]['free_MiB']>=15360]
    candidates=[g for g in candidates if g in snapshot['exclusive']] or candidates
    if not candidates:
        log(LOG/'eval_admission.jsonl',dict(label='B1',rule='pair 15360 MiB',resources=snapshot))
        raise SystemExit(75)
    g=max(candidates,key=lambda idx:snapshot['devices'][idx]['free_MiB'])
    log(LOG/'eval_admission.jsonl',dict(label='B1',rule='pair 15360 MiB, exclusive preferred, shared flagged',requested=[g],resources=snapshot))
    os.environ.update(env_for([g]))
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
    for (a,w,s,t),r in zip(data,read(wave_path('F3_42','repeatA',0))['rows'],strict=True):
        assert hashlib.sha256(a.tobytes()+w.tobytes()).hexdigest()==r['first_frame_sha256']
    config=read(EVAL_PLAN)
    pairs=config['b1_pairs']
    result=dict(gpu=g,uuid=MAP[g]['visible'],observations_sha256=digest(inputs),models={},
               protocol_sha256=pl['protocol_sha256'],topology_sha256=pl['topology_sha256'],
               seed=42,device=torch.cuda.get_device_name(),start=now(),pairs=pairs,blocks=[],
               units='ms',sequence='F3_42 repeatA wave 0 slots 0..3 cyclic',cuda_graph=False,
               exclusive=g in snapshot['exclusive'],process=os.getpid(),occupancy_samples=[],
               model_timing='synchronous wall time from input ready through policy.plan, including denormalization',
               segment_timing='CUDA event VAE, video plus text conditioning, action denoising plus denormalization. Synchronous wall for preprocessing, model, postprocessing and end to end.')
    def sample(label):
        cur=resources()
        gpu=cur['devices'][g]
        pids=gpu['pids']
        alone=set(pids)=={os.getpid()} and g not in cur['queued']
        result['exclusive']=result['exclusive'] and alone
        clocks=subprocess.check_output(['nvidia-smi','-i',gpu['uuid'],
            '--query-gpu=clocks.current.sm,clocks.current.memory,pstate,power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(', ')
        usage=resource.getrusage(resource.RUSAGE_SELF)
        result['occupancy_samples'].append(dict(utc=cur['utc'],label=label,pids=pids,exclusive=alone,
            gpu_util=gpu['util'],used_MiB=gpu['used_MiB'],sm_MHz=clocks[0],memory_MHz=clocks[1],
            pstate=clocks[2],watts=clocks[3],loadavg=list(os.getloadavg()),n_cpu=len(os.sched_getaffinity(0)),
            cpu_ticks=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]],
            ctx_switches=usage.ru_nvcsw,involuntary_switches=usage.ru_nivcsw,
            cpu_psi=Path('/proc/pressure/cpu').read_text() if Path('/proc/pressure/cpu').exists() else None))
    fields=('total','preprocess','model','vae','vision','action','postprocess')
    stamps=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    def measure(policy,j,part):
        a,w,s,t=data[j%len(data)]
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
        if part is not None:
            values=((end-tick)*1.e-6,(t1-tick)*1.e-6,(t2-t1)*1.e-6,stamps[0].elapsed_time(stamps[1]),
                     stamps[1].elapsed_time(stamps[2]),stamps[2].elapsed_time(stamps[4]),(end-t2)*1.e-6)
            for field,val in zip(fields,values,strict=True):part[field+'_ms'].append(val)
            part['command_sha256'].append(raw_sha(cmd))
        return raw_sha(cmd)

    for pair,order in enumerate(pairs):
        models=order[:2]
        assert order==models+models[::-1]
        policy={}
        expected={}
        for model in models:
            meta=spec(model+'_42',pl)
            policy[model]=Resident(model,model_path(model),8,8,5,noise_seed=42)
            result['models'][model]=dict({k+'_ms':[] for k in fields},model_sha256=meta['model_sha256'],
                        warmup=config['b1_warmup'],iterations=100,command_sha256=[])
        for model in models:
            sample('prewarm_'+model)
            for j in range(config['b1_warmup']):
                cmd=measure(policy[model],j,None)
                assert expected.setdefault((model,j%4),cmd)==cmd
        for cycle in range(config['b1_cycles']):
            for b,model in enumerate(order):
                sample(f'pair_{pair}_cycle_{cycle}_block_{b}')
                torch.cuda.reset_peak_memory_stats()
                part=result['models'][model]
                first=len(part['total_ms'])
                slots=[]
                for j in range(first,first+config['b1_block']):
                    cmd=measure(policy[model],j,part)
                    assert expected[model,j%4]==cmd
                    slots.append(j%4)
                part['peak_GiB']=max(part.get('peak_GiB',0.),torch.cuda.max_memory_allocated()/2**30)
                result['blocks'].append(dict(pair=pair,cycle=cycle,block=b,model=model,first_index=first,
                             iterations=len(slots),slots=slots))
        assert all(len(result['models'][m]['total_ms'])==100 for m in models)
        sample('post_pair_'+str(pair))
        del policy
        torch.cuda.empty_cache()
    result.update(end=now(),status='PASS')
    atomic(path,result)
    print(now(),'B1 complete','exclusive' if result['exclusive'] else 'shared',flush=True)


def main():
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    assert Path.cwd()==OUT and os.getenv('WAM_HARNESS_RECORDINGS')==str(REC)
    signal.signal(signal.SIGTERM,controlled_exit)
    if sys.argv[1:2]==['bootstrap']:
        from workerf import follow_parent
        _,_,case,fd,ppid=sys.argv
        fd=int(fd)
        follow_parent(int(ppid))
        assert os.fstat(fd).st_ino==(OUT/'runtime/eval.lock').stat().st_ino
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pl=verified()
        ids=init_checks(case,spec(case,pl),pl)
        launch(case,'repeatA',ids,pl,fd)
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','history','b1',*CASES])
    args=parser.parse_args()
    with (OUT/'runtime/eval.lock').open('a+') as lock:
        claim(lock)
        recover_orphans()
        if args.action=='prepare':prepare()
        elif args.action=='b1':b1()
        elif args.action=='history':
            for case in HISTORY:run_case(case,lock.fileno())
        else:run_case(args.action,lock.fileno())


if __name__=='__main__':
    main()
