"""R03: native SQLite commits are authoritative; sidecars prove physical-step consistency."""
from __future__ import annotations
from collections import Counter
import fcntl,hashlib,json,os,sqlite3,time,math,sys
from pathlib import Path

def read(p):return json.loads(p.read_text())

def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]

def save(p,record):
    if p.exists():
        assert read(p)==record,p
        return
    tmp=p.with_suffix('.'+str(time.time_ns())+'.part')
    tmp.write_text(json.dumps(record,allow_nan=False,indent=2))
    tmp.replace(p)

def native(root,snapshot=None):
    if sys.flags.optimize:raise RuntimeError('Validation requires assertions')
    root=Path(root).resolve()
    plan=read(root/'plan.json')
    eid=plan['eval_id']
    db=root/f'recording-{eid}.sqlite'
    rows={}; errors=[]; items=[]
    if not db.exists():return plan,db,items,rows,errors
    con=sqlite3.connect((snapshot or db).resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    con.row_factory=sqlite3.Row
    try:
        con.execute('BEGIN')
        run=con.execute('select eval_id from run_metadata').fetchone()
        if run is not None:assert run[0]==eid
        items=[dict(r) for r in con.execute('select * from work_queue order by item')]
        assert not items or len(items)==len(plan['queue'])
        assert all(i==r['item']==r['task_idx'] and r['eval_id'].startswith(eid+'-') for i,r in enumerate(items))
        for r in con.execute('select rowid,* from episode_results order by rowid'):
            r=dict(r)
            ctx=json.loads(r['context'])
            i=ctx['task_idx']
            job=plan['queue'][i]
            if not (all(ctx.get(k)==v for k,v in job.items()) and r['episode_id']==0 and
                    r['task_name']==job['name'] and r['eval_id']==items[i]['eval_id']):
                errors.append(dict(r,failure_reason='invalid_episode_identity',quarantine=True))
                continue
            if r['status']=='error' or r['failure_reason']:
                errors.append(r)
                continue
            try:
                assert r['status'] in ('success','fail') and i not in rows
                m=json.loads(r['metrics'])
                assert m['success'] is (r['status']=='success') and len(m['initial_state_sha256'])==64
                limit=plan['max_steps'][job['suite']]
                assert 0<r['steps']<=limit and (m['success'] or r['steps']==limit)
            except (ValueError,KeyError,TypeError,AssertionError):
                errors.append(dict(r,failure_reason='invalid_or_duplicate_native_commit',quarantine=True))
                continue
            r['metrics']=m
            rows[i]=r
    finally:con.close()
    return plan,db,items,rows,errors

def status(root):
    root=Path(root).resolve()
    plan,db,items,rows,errors=native(root)
    left=len(plan['queue'])-len(rows)
    now=time.time()
    attempts=sorted(root.glob('attempt-*'))
    if attempts and (attempts[-1]/'exit.json').exists():now=read(attempts[-1]/'exit.json')['end']
    elapsed=max(0.,now-plan['start'])
    return dict(name=plan['name'],eval_id=plan['eval_id'],valid=len(rows),wall_s=elapsed,
        episodes_h=3600*len(rows)/elapsed if elapsed else 0.,eta_s=left*elapsed/len(rows) if rows else None,success=sum(r['metrics']['success'] for r in rows.values()),
        planned=len(plan['queue']),missing=len(plan['queue'])-len(rows),errors=len(errors),
        done=sum(r['done'] for r in items),attempts=len(list(root.glob('attempt-*'))))

def recover(root):
    """Caller already holds a lock inherited by all workers. No live duplicate can claim."""
    root=Path(root).resolve()
    plan,db,items,rows,errors=native(root)
    if any(r.get('quarantine') for r in errors):
        raise RuntimeError('Ambiguous raw commits. Export quarantined rows before manual review.')
    if not items:return True
    if len(rows)==len(items) and all(x['done'] for x in items):return False
    from vla_eval.recording import RecordingStore
    backup=root/('backup-'+str(time.time_ns()))
    backup.mkdir()
    src=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
    snapshot=sqlite3.connect(backup/db.name)
    src.backup(snapshot)
    snapshot.close();src.close()
    store=RecordingStore(db)
    try:
        for item in items:
            if item['item'] in rows and not item['done']:store.finish(item['eval_id'],item['item'])
        store.release([(item['eval_id'],item['item']) for item in items if item['item'] not in rows])
    finally:store.close()
    return len(rows)!=len(items)

def stats(vals):
    import numpy as np
    if not vals:return {}
    return dict(p50=float(np.percentile(vals,50)),p95=float(np.percentile(vals,95)),mean=float(np.mean(vals)),sum=float(sum(vals)))

def export(root):
    # Serialize immutable exports independently from the simulator lock.
    with (root/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _export(root)

def _export(root):
    import numpy as np
    from vla_eval.results.export import export_db
    root=root.resolve()
    import tempfile
    plan=read(root/'plan.json')
    db=root/('recording-'+plan['eval_id']+'.sqlite')
    stamp=str(time.time_ns())
    out=root/'exports'/stamp
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='bench-snapshot-') as tmp:
        snapshot=Path(tmp)/db.name
        if db.exists():
            source=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=60)
            target=sqlite3.connect(snapshot)
            try:source.backup(target)
            finally:source.close();target.close()
        plan,db,items,rows,errors=native(root,snapshot if snapshot.exists() else None)
        if items:
            body,=export_db(snapshot,out)
            if body.get('harness_version')!=plan['harness']:raise RuntimeError('Changed harness')
    attempts=sorted(root.glob('attempt-*'))
    latest=attempts[-1] if attempts else None
    if latest and (latest/'exit.json').exists():end=read(latest/'exit.json')['end']
    elif latest:end=max([p.stat().st_mtime for p in (root/'traces').glob('*.jsonl')]+[db.stat().st_mtime if db.exists() else plan['start']])
    else:end=plan['start']
    # Include wall time spent on interrupted runs and startup. No extrapolated completed rows.
    wall=max(0.,end-plan['start'])
    hashes={}
    noise=None
    assert (plan['H'],plan['E'],plan['N'])==(32,10,2)
    E=plan['E']
    validated=[]
    allplans=[]; allsteps=[]
    load_rows=[read(p/'loaded.json') for p in attempts if (p/'loaded.json').exists()]
    exit_rows=[read(p/'exit.json') for p in attempts if (p/'exit.json').exists()]
    devices=[read(p/'device.json') for p in attempts if (p/'device.json').exists()]
    memory=load_rows+exit_rows
    (root/'tasks').mkdir(exist_ok=True)
    for i,row in sorted(rows.items()):
        try:
            job=plan['queue'][i]
            m=row['metrics']
            ident=(job['suite'],job['task'],job['init'])
            sha=m['initial_state_sha256']
            if 'reset_hashes' in m:
                assert m['reset_mode']==plan['reset'] and m['reset_hashes'][str(job['init'])]==sha
            assert hashes.setdefault(ident,sha)==sha,'Paired initial-state hash mismatch'
            eid=row['eid']
            step_file=root/'traces'/(eid+'.steps.jsonl')
            plan_file=root/'traces'/(eid+'.plans.jsonl')
            steps=lines(step_file);telemetry=lines(plan_file)
            native_steps=lines(out/row['jsonl_path'])
            assert len(steps)==row['steps']==len(native_steps)
            assert [p['physical_step'] for p in telemetry]==list(range(0,len(steps),E))
            assert telemetry[0]['contact_delta']==0
            if noise is None:noise=telemetry[0]['noise_sha256']
            assert {p['noise_sha256'] for p in telemetry}=={noise}
            assert len(noise)==64
            executed=np.asarray([s['action'] for s in steps],dtype='<f4')
            assert hashlib.sha256(executed.tobytes()).hexdigest()==m['action_sha256']
            for k,(a,b) in enumerate(zip(steps,native_steps)):
                assert a['initial']==sha and a['i']==k==b['step']
                assert a['action']==b['action']==telemetry[k//E]['commands'][k%E]
                assert a['state']==b['state'] and a['done']==b['done']==(k+1==len(steps) and m['success'])
            for p in telemetry:
                assert p['eid']==eid and p['name']==job['name'] and p['policy']==job['policy']
                assert p['batch']==p['inference_batch']<=plan['batch']
                assert len(p['action_gears'])==2 and len(p['video_slots'])==p['video_depth']
                assert all(set(x['slots']).issubset(p['video_slots']) for x in p['routes'])
                assert p['video_depth'] in (12,30) and len(p['routes'])==plan['N']
                assert sum(len(r['slots']) for r in p['routes'])==p['total_action_blocks']
                assert len(p['commands'])==len(p['denormalized'])==plan['H']
                assert p['sid']==row['sid'] and 0<=p['batch_index']<p['batch']
                if job['policy']=='Rand':assert 0<=p['rand_draw']<1
                else:assert p['rand_draw'] is None
                k=p['physical_step']
                if k:
                    assert p['states']==steps[k-1]['state']
                    contact=np.linalg.norm(np.subtract(steps[k-1]['state'][-2:],steps[k-2]['state'][-2:]))
                    assert abs(p['contact_delta']-contact)<1e-8
                raw=np.array(p['denormalized'],dtype=np.float32)
                assert raw.shape==(32,7) and np.isfinite(raw).all()
                raw[:,-1]=np.sign(1.-2.*raw[:,-1])
                assert raw.tolist()==p['commands']
                s=steps[p['physical_step']]
                assert s['start']<=p['start']<=p['end']<=s['recv']
                p['roundtrip_ms']=s['wait_ms']
                p['transport_residual_ms']=p['roundtrip_ms']-p['server_ms']-p['queue_ms']
                assert p['transport_residual_ms']>=0
            task_json=root/'tasks'/(job['name']+'.json')
            episode=dict(**job,eval_id=plan['eval_id'],eid=eid,sid=row['sid'],steps=len(steps),success=m['success'],
                initial_state_sha256=sha,action_sha256=m['action_sha256'],step_file=str(step_file),plan_file=str(plan_file),
                task_json=str(task_json),wait_s=sum(p['roundtrip_ms'] for p in telemetry)/1000,
                video_hist=dict(Counter(str(p['video_depth']) for p in telemetry)),
                gear_hist=dict(Counter(str(g) for p in telemetry for g in p['action_gears'])),
                action_blocks=sum(p['total_action_blocks'] for p in telemetry),plans=len(telemetry),
                elapsed_sec=row['elapsed_sec'],db=str(db),reset_ms=m.get('reset_ms'),
                first_image=telemetry[0]['image'],first_states=telemetry[0]['states'],
                reset_mode=plan['reset'],gpu_id=plan.get('gpu_id'),noise_sha256=noise)
            save(task_json,dict(episode,**{k:v for k,v in m.items() if k not in episode},seed=42,settling=30,H=32,E=10,N=2))
            validated.append(episode);allplans+=telemetry;allsteps+=steps
        except (AssertionError,KeyError,IndexError,TypeError,ValueError,FileNotFoundError) as error:
            import traceback
            errors.append(dict(row,quarantine=True,failure_reason='artifact_check:'+
                               traceback.format_exc().splitlines()[-2].strip()))
    valid_names={v['name'] for v in validated}
    valid=len(validated)
    batches={}
    for p in allplans:
        assert batches.setdefault(p['start'],p['batch'])==p['batch']
    request_timing={k:stats([x[k] for x in allplans]) for k in
        ('roundtrip_ms','total_ms','router_ms','queue_ms','transport_residual_ms','server_ms','vae_ms','video_prefill_ms','action_denoise_ms')}
    active=(max(s['end'] for s in allsteps)-min(s['start'] for s in allsteps))/1e9 if allsteps else 0
    # Attempts that never produced a model output still appear in the native failure records.
    attempted={r['eid']:r['task_name'] for r in [*rows.values(),*errors]}
    all_observed={}
    for p in (root/'traces').glob('*.plans.jsonl'):
        with p.open() as fd:
            for line in fd:
                if not line.endswith('\n'):continue
                req=json.loads(line)
                attempted[req['eid']]=req['name']
                all_observed[req['start']]=req['batch']
                memory.append({k:req[k] for k in ('peak_gpu_MiB','peak_reserved_MiB') if k in req})
    by_policy={}
    for policy in sorted(set(j['policy'] for j in plan['jobs'])):
        episodes=[r for r in validated if r['policy']==policy]
        selected=[p for p in allplans if p['policy']==policy]
        by_policy[policy]=dict(valid=len(episodes),success=sum(int(e['success']) for e in episodes),
            planned=sum(j['policy']==policy for j in plan['jobs']),requests=len(selected),
            model_ms=stats([p['total_ms'] for p in selected]),wait_s=stats([e['wait_s'] for e in episodes]))
    def peak(k):
        return max((row[k] for row in memory if k in row),default=None)
    summary=dict(name=plan['name'],eval_id=plan['eval_id'],planned=len(plan['queue']),valid=valid,
        success=sum(int(x['success']) for x in validated),missing=len(plan['queue'])-valid,errors=len(errors),
        retries=len(attempted)-len(set(attempted.values())),by_policy=by_policy,
        observed_calls=len(all_observed),observed_requests=sum(all_observed.values()),
        observed_distribution=dict(Counter(str(s) for s in all_observed.values())),
        observed_avg_batch=sum(all_observed.values())/len(all_observed) if all_observed else 0,
        quarantined=sum(bool(r.get('quarantine')) for r in errors),
        restarts=max(0,len(attempts)-1),wall_s=wall,episodes_h=valid*3600/wall if wall else 0.,
        start=plan['start'],end=end,active_s=active,active_episodes_h=valid*3600/active if active else 0.,
        env_steps=len(allsteps),steps_s=len(allsteps)/wall if wall else 0.,requests=len(allplans),
        calls=len(batches),avg_batch=sum(batches.values())/len(batches) if batches else 0,
        distribution=dict(Counter(str(size) for size in batches.values())),timing=request_timing,
        shards=plan['shards'],batch=plan['batch'],wait_ms=plan['wait_ms'],threads=plan['threads'],
        version=plan['harness'],gpu_count=1,gpu_model=devices[-1]['gpu_model'] if devices else None,
        gpu_id=plan.get('gpu_id'),egl_id=plan.get('egl_id'),H=32,E=10,N=2,precision='BF16',
        peak_gpu_MiB=peak('peak_gpu_MiB'),peak_reserved_MiB=peak('peak_reserved_MiB'),
        peak_scope='CUDA allocator, resident PyTorch process only. Excludes EGL workers and non-Torch allocations.',
        source=str(db),export_dir=str(out),order=plan.get('order'),reset_mode=plan['reset'],
        eta_s=(len(plan['jobs'])-valid)*wall/valid if valid else None,
        pending=[j['name'] for i,j in enumerate(plan['queue']) if j['name'] not in valid_names],
        done=sum(x['done'] for x in items),framework_errors=[{'name':r['task_name'],'reason':r['failure_reason'],'eid':r['eid']} for r in errors])
    save(out/'summary.json',summary)
    (out/'episodes.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in validated))
    for key in ('episodes.jsonl','summary.json'):
        tmp=root/(key+'.'+stamp)
        tmp.symlink_to((out/key).relative_to(root))
        tmp.replace(root/key)
    return summary

