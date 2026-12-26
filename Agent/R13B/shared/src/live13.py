from common13 import *
def snapshot():
    try:g=cuda_query()
    except Exception as exc:g=[str(exc)]
    live=maybe(OUT.parent/'R14C/STATUS.json',{})
    now=stamp()
    root=dict(beijing=now,task='R13B',gpu=g,free_GiB=shutil.disk_usage(OUT).free>>30,domains={},r14c={k:live.get(k) for k in ['beijing','deadline','controller','owners','remaining']})
    for b in DOMAINS:
        d=OUT/b
        with locked(d/'run/event.lock'):
            x=maybe(d/'run/stage.json',dict(stage='DATA_PREP'))
            if not x.get('stage'):x['stage']='DATA_PREP'
            rec=maybe(d/'plans/schedule.json',{})
            info=maybe(d/'run/progress.json',{})
            if info and x['stage']=='TRAINING':x['global_step']=info.get('step',0)
            x.update(benchmark=b,beijing=now,started_bjt='2026-12-24T20:08:00+08:00',elapsed_s=int(time.time()-1798114080),step_goal=10850,
                 gpu=g,free_GiB=root['free_GiB'],r14c=root['r14c'],schedule={k:rec[k] for k in ('positions','windows','valid_windows','future','covered_episodes','repeat_fraction','epochs','rms','E','H','D','revision') if k in rec},progress=info)
            x['processes']={}
            for file in (d/'run').glob('*.pid'):
                pid=file.read_text().strip()
                try:
                    if str(d) in os.readlink(f'/proc/{pid}/cwd'):x['processes'][file.stem]=int(pid)
                except OSError: pass
            for k in ['decode','download','text','rms','job','eval','capacity','framecache','validation','gate_frames','sidejob','waiting','ahead','ahead_job']:
                x[k]=maybe(d/f'run/{k}.json')
            q=x.get('download') or {}
            if q and q.get('bytes'):
                throughput=q['bytes']/max(1.,q['ts']-1798114209)
                x['download_eta_s']=max(0,(q['total']-q['bytes'])/throughput)
                x['download_average_MBps']=throughput*1e-6
            for field in ['validation','download','framecache','job','ahead_job','sidejob']:
                pid=(x.get(field) or {}).get('pid')
                if not pid:continue
                try:
                    if str(d) in os.readlink(f'/proc/{pid}/cwd'):x['processes'][field]=int(pid)
                except OSError:pass
            x['gpu_eligible']=[p['id'] for p in g if isinstance(p,dict) and not p['r14c'] and p['free_mib']>=5400]
            x['waiting_for']=None
            if x['stage']=='DATA_PREP':
                if not x['gpu_eligible'] and (not x['job'] or 'rc' in x['job']):x['waiting_for']='GPU headroom outside active R14C assignment; resource check every 90 seconds'
                elif not (d/'checks/g0_data.json').exists():x['waiting_for']='demonstration verification'
                elif not x['text'] or x['text']['written']<x['text']['gate']:x['waiting_for']='T5 shards for gate batches'
                elif not (d/'checks/scale.json').exists():x['waiting_for']='fixed VAE RMS'
                elif not (d/'checks/gate_inputs.json').exists():x['waiting_for']='scheduled gate inputs'
            x['timing']={'training_eta_s':info.get('eta_s'),'samples_s':info.get('samples_s'),'eval_eta_s':(x.get('eval') or {}).get('eta_s')}
            if x['job'] and x['job'].get('kind')=='train':x['timing']['elapsed_before_job_s']=datetime.datetime.fromisoformat(x['job']['start']).timestamp()-1798114080
            x['checks']={k:(d/'checks'/k).exists() for k in ['inspect.ok','g0_data.json','G0.json','G1.json','G2.json','G3.json','G4.json','calibration.json','merge.json','eval_gate.json']}
            x['global_step']=int(info.get('step',0))
            if info and x['stage']=='TRAINING':x.update(step=x['global_step'],training=info)
            x['account']=maybe(d/'review/account.json')
            write(d/'STATUS.json',x)
            root['domains'][b]={k:v for k,v in x.items() if k not in ('gpu','r14c')}
    root['stage']={k:v['stage'] for k,v in root['domains'].items()}
    write(OUT/'STATUS.json',root)
    with (OUT/'shared/logs/status.jsonl').open('a') as f:print(canonical(root),file=f)
    if not (OUT/'shared/run/account.json').exists() or time.time()-(OUT/'shared/run/account.json').stat().st_mtime>900 or set(root['stage'].values())=={'DONE'}:
        try:
            from account13 import account
            for b in DOMAINS:account(OUT/b)
            write(OUT/'shared/run/account.json',dict(time=stamp()))
        except Exception:
            import traceback
            traceback.print_exc()
    from return13 import report
    report()
    return root
if __name__=='__main__':
    if 'once' in sys.argv:snapshot()
    else:
        with locked(OUT/'shared/run/status.lock',False):
            (OUT/'shared/run/status.pid').write_text(str(os.getpid()))
            last=0; prev=None
            while True:
                try:
                    state=[(OUT/b/'run/stage.json').stat().st_mtime_ns if (OUT/b/'run/stage.json').exists() else 0 for b in DOMAINS]
                    if time.time()-last>=90 or state!=prev:
                        data=snapshot();last=time.time();prev=state
                        if set(data['stage'].values())=={'DONE'}:break
                except Exception:
                    import traceback
                    traceback.print_exc()
                time.sleep(5)
