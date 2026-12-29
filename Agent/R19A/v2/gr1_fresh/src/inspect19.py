"""Add a compact 20-minute audit to the existing dispatch cycle. No independent scheduler."""
from base19 import *
from sharing19 import peer_headroom
from pressure19 import required
from jobs19 import CONTROL
from progress19 import G,T
def recent(d,t,window):
    a=[]
    for c in CASES:
        for k,r in maybe(A/'results'/d/c/'wall_index.json').items():
            if r['finished_s']>=t-window:a.append((c,k,r))
    check(len(a)==len(set((c,k) for c,k,_ in a)),'duplicate audit keys')
    steps=sum(x['steps'] for _,_,x in a)
    calls=sum(x['queries'] for _,_,x in a)
    return dict(steps=steps,queries=calls,steps_s=steps/window,queries_s=calls/window,
                queue_s=sum(x['queue_s'] for _,_,x in a),commits=len(a),unique_tasks=len(set(r['task'] for _,_,r in a)),episodes_h=len(a)*3600/window,
        interval_s=window,per_path={c:sum(k==c for k,_,x in a) for c in CASES},
        setup_s=sum(x['setup_s'] for _,_,x in a),planning_s=sum(x['planning_s'] for _,_,x in a),
        simulation_s=sum(x['simulation_wait_s'] for _,_,x in a))
def inspect_now(st,t):
    root=CONTROL/'inspections'
    prior=maybe(CONTROL/'latest_inspection.json')
    first=not prior
    closing=st.get('remaining')==0 and prior.get('remaining')!=0
    if not first and not closing and prior.get('only_gr1') and t-prior['unix']<1170:return
    interval=t-prior['unix'] if prior else 1200
    measurements={}
    for d in (G,):
        r=st['resources'][d]
        measurements[d]=dict(since_previous=recent(d,t,interval),last_20m=recent(d,t,1200),last_hour=recent(d,t,3600),
                             closure_services=r['active_services'],environments=r['active_environments'],remaining=r['remaining'],
                             paired=r['paired_BS2'],two_hour_rate=r['episodes_h'],eta_s=r['eta_s'])
    screens=st['paused']['robotwin']['signed']
    gpus=[]
    for dev in st['devices']:
        uid=dev['uuid'];actors=[x for x in st['jobs'] if x['device']['uuid']==uid]
        try:extra=peer_headroom(dev);issue=None
        except ValueError as exc:extra=None;issue=str(exc)
        a=[]
        for rec in actors:
            j=rec['job']
            a.append(dict(stage=j['stage'],domain=j['domain'],worker=rec.get('worker_pid'),resident=bool(j.get('resident')),
                   reserved=required(j,dev),commits=rec.get('observed_commits'),peak=rec.get('peak_mib'),min_free=rec.get('min_free_mib'),
                   ranges=[(x.get('case'),x.get('cell'),x.get('start'),x.get('stop')) for x in j.get('items',[j])]))
        gpus.append(dict(watts=dev.get('watts'),used_mib=dev['used_mib'],B_roles=st['peer_jobs'].get(str(dev['id']),[]),
                    external_mib=sum(int(x['memory'].split()[0]) for x in dev['jobs'] if x['owner']=='external'),
                    envs=sum(len(x['ranges']) for x in a if x['stage']=='score'),id=dev['id'],uuid=uid,free_mib=dev['free_mib'],util=dev['util'],A=a,B_extra_mib=extra,issue=issue,
                    B_pids=sorted({p['pid'] for p in dev['jobs'] if p['owner']=='R19B'}),low_memory=dev['free_mib']<2100))
    issues=[p.name for p in (CONTROL/'incidents').glob('*.json') if p.stat().st_mtime>=t-interval]
    w=measurements[G]['last_20m']
    old=prior.get('measurements',{}).get(G,{}).get('last_20m',{}).get('episodes_h')
    next_check=(dt.datetime.fromisoformat(st['heartbeat'])+dt.timedelta(minutes=20)).isoformat()
    breakdown=dict(planning=max(0,w['planning_s']-w['queue_s']),queue=w['queue_s'],simulation_and_IPC=w['simulation_s'],setup=w['setup_s'])
    pose_script=PARENT/'robocasa_gr1/stability/fresh_pose19.py'
    posecheck=subprocess.run([os.sys.executable,'-B',str(pose_script),'--publish'],text=True,capture_output=True,timeout=110)
    if posecheck.returncode:
        log(A/'logs/posecheck.log',dict(time=now(),problem=(posecheck.stdout+posecheck.stderr)[-900:]))
    from window19 import save
    window=save(st,t) if (CONTROL/'RELEASE.json').exists() else {}
    payload=dict(poses=posecheck.stdout[-800:],window=window,unix=t,only_gr1=True,next_inspection=next_check,progress=st['progress'][G],
      bottleneck=max(breakdown,key=breakdown.get) if w['commits'] else 'startup or stalled',measured_seconds=breakdown,
      change_episodes_per_hour=None if old is None else w['episodes_h']-old,changes=maybe(CONTROL/'optimizations.json'),
      eta_s=st['eta_s'][G],heartbeat=st['heartbeat'],controller=st['pid'],devices=gpus,measurements=measurements,screened=screens,
      screened_delta=screens-prior['screened'] if prior else None,stalled=st['stalled_domains'],blockers=st['blockers'],new_incidents=issues,
      latency=st['latency'],gpu_hours=st['gpu_hours'],remaining=st['remaining'])
    write(root/(str(int(t))+'.json'),dict(data=payload,sha256=sig(payload)),seal=True)
    write(CONTROL/'latest_inspection.json',payload)
    write(PARENT/'control/latest_inspection.json',payload)
