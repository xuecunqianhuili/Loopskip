"""Continuous assignment of whole contiguous native reset ranges, exclusive per stage/cell/split/anchor."""
from common20 import *
import collections,importlib
Q=D/'state/dispatch'
Q.mkdir(exist_ok=True)
def jobkey(j):return (j['stage'],j['cell'],j['split'],j['j'])
def stamp(k):return D/'state'/('drain-'+k)
def exists(s):return (D/s).exists()
def take(c,sim,stages,busy):
    pending=[]
    for stage in stages:
        for item in sim.jobs(stage):
            if jobkey(item) not in busy:
                if stage in ('123','u') and item['split']!='official':
                    # Preserve reset locality. Only dispatch completed mother streams or their final tails.
                    rows=sim.roots(item['cell'],item['split'])
                    if not sim.out(rows[-1],'mother').is_file():continue
                    if stage=='123' and any(not sim.out(r,'u',item['j']).exists() for r in rows):continue
                pending.append(item)
    def priority(j):
        # Exercise a cold restart at a non-zero reset index early, without reading any outcomes.
        early=(j['stage']=='mother' and any('null_j' in r for r in sim.roots(j['cell'],j['split'])[1:3]))
        return j['stage']!='null',not early,j['stage']!='mother',j['stage']=='123',-(j['stop']-j['start']),j['start'],j['cell']
    pending.sort(key=priority)
    return pending
def setup(c,live):
    import sim20 as s
    if getattr(c,'simhash',None)!=sha('src/sim20.py'):importlib.reload(s);c.simhash=sha('src/sim20.py')
    prog=s.progress()
    active={}
    for f in Q.glob('*.json'):
        try:r=read(f)
        except FileNotFoundError:continue
        if c.jobs.get(r['token'],{}).get('pid')!=r['pid']:f.unlink(missing_ok=True)
        else:active[jobkey(r['job'])]=r
    n=collections.Counter(x['token'] for x in active.values())
    eligible=[i for i in c.order if DEV[i] in s.protocol()['approved_devices']]
    if exists('state/probe1.reserved'):eligible=[i for i in eligible if i!=1]
    if not exists('plans/sim_roots/000.json'):return prog
    if getattr(c,'sim_bridge_digest',None)!=sha('src/simbridge20.py'):
        c.bad.pop('engineering',None)
        c.sim_bridge_digest=sha('src/simbridge20.py')
    if live and not exists('checks/sim_engineering-000.json') and 'engineering' not in c.jobs:
        for i in eligible:
            if c.spawn('engineering',['fleet20',i,'engineering'],i,8500):break
    if not exists('checks/engineering_ref.json'):return prog
    formal=exists('checks/fit.json')
    mode='formal' if formal else 'train'
    ready=exists('checks/seal.json')
    stages=[]
    if formal and ready and prog['formal']<1200:stages=['formal']
    if not formal:
        if exists('checks/sim_engineering-000.json'):stages+=['null']
        if prog['mother']<1536:stages.append('mother')
        if exists('checks/gate.json') and exists('checks/sim_engineering-000.json'):stages+=['u','123']
    if prog['u']==4608 and prog['123']+prog['reuse123']==1152 and not exists('checks/packed.json'):
        c.spawn('pack',['bundle20','pack'])
    if prog['u']==4608 and prog['123']+prog['reuse123']==1152 and not exists('checks/archives.json'):
        c.spawn('archives',['bundle20','archives'])
    if exists('checks/packed.json') and not formal:c.spawn('calibrate',['bundle20','calibrate'])
    if formal and not ready:
        if not exists('checks/router_audit.json'):c.spawn('router_audit',['bundle20','audit'])
        if exists('checks/archives.json') and exists('checks/router_audit.json') and len(list(Path('checks').glob('formal-*.json')))>=2:
            c.spawn('seal',['bundle20','seal'])
    if not live:return prog
    eligible=[i for i in eligible if not any(j['idx']==i and j['cmd'][0]=='bench20' for j in c.jobs.values())]
    jobs=take(c,s,stages,set(active))
    prog.update(lanes=len(active),dispatchable=len(jobs))
    if formal and not ready:jobs=[]
    session=lambda i:'env-'+str(i)
    # Account for EGL processes separately. Only reserve the part not already in NVML.
    seen=[int(x['memory'].split()[0]) for g in c.gs for x in g['jobs'] if x['ppid']==c.jobs.get(session(g['id']),{}).get('pid',-1)]
    c.egl_peak=max([getattr(c,'egl_peak',0),*seen])
    per_lane=max(2100,c.egl_peak+256)
    prog['egl_peak_mib']=c.egl_peak
    prog['lane_budget_mib']=per_lane
    for i in eligible:
        k=session(i);j=c.jobs.get(k)
        if j:
            if j['cmd'][2]!=mode:stamp(k).touch()
            g=c.gs[i]
            used=sum(int(x['memory'].split()[0]) for x in g['jobs'] if x['ppid']==j['pid'])
            budget=n[k]*per_lane
            # Formal lanes stay on the same task. Measure the aggregate high-water mark for
            # each unchanged set of resident children, keeping a full cold-start allowance
            # for an added lane. Never release the separate B and external reservations.
            if formal and ready and n[k]>1:
                if not hasattr(c,'formal_peak'):c.formal_peak={}
                identity=tuple(sorted(r['file'] for r in active.values() if r['token']==k))
                ts,pk,samples=c.formal_peak.get(identity,(time.time(),0,0))
                children=[x for x in g['jobs'] if x['ppid']==j['pid']]
                pk=max(pk,used);samples+=int(len(children)==n[k])
                c.formal_peak[identity]=ts,pk,samples
                if samples>=12 and time.time()-ts>=120:
                    # Hold one simultaneous global peak, and a conservative fraction of
                    # that peak for the others, or observed aggregate plus one GiB.
                    measured=max(pk+1024,per_lane+(n[k]-1)*round(.75*per_lane))
                    budget=min(budget,measured)
                prog.setdefault('formal_memory',{})[i]=dict(reserved=budget,peak=pk,samples=samples,active=n[k])
            c.avail[i]-=max(0,budget-used)
    cpu=__import__('psutil').cpu_percent()
    c.idle_history=getattr(c,'idle_history',collections.deque(maxlen=8))
    c.idle_history.append(100-cpu)
    prog['cpu_idle_pct']=round(sum(c.idle_history)/len(c.idle_history),2)
    # Measure completed root/suffix rate, independent of success and task identity.
    now_s=time.time()
    c.window=getattr(c,'window',collections.deque())
    w=c.window
    committed=sum(prog[k] for k in ('mother','u','null','123','formal'))
    w.append((now_s,committed,len(active)))
    while w and w[0][0]<now_s-640:w.popleft()
    before=[v for v in w if v[0]<=now_s-300]
    recent=[v for v in w if v[0]>now_s-300]
    def pace(a):
        if len(a)<2 or a[-1][0]-a[0][0]<150:return None
        return (a[-1][1]-a[0][1])*3600/(a[-1][0]-a[0][0])
    old_rate,new_rate=pace(before),pace(recent)
    prog['total_per_hour_5m']=new_rate
    drop=(old_rate and new_rate is not None and new_rate<old_rate*.9 and recent[-1][2]>=before[0][2])
    # Never evict a committed or in-flight outcome to improve throughput.
    # If the CPU is saturated, expand on observed gains or replace a vacant lane.
    refilling=any(a[2]>len(active) for a in recent)
    gain=bool(new_rate and (old_rate is None or new_rate>old_rate))
    grow=not drop and (prog['cpu_idle_pct']>=2 or gain or refilling)
    candidates=[]
    for i in eligible:
        k=session(i);j=c.jobs.get(k)
        if j is None:
            if (formal and not ready and not exists(f'checks/formal-{i}.json')) or jobs:
                if c.avail[i]>=8350:
                    stamp(k).unlink(missing_ok=True)
                    if c.spawn(k,['fleet20',i,mode],i,5800):c.avail[i]-=per_lane
            continue
        if stamp(k).exists() or get('state/'+k+'.ready').get('pid')!=j['pid']:continue
        if time.time()-get('state/issue-'+str(i)+'.json').get('stop',0)<90:continue
        if c.avail[i]>=per_lane:candidates.append(i)
    # Admit the next lane while input capacity, CPU, memory and rolling throughput allow.
    if not jobs:return prog
    if not hasattr(c,'ramp'):c.ramp=0
    # Restore recently demonstrated throughput after shard boundaries or dependency waits.
    # CPU load and device reservations take precedence over historical occupancy.
    lane_history=sorted(nn for _,_,nn in w)
    prior_lanes=lane_history[len(lane_history)*2//3] if lane_history else 0
    # Carry recently proven capacity through the calibration pause, only if CPU and GPU
    # resources are still free. Under sustained CPU load require a fresh local observation.
    if now_s>getattr(c,'replay_capacity_next',0):
        with open('logs/samples.jsonl','rb') as samples:
            samples.seek(max(0,samples.seek(0,2)-1500000))
            hist=[]
            for line in samples:
                try:rec=json.loads(line)
                except ValueError:continue
                snap=rec.get('sim',{})
                if rec['ts']>now_s-5400 and (snap.get('total_per_hour_5m') or 0)>0 and snap.get('lanes'):
                    hist.append(snap['lanes'])
            c.sustained=sorted(hist)[len(hist)//3] if hist else 0
            c.replay_capacity_next=now_s+60
    restore=(len(active)<prior_lanes and prog['cpu_idle_pct']>1.5) or (len(active)<c.sustained and prog['cpu_idle_pct']>4)
    recovering=restore and now_s>getattr(c,'refill',0)
    for i in sorted(candidates,key=lambda i:(n[session(i)],-c.avail[i])):
        k=session(i)
        if n[k] and not recovering and (time.time()<c.ramp or not grow):continue
        job=next((j for j in jobs if jobkey(j) not in active),None)
        if job is None:break
        f=Q/(k+'-'+sig(job)[:18]+'.json')
        rec=dict(file=str(f),token=k,job=job,pid=c.jobs[k]['pid'],time=time.time())
        put(f,rec,True);log('logs/dispatch.jsonl',rec)
        if n[k]:
            c.refill=now_s+15;recovering=False
            c.ramp=now_s+(75 if prog['cpu_idle_pct']>=2 else 150)
            log('logs/scale.jsonl',dict(ts=now_s,card=i,old_lanes=len(active),prior=old_rate,current=new_rate,headroom=c.avail[i],cpu_idle=prog['cpu_idle_pct']))
        n[k]+=1;active[jobkey(job)]=rec
        c.avail[i]-=per_lane
    return prog
