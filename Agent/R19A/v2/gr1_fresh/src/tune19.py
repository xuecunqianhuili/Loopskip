"""Rate and headroom based admission. Use only committed unique episodes for score throughput."""
from base19 import *
import math,statistics
from collections import Counter
import sharing19,admission19
G='robocasa_gr1'
CTRL=A/'control'
FILE=CTRL/'adaptive.json'
def host():
    cpu=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    psi=float(Path('/proc/pressure/cpu').read_text().split()[1].split('=')[1])
    return dict(ticks=sum(cpu),idle=cpu[3]+cpu[4],io=cpu[4],psi=psi,load=os.getloadavg()[0],
     n=len(os.sched_getaffinity(0)),ram_free_gb=int(next(x for x in Path('/proc/meminfo').read_text().splitlines()
        if x.startswith('MemAvailable')).split()[1])/2**20)
def textlog(meta,last,t):
    if not meta:return {}
    path=Path(meta['log'])
    if not path.is_file():return {}
    st=path.stat()
    state=last if last.get('file')==str(path) else {}
    with path.open('rb') as fh:
        fh.seek(state.get('bytes',0));blob=fh.read()
        n=blob.rfind(b'\n')+1
    lines=[line.split() for line in blob[:n].splitlines() if line.startswith(b'T5 ')]
    a=[int(q[4])/1e9 for q in lines]
    return dict(file=str(path),bytes=state.get('bytes',0)+n,time=t,count=len(a),s=sum(a),
        mean_ms=1000*sum(a)/len(a) if a else None,elapsed=t-state.get('time',meta['started']))
def indexes():
    return [dict(k=k,c=c,**x) for c in CASES for k,x in maybe(A/'results'/G/c/'wall_index.json').items()]
def rate(rows,begin,end):
    select=[x for x in rows if begin<x['finished_s']<=end]
    dt=max(.01,end-begin)
    return dict(commits=len(select),duration=dt,hourly=3600*len(select)/dt,
         controls_s=sum(x['steps'] for x in select)/dt,plans_s=sum(x['queries'] for x in select)/dt,
         devices={str(i):sum(x['gpu']==i for x in select) for i in range(8)})
def interval_rate(rows,left,right):
    streams={}
    for r in rows:
        if left<r['finished_s']<=right:
            streams.setdefault((r['pid'],r['c'],r['k'].split('-')[0]),[]).append(r['finished_s'])
    estimates=[(len(v)-1)*3600/(max(v)-min(v)) for v in streams.values() if len(v)>1 and max(v)>min(v)]
    return dict(hourly=sum(estimates),lanes=len(estimates),observed_intervals=sum(len(v)-1 for v in streams.values()))
def tune(gpus,live):
    t=time.time()
    state=maybe(FILE)
    fleet=[r for r in live if r['job']['stage']=='score']
    text=next((r for r in live if r['job']['stage']=='text' and not r['job'].get('endpoint')),None)
    aux=next((r for r in live if r['job']['stage']=='text' and r['job'].get('endpoint')),None)
    topology={str(r['worker_pid']):[r['device']['id'],len(r['job']['items'])] for r in fleet if r.get('worker_pid')}
    if t-state.get('time',0)<27 and state.get('topology')==topology:return state
    if state.get('topology')!=topology:state['since']=t
    cpu=host();prev=state.get('host',{})
    if prev:
        ticks=max(1,cpu['ticks']-prev['ticks'])
        cpu['busy']=1-(cpu['idle']-prev['idle'])/ticks
        cpu['io_pct']=100*(cpu['io']-prev['io'])/ticks
    resources={}
    for d in gpus:
        uid=d['uuid']
        try:
            extra=sharing19.peer_headroom(d)+admission19.pending_extra(d)
        except ValueError:extra=None
        own=[r for r in live if r['device']['uuid']==uid]
        reserved=sum(__import__('pairlease19').live_budget(r,d) for r in own)
        used=sum(int(x['memory'].split()[0]) for x in d['jobs'] if x['owner']=='R19A')
        external_reserve=__import__('external19').reserve(d)
        resources[str(d['id'])]=dict(uuid=uid,free_mib=d['free_mib'],A_mib=used,B_extra=extra,guarded=reserved,external_reserve=external_reserve,
         head=d['free_mib']-extra-max(0,reserved-used)-external_reserve if extra is not None else None,util=d['util'],memory_util=d.get('memory_util'),watts=d.get('watts'),
         lanes=sum(x[1] for x in topology.values() if x[0]==d['id']),workers=[int(k) for k,x in topology.items() if x[0]==d['id']])
    text_snapshot=textlog(text,state.get('text',{}),t)
    aux_snapshot=textlog(aux,state.get('aux_text',{}),t)
    a=state.get('samples',[])
    a=[s for s in a if s['time']>t-225]
    if text_snapshot:a.append({k:text_snapshot[k] for k in ('time','count','s','elapsed')})
    a=[v for v in a if v['elapsed']<=100]
    wall=sum(x['elapsed'] for x in a)
    busy=sum(x['s'] for x in a)/max(wall,.1)
    rows=indexes()
    stable=state.get('since',t)
    rt=rate(rows,max(t-1200,stable),t)
    b=maybe(AGENT/'R19B/v2/STATUS.json')
    bstats={k:b.get(k) for k in ('stage','heartbeat','samples_s_last_100','samples_s','steps_per_hour')}
    n=sum(it[1] for it in topology.values())
    skip=[]
    if wall>=90 and busy>=.94:skip.append('T5 serializer at capacity')
    if cpu.get('busy',0)>.955 and cpu['psi']>32:skip.append('CPU oversubscription')
    if cpu['ram_free_gb']<40:skip.append('host memory')
    if t-stable<150:skip.append('startup')
    if any(r.get('observed_commits',0)<len(r['job']['items']) for r in fleet):skip.append('unmeasured lane')
    w=rate(rows,t-1200,t)
    trial=state.get('addition')
    cooldown=state.get('cooldown',0)
    if trial:
        join=trial['time']
        trial['baseline_window']=rate(rows,join-360,join)
        trial['baseline_intervals']=interval_rate(rows,join-360,join)
        trial['measured_intervals']=interval_rate(rows,join+75,t)
        trial['active_window']=rate(rows,join+75,t)
    if trial and trial['pid'] in topology and t-trial['time']>600:
        # Exclude model load and allow whole waves on both sides of the change.
        current=rate(rows,trial['time']+100,t)
        trial.update(after=current)
        before=trial['baseline_intervals'];after=trial['measured_intervals']
        # Model assignments can outlive a shorter simulator lane. Compare the
        # actually submitting lanes and require coverage of the new cohort.
        added=topology[trial['pid']][1]
        covered=(before['lanes']>0 and before['lanes']+added==after['lanes']
                 and after['observed_intervals']>=after['lanes']*2 and
                 interval_rate([r for r in rows if str(r['pid'])==trial['pid']],trial['time']+75,t)['lanes']==added)
        if not covered:
            trial['decision']='insufficient comparable intervals'
        elif after['hourly']<.95*before['hourly'] and current['hourly']<trial['baseline_window']['hourly'] and current['commits']>=24:
            from dispatch19 import drain
            r=next(r for r in fleet if str(r.get('worker_pid'))==trial['pid'])
            drain(r,'throughput regression after expansion')
            trial['decision']='drain newest'
        elif after['hourly']<=1.03*before['hourly']:
            trial['decision']='plateau'
        else:trial['decision']='positive'
        if trial['decision']!='positive':cooldown=t+900
        log(A/'logs/adaptive_trials.jsonl',trial)
        trial=None
    if trial and trial['pid'] not in topology:trial=None
    if trial or t<cooldown:skip.append('measuring marginal throughput')
    if any(r['job'].get('increment') and str(r['worker_pid']) not in state.get('topology',{}) for r in fleet):
        r=max((r for r in fleet if r['job'].get('increment')),key=lambda r:r['started'])
        trial=dict(time=r['started'],pid=str(r['worker_pid']),before=r['job']['increment'],gpu=r['device']['id'])
        skip.append('measuring marginal throughput')
    doc=dict(time=t,heartbeat=now(),since=stable,stable_s=t-stable,topology=topology,host=cpu,devices=resources,n=n,
         samples=a,text=text_snapshot,aux_text=aux_snapshot,encoding_busy=busy,rate=rt,last20=w,peer=bstats,extra_hold=skip,addition=trial,cooldown=cooldown)
    log(A/'logs/adaptive.jsonl',doc)
    write(FILE,doc)
    return doc
