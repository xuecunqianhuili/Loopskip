from host24 import *
import episode24 as ep,qualify24,statistics,traceback
from collections import Counter,deque
from datetime import datetime,timezone,timedelta
def local(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def claims(a):
    for i in a['indices']:yield a['route'],a['cell'],i
def load_state():
    jobs=get('state/jobs.json')
    check(all(j['signature']==ident() for j in jobs.values()),'other signature')
    cap.restore()
    return jobs
def reconcile(jobs):
    for path in Path('state/dispatch').glob('*.json'):
        try:a=read(path)
        except FileNotFoundError:continue
        if a['token'] in jobs:continue
        child=get('state/child/'+a['attempt']+'.json')
        if child and alive(child):continue
        ep.restore(a['attempt'])
        log('logs/recovery.jsonl',event='dead worker',job=a)
        path.rename(where('state/interrupted/'+path.name))
    quarantined=set()
    for path in Path('state/issues').glob('*.json'):
        issue=read(path); a=issue['job']
        if Path('state/resolved/'+path.name).exists():continue
        if not issue['infrastructure']:
            quarantined.add((a['route'],a['cell']))
            continue
        if (Path('state/dispatch')/path.name).exists():continue
        ep.restore(a['attempt'])
        put('state/resolved/'+path.name,dict(ts=now(),reason='infrastructure only, terminals checked',original=sha(path)),True)
        log('logs/recovery.jsonl',event='infrastructure recovery',job=a)
    return quarantined
def next_batch(busy,done,quarantined):
    for offset in (0,25):
        for r in 'SFD':
            for c in range(24):
                if (r,c) in quarantined:continue
                stop=25 if (c>=12 or offset) and offset==0 else 50
                if offset and c<12:continue
                chosen=[]
                for i in range(offset,stop):
                    k=r,c,i
                    if k in busy or k in done:
                        if chosen:break
                    else:chosen.append(i)
                if chosen:return r,c,chosen
def retire(jobs):
    for k,j in jobs.items():
        if j['kind']=='model':Path('state/drain-'+k).touch()
    if any(j['kind']=='model' for j in jobs.values()):return
    for t in text24.live():
        j=jobs.get(t['token'])
        if j and j['pid']==t['pid'] and j['birth']==t['birth'] and alive(j):
            (Path(t['socket']).parent/('stop_text.'+t['instance'])).touch()
def scan(done,requests):
    for p in Path('results/rows').glob('*/*.json'):
        k=(p.parent.name,*map(int,p.stem.split('-')))
        if k in done:continue
        d=signed(p)
        check(d['id']==p.stem and d['route']==k[0] and d['split']=='official','foreign key')
        tr=signed(ep.s.tracefile(d['sim_trace']))
        check(ep.validate(d,tr)==d['first_positive'],'validation')
        done[k]=d['finished']
        requests.extend((m['queue_s'],m['prepare_text_s'],m['service_s'],m['remote_text']['encode_s']) for m in d['plans'])
def monitor(jobs,a,ready,done,req,idle,quarantine):
    import progress24
    return progress24.report(jobs,a,ready,done,req,idle,quarantine)
def loop():
    jobs=load_state()
    done={}; req=deque(maxlen=3600)
    lastgrow=0; lasttry={}
    while True:
        if Path('state/reload-'+str(os.getpid())).exists():
            log('logs/recovery.jsonl',event='controlled handover',pid=os.getpid())
            return
        cards=sync(jobs)
        quarantine=reconcile(jobs)
        scan(done,req)
        active_now=active(jobs)
        models=[k for k,j in jobs.items() if j['kind']=='model']
        ready=[k for k in models if Path('state/'+k+'.ready').exists() and not Path('state/drain-'+k).exists()]
        live=text24.live()
        idle=cap.idle()
        ts=time.time()
        qualified=qualify24.qualify()
        if len(done)==3600:
            if not active_now:retire(jobs)
            if not jobs and len(cards)==8:
                put('checks/dispatch_closed.json',dict(signature=ident(),ts=ts,cards=cards,active=0,jobs=jobs))
                monitor(jobs,[],[],done,req,idle,quarantine)
                return
        elif not Path('state/STOP').exists():
            room=sorted([i for i in cards if i!=2 and render24.passed(DEV[i])],key=lambda i:-cards[i]['headroom'])
            if not live and not any(j['kind']=='text' for j in jobs.values()):
                for i in [2]+room:
                    if i in cards and cards[i]['headroom']>14600 and ts-lasttry.get(('text',i),0)>90:
                        if start(jobs,'text',i,14600):lasttry['text',i]=ts;break
            if live:
                lanes=Counter(a['token'] for a in active_now)
                if not qualified and ready and not active_now and not quarantine:
                    dispatch(jobs,ready[0],'P',0,[0],jobs[ready[0]]['device'])
                if qualified and ready:
                    busy={key for a in active_now for key in claims(a)}
                    wave=min(4,max(0,int(idle/1.25)))
                    if done and ts-lastgrow>=12 and not get('STATUS.json').get('decline') and len(active_now)<len(ready)*4:wave=max(1,wave)
                    if not done:wave=min(wave,max(0,len(ready)-len(active_now)))
                    if not active_now:wave=max(wave,1)
                    elif done and ts-lastgrow>=28 and not get('STATUS.json').get('decline'):wave=max(1,wave)
                    if get('STATUS.json').get('decline') and idle<2:wave=0
                    waiting=get('STATUS.json').get('queue_ms') or {}
                    if waiting.get('model',0)>500 or waiting.get('text',0)>400:wave=min(wave,1)
                    prev=get('STATUS.json')
                    if idle<1 and waiting.get('text',0)>450 and len(live)<2:wave=0
                    if done and len(active_now)<prev.get('peak',0) and not prev.get('decline'):
                        wave=max(wave,min(3,prev['peak']-len(active_now)))
                    if idle<1 and prev.get('recent_h',0)<.95*prev.get('previous_h',0) and len(active_now)>=prev.get('peak',0) and ts-lastgrow<180:wave=0
                    if not active_now:wave=max(1,wave)
                    for _ in range(wave):
                        task=next_batch(busy,done,quarantine)
                        if not task:break
                        k=min(ready,key=lambda k:lanes[k])
                        if not done and lanes[k]:break
                        r,c,ids=task
                        need=price(dict(cell=c))
                        candidates=sorted(room,key=lambda i:-cards[i]['headroom'])
                        i=next((i for i in candidates if cards[i]['headroom']>=need and dispatch(jobs,k,r,c,ids,i)),None)
                        if i is None:break
                        cards[i]['headroom']-=need
                        lanes[k]+=1;busy.update((r,c,x) for x in ids)
                        if not Path('state/formal.json').exists():put('state/formal.json',dict(started=ts,signature=ident()),True)
                        lastgrow=ts
                    if done and len(live)==1 and waiting.get('text',0)>55 and waiting.get('text',0)>2*waiting.get('encode',0) and sum(j['kind']=='text' for j in jobs.values())==1:
                        need=max(12500,max([max(j['device_peaks'].values(),default=0) for j in jobs.values() if j['kind']=='text'])+1000)
                        for i in sorted(cards,key=lambda i:(i==live[0]['idx'],-cards[i]['headroom'])):
                            if cards[i]['headroom']>=need and ts-lasttry.get(('text',i),0)>120 and start(jobs,'text',i,need):
                                lasttry['text',i]=ts
                                break
                if not models or (len(ready)==len(models) and (sum(lanes.values())>=3*len(ready) or not qualified)):
                    for i in room:
                        if any(jobs[k]['device']==i for k in models) or ts-lasttry.get(('model',i),0)<120:continue
                        if cards[i]['headroom']>8200 and start(jobs,'model',i,6500):lasttry['model',i]=ts;break
        monitor(jobs,active(jobs),ready,done,req,idle,quarantine)
        time.sleep(4 if not done or len(active_now)<10 else 8)
if __name__=='__main__':
    for _ in range(25):
        with lock('control') as ok:
            if ok:
                put('state/controller.json',dict(pid=os.getpid(),birth=birth(os.getpid()),signature=ident(),started=now()))
                loop()
                break
        time.sleep(1)
    else:raise SystemExit('control lock already held')
