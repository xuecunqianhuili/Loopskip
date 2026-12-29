"""Only signal releases at a completed shard or a fully committed update. No GPU ownership here."""
from resource19 import *
from job19 import release
import numpy as np
def metric(d):
    return maybe(B/d/'run/progress.json',{})
def request(d,k,reason,**data):
    r=B/d/'run'
    path=r/('release' if k=='train' else k+'.release')
    if not path.exists():
        rec=dict(time=stamp(),domain=d,kind=k,reason=reason,step=metric(d).get('step',SWITCH),**data)
        if k=='train':
            rec.update(unix=time.time())
            write(r/'topology_request.json',rec)
        log(B/'logs/tuning.jsonl',rec)
        release(d,k,reason)
def buffer_level(active):
    d='robotwin';p=B/d;r=p/'run';t=maybe(r/'text.json',{})
    n=metric(d).get('step',SWITCH)
    arr=np.load(p/'plans/text_needed.npy',mmap_mode='r')
    written=t.get('written',0)
    ready=int(np.searchsorted(arr,written,side='right'))-n
    running=(d,'text') in active
    return dict(domain=d,written=written,required=int(arr[-1]),ready_batches=ready,active=running,
                urgent=written<int(arr[-1]) and ready<100,full=ready>=480)
def allocate(rows,active,free,requests,priority_list,issues):
    txt=buffer_level(active)
    d=txt['domain']
    singles=any(k=='train' and len(job['devices'])==1 for (_,k),job in active.items())
    starved=priority_list and not any(rows[i]['free_mib']>=floor_mib('ahead',(),max(priority_list)[1]) for i in free)
    if txt['full'] and txt['active'] and (starved or singles):
        request(d,'text','text buffer above 480 updates; prioritize training or visual encoding',**{'batch_buffer':txt['ready_batches']})
    if txt['urgent'] and not txt['active'] and not any(rows[i]['free_mib']>=5700 for i in free):
        for k in DOMAINS:
            if (k,'ahead') in active:
                request(k,'ahead','refill text cache below 100 updates',batch_buffer=txt['ready_batches']);break
    for dd in DOMAINS:
        if (dd,'ahead') not in active:continue
        j=active[dd,'ahead'];t=metric(dd)
        rt=maybe(B/dd/'run/ahead.json',{})
        if j.get('seconds',0)>900 and rt.get('pid')==j['pid'] and rt.get('count',0)>=30 and t.get('last_100_cached',0)<.30:
            request(dd,'ahead','ineffective prefetch',hit=t['last_100_cached'])
    if not txt['urgent'] and not txt['active']:
        requests[:]=[q for q in requests if q[2]!='text' or (not txt['full'] and not singles and not priority_list and any(rows[i]['free_mib']>=14500 for i in free))]
    if txt['urgent']:
        requests[:]=[(0 if k=='text' else 1,d,k) for _,d,k in requests]
    return txt
def fallback(d):
    r=B/d/'run'
    last=maybe(r/'train.last.json',{})
    want=maybe(r/'topology_request.json',{})
    default=metric(d).get('world',2)
    if last.get('rc'):
        if not (B/d/'checks'/('gate-'+last['job']+'.json')).exists():
            other=len(last.get('devices',[]))
            if other!=default:
                return default,other
        return default,0
    if last and want.get('unix',0)>last['since'] and time.time()-want['unix']<1200:
        return want.get('target',default),0
    return default,0
def width(d,count,other_waiting):
    prefer,failed=fallback(d)
    if other_waiting and count>=2:count-=1
    if count==0:return 1
    if prefer==1 or count==1:
        return 1 if failed!=1 else 2
    if prefer>=4 and count>=4 and failed!=4:return 4
    return 2 if failed!=2 else prefer
def plan_change(rows,active,free,requests,priority_list,txt,issues):
    """Plan one change at a time. Do not hold expansion cards across the save."""
    demand,uu=peer()
    pa=maybe(PEER/'v2/STATUS.json',{})
    sizes=pa.get('required_mib',{})
    a_min=min((v for v in sizes.values() if type(v) in (float,int)),default=12500) if isinstance(sizes,dict) else 12500
    own=[i['id'] for j in active.values() for i in j.get('devices',[])]
    a={g['id'] for g in rows if g['uuid'] in uu or any(z['owner']=='R19A' and 'C' in z['kind'] for z in g['processes'])}
    capable=[g['id'] for g in rows if idle(g,floor=a_min) and g['id'] not in own+list(a)]
    available=len(own)+len(a)+len(capable)
    quota=min(demand,(2 if available>=4 else 1))
    deficit=max(0,quota-len(a)-len(capable))
    ready=sum(1 for _,d,k in requests if k=='train' or (k=='text' and txt['urgent']))
    spares=sum(rows[i]['free_mib']>=10240 for i in free)
    # Prefer the highest numbered dispensable encoder when an A slot must be returned.
    candidates=[]
    for (d,k),job in active.items():
        if k not in ('ahead','text','train') or not job.get('devices'):continue
        ids=[v['id'] for v in job['devices']]
        possible=[i for i in ids if rows[i]['free_mib']+sum(int(z['memory'].split()[0]) for z in rows[i]['processes'] if z['owner']=='R19B')>=(a_min if deficit else 10240)]
        if not possible:continue
        rank=0 if k=='ahead' else 1 if k=='text' and not txt['urgent'] else 2 if k=='train' and len(ids)>1 else 3
        candidates.append((rank,-max(possible),d,k,len(ids)))
    result=dict(peer_demand=demand,peer_quota=quota,peer_active=sorted(a),peer_eligible=capable,
                peer_shortage=deficit,requested_change=None,free_training_cards=spares)
    if any((B/d/'run/release').exists() and (d,'train') in active for d in DOMAINS):return result
    if deficit or ready>spares:
        write(CONTROL/'spares.json',{})
        for rank,i,d,k,n in sorted(candidates):
            if rank==3 and not deficit:continue
            if k=='text' and txt['urgent'] and not deficit:continue
            if k=='train' and fallback(d)[1]==n//2 and not deficit:continue
            cause='return capacity for A' if deficit else 'make space for another ready B job'
            result['requested_change']=dict(domain=d,kind=k,target=n//2,reason=cause)
            request(d,k,cause,target=n//2,previous=n)
            return result
        return result
    # Require repeated headroom on the same eligible UUID before a discretionary expansion.
    stable=maybe(CONTROL/'spares.json',{})
    now=time.time()
    spare={rows[i]['uuid']:stable.get(rows[i]['uuid'],now) for i in free if rows[i]['free_mib']>=10240}
    write(CONTROL/'spares.json',spare)
    spares=sum(now-first>=150 for first in spare.values())
    result['stable_spares']=spares
    # Prefer independent VAE when current measured fraction justifies it.
    if requests or priority_list or spares==0 or txt['urgent']:return result
    if any((d,'train') not in active and not (B/d/'checkpoints/epoch_3.json').exists() for d in DOMAINS):return result
    choices=[]
    for d in DOMAINS:
        t=metric(d);job=active.get((d,'train'))
        if not job or not job.get('devices') or t.get('job')!=job['job']:continue
        if len(job['devices'])==1:
            if t['wall_s']<240:continue
        elif t['step']<SWITCH+100 or t['wall_s']<1200:continue
        end=read(B/d/'plans/schedule.json')['steps']
        if end-t['step']<500:continue
        last=maybe(B/d/'run/topology_request.json',{})
        previous=len(job['devices'])
        if time.time()-last.get('unix',0)<(480 if previous==1 else 2400):continue
        if previous>=4 and last.get('target')==previous and last.get('baseline_samples_s') and t['step']-last['step']>=100:
            if t['last_100_samples_s']<last['baseline_samples_s']*1.05:
                request(d,'train','no measured improvement from expansion',target=previous//2,previous=previous)
                return result
        if previous>=4 or spares<previous:continue
        if t['last_100_wait_fraction']>.25 or t['raw_wait_s']>1:continue
        dec=maybe(B/d/'run/decode.json',{})
        if dec.get('latest',0)-t['step']<24:continue
        if t['last_100_samples_s']<=0:continue
        choices.append(((end-t['step'])*GB/t['last_100_samples_s'],d,previous,t['last_100_samples_s']))
    if choices:
        _,d,old,baseline=max(choices)
        result['requested_change']=dict(domain=d,kind='train',target=old*2,reason='validated capacity available')
        request(d,'train','expand from a newly sealed update; replay old logical shards in next gate',target=old*2,previous=old,baseline_samples_s=baseline)
    return result
