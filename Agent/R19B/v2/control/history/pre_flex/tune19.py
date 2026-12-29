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
    if 'robotwin' not in DOMAINS:
        return dict(domain='robocasa_gr1',active=False,urgent=False,full=False,required=0,written=0,ready_batches=0)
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
    # Offline text is an elastic producer. Never stop a live trainer to serve another task.
    if txt['full'] and txt['active'] and priority_list and not candidates(rows,d,'ahead'):
        request(d,'text','prefetched text sufficient and visual queue is short',batch_buffer=txt['ready_batches'])
    if txt['urgent'] and not txt['active'] and not candidates(rows,d,'text'):
        for k in DOMAINS:
            if (k,'ahead') in active:
                request(k,'ahead','refill text cache below 100 updates',batch_buffer=txt['ready_batches']);break
    # Keep producing the remaining shards in spare memory after the training and vision queues.
    if not txt['urgent'] and (not candidates(rows,d,'text',('--resident',)) or priority_list or any(q[2]=='train' for q in requests)):
        requests[:]=[q for q in requests if q[2]!='text']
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
    prefer=max(1,min(prefer,8))
    if failed and count<prefer:return prefer
    for n in (8,4,2,1):
        if n<=prefer and n<=count and n!=failed:return n
    return 1
def plan_change(rows,active,free,requests,priority_list,txt,issues):
    # New ranks keep logical batch order and must replay the old gradients in the gate.
    now=time.time()
    slots=candidates(rows,'','train')
    stable=maybe(CONTROL/'shared_capacity.json',{})
    spare={rows[i]['uuid']:stable.get(rows[i]['uuid'],now) for i in slots}
    write(CONTROL/'shared_capacity.json',spare)
    result=dict(policy=POLICY,requested_change=None,training_candidates=slots,
                stable_spares=sum(now-first>=150 for first in spare.values()))
    if requests or priority_list or txt['urgent']:return result
    if any((d,'train') not in active and not (B/d/'checkpoints/epoch_3.json').exists() for d in DOMAINS):return result
    if any((B/d/'run/release').exists() and (d,'train') in active for d in DOMAINS):return result
    choices=[]
    for d in DOMAINS:
        t=metric(d);job=active.get((d,'train'))
        if not job or not job.get('devices') or t.get('job')!=job['job']:continue
        previous=len(job['devices'])
        if t['wall_s']<300 or t.get('last_100_samples_s',0)<=0:continue
        end=read(B/d/'plans/schedule.json')['steps']
        if end-t['step']<500:continue
        last=maybe(B/d/'run/topology_request.json',{})
        if last.get('target')==previous and last.get('baseline_samples_s') and t['step']-last['step']>=100 and last.get('previous',0)<previous:
            if t['last_100_samples_s']<last['baseline_samples_s']*.96:
                request(d,'train','lower throughput after expansion',target=previous//2,previous=previous)
                result['requested_change']=dict(domain=d,target=previous//2)
                return result
        if previous==8:continue
        if last.get('previous') and last.get('target')==previous and t['step']-last['step']<100:continue
        if last.get('reason')=='lower throughput after expansion' and time.time()-last.get('unix',0)<21600:continue
        if t['last_100_wait_fraction']>.20 or t['raw_wait_s']>1:continue
        dec=maybe(B/d/'run/decode.json',{})
        if dec.get('latest',0)-t['step']<24:continue
        if previous==4:
            # Look at capacity *after* a verified boundary, moving the VAE if needed.
            after=[g['free_mib']-g.get('peer_extra_mib',0)+sum(z['used_mib'] for z in g['roles']) for g in rows]
            result['after_boundary_mib']=after
            need=floor_mib('train')
            fits=all(g['mode']=='Default' and after[g['id']]>=need for g in rows)
            enc=maybe(B/d/'run/ahead.json',{})
            ready=enc.get('index',0)-t['step']>=22 or t.get('last_100_cached',0)>.96
            supports_vae=sum(z>=need+floor_mib('ahead',d=d)-2100 for z in after)>=2
            path=CONTROL/'eight_ready.json'
            old=maybe(path,{})
            since=old.get('since',now) if old.get('fits') else now
            write(path,dict(fits=fits and supports_vae,after_boundary_mib=after,since=since,time=stamp()))
            if not fits or not supports_vae or not ready or now-since<45:continue
            choices.append(((end-t['step'])*GB/t['last_100_samples_s'],d,previous,t['last_100_samples_s']))
            continue
        used={v['id'] for v in job['devices']}
        extras=[i for i in slots if i not in used and now-spare[rows[i]['uuid']]>=150]
        if len(extras)<previous:continue
        choices.append(((end-t['step'])*GB/t['last_100_samples_s'],d,previous,t['last_100_samples_s']))
    if choices:
        _,d,old,baseline=max(choices)
        result['requested_change']=dict(domain=d,kind='train',target=old*2,reason='measured capacity available')
        request(d,'train','expand after a complete update and verify the prior shards',target=old*2,previous=old,baseline_samples_s=baseline)
    return result
