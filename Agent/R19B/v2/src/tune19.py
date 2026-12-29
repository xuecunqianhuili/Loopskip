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
    if not failed and prefer>=5 and prefer>metric(d).get('world',prefer):
        prefer=max(prefer,min(count,8))
    for n in (8,7,6,5,4,2,1):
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
        req=B/d/'run/topology_request.json'
        state=maybe(req,{})
        if state.get('target')!=previous and state.get('previous',8)<previous and 0<job['since']-state.get('unix',0)<1200:
            state.update(requested=state['target'],target=previous,actual_job=job['job'],reconciled=stamp())
            write(req,state)
            log(B/'logs/tuning.jsonl',state)
        if t['wall_s']<300 or t.get('last_100_samples_s',0)<=0:continue
        end=read(B/d/'plans/schedule.json')['steps']
        if end-t['step']<500:continue
        last=maybe(B/d/'run/topology_request.json',{})
        # The pre-transition baseline is a measured window, not an assumed scaling factor.
        origin=last.get('step',0)
        perf=t['last_100_samples_s']
        if last.get('target')==previous and last.get('baseline_samples_s') and last.get('previous',0)<previous:
            if t['step']-origin<105:continue
            if t['step']-origin<230 and perf<last['baseline_samples_s']*.985:
                old=last['previous']
                request(d,'train','lower throughput after expansion',target=old,previous=previous,
                        measured_samples_s=perf,baseline_samples_s=last['baseline_samples_s'])
                result['requested_change']=dict(domain=d,target=old,reason='measured regression')
                return result
        if previous==8:continue
        dec=maybe(B/d/'run/decode.json',{})
        after=[g['free_mib']-g.get('peer_extra_mib',0)+sum(z['used_mib'] for z in g['roles']) for g in rows]
        result['after_boundary_mib']=after
        threshold=floor_mib('train',('--world8',),d)
        fits8=(all(z>=threshold for z in after) and max(after)>=floor_mib('train'))
        need=threshold if fits8 else floor_mib('train')
        eligible=[g['id'] for g in rows if g['mode']=='Default' and after[g['id']]>=need]
        count=len(eligible)
        # On a throughput regression, reconsider that size after conditions have changed.
        avoid=0
        if last.get('reason')=='lower throughput after expansion' and now-last['unix']<7200:
            avoid=last['previous']
        fault=maybe(B/d/'run/train.last.json',{})
        if fault.get('rc') and now-fault['end_time']<3600:avoid=len(fault['devices'])
        target=next((n for n in (8,7,6,5,4,2,1) if previous<n<=count and n!=avoid),previous)
        enc=maybe(B/d/'run/ahead.json',{})
        ready=(enc.get('index',0)-t['step']>=22 or t.get('last_100_cached',0)>.96)
        room=sum(z>=need+floor_mib('ahead',d=d)-2100 for z in after)
        path=CONTROL/'eight_ready.json'
        old=maybe(path,{})
        supported=target>previous and room>=min(2,max(1,target-4)) and dec.get('latest',0)-t['step']>=24
        same_window=(old.get('supported') and old.get('job')==job['job'] and old.get('target')==target
                     and 0<=now-old.get('sample_unix',0)<75)
        since=old.get('since',now) if same_window else now
        # A transient gap between two co-tenant shards can vanish before a verified
        # checkpoint is reloaded. Require a longer stable window after a missed move.
        missed=(last.get('target')==target and last.get('previous')==previous and job['since']>last.get('unix',0))
        dwell=150 if missed else 75
        write(path,dict(fits=count==8,after_boundary_mib=after,since=since,time=stamp(),target=target,
            eligible=eligible,room_for_vae=room,supported=supported,job=job['job'],sample_unix=now,dwell_s=dwell))
        if not supported or not ready or now-since<dwell:continue
        if t['last_100_wait_fraction']>.20 or t['raw_wait_s']>1:continue
        retry_delay=600 if missed and t['step']-origin>=105 else 900
        if last.get('target')==target and last.get('unix',0)>now-retry_delay:continue
        result['requested_change']=dict(domain=d,kind='train',target=target,reason='measured capacity available')
        request(d,'train','expand after a complete update and verify the prior shards',target=target,previous=previous,
                baseline_samples_s=perf,eligible=eligible)
        for k in ['fill','ahead']:
            if (d,k) in active:request(d,k,'relocate after a committed VAE publication')
        return result
    return result
