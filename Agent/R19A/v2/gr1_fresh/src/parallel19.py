"""Read-only certification and measured concurrency control for independent simulator lanes."""
from base19 import *
from functools import lru_cache
G='robocasa_gr1'
@lru_cache(None)
def checked(receipt):
    check(len(receipt)==64 and receipt.isalnum(),'invalid receipt name')
    data=signed(A/'checks'/G/'lanes'/(receipt+'.json'))
    rel=release()
    check(sig(data)==receipt and data['code']==binding() and data['B']==1 and data['release']==sig(rel)
          and data['mode']==rel['mode'] and (data['remote']!=data['resident']),'lane proof signature')
    g=read(A/'checks'/G/'gates'/(data['uid']+'.json'))
    check(data['gate']==sig(g) and g['status']=='PASS','wrong lane device')
    items=data['items']
    check(items and len({(q['case'],q['cell']) for q in items})==len(items),'overlapping scene ranges')
    for i,x in enumerate(items):
        check(data['tests'][str(i)]==[sig(r['test']['paths'][x['case']]['io']) for r in g['tests']],'unverified lane')
    if data['remote']:
        server=data['text_server']
        if server.get('graphtext19'):
            import graphtext19
            check(server['graphtext19']==graphtext19.ENTRY and graphtext19.verify(server['graph_gate']['path'],server['uuid'],'text')==server['graph_gate'],'text graph signature')
        check(data['text_instance']==server['instance'] and server['entry']==data['code']['textserver19.py']
            and server['gate']==sig(read(A/'checks'/G/'gates'/(server['uuid']+'.json'))) and
            not server['memo'] and server['B']==1,'wrong text engine')
    return data

def verify_row(x):
    plans=x['plans']
    r=plans[0]['lane_receipt'];n=plans[0]['lane']
    d=checked(r);job=d['items'][n]
    check(x['domain']==G and d['uid']==x['hardware']['uuid'] and d['pid']==x['producer_pid'] and
          x['cell']==job['cell'] and x['route']=='E-'+job['case'] and job['start']<=x['trial_index']<job['stop'],'wrong lane row')
    check(all(q['lane_receipt']==r and q['lane']==n and 0<=q['queue_s']<=q['seconds'] and
        ('placement' in q)==d['resident'] and ('remote_text' in q)==d['remote'] and q['service_s']>0 for q in plans),'per-request lane provenance')
    if d['remote']:
        check(all(q['remote_text']['instance']==d['text_instance'] and q['remote_text']['entry']==d['code']['textserver19.py']
              for q in plans),'changed text transaction')
        check(len({q['remote_text']['request_id'] for q in plans})==len(plans),'duplicate response')
    check(x['round']=='gr1_fresh' and x['server_nonce']==r and x['render_mode']==d['mode'],'campaign changed')
    t=signed(A/'results'/G/job['case']/'traces'/(x['sim_trace']+'.json'))
    check(sig(t)==x['sim_trace'] and t['mode']==d['mode'] and len(t['plans'])==x['queries'] and
          len(t['controls'])==x['steps'] and [a['command'] for a in t['controls']]==x['commands'],'trace controls')
    check(all(t[z]==x[z] for z in ('cell','success','steps','termination')) and t['trial']==x['trial_index'],'trace episode')
    check(t['poses']['0']['initial_id']==x['trial']['initial_id'] and t['poses']['0']['rng_match'] and
          t['poses']['0']['initial_id_match'] and t['poses']['0']['scene_seed_match'],'pose mismatch')
    check(any(float.fromhex(a['reward_hex'])>0 for a in t['controls'])==x['success'],'reward mismatch')
    if d['mode']=='fast':
        check(t['counts']['real']>=x['queries'] and t['counts']['deferred']>0 and x['steps']==12*x['queries'],'lost measured frame')
    return len(d['items'])

def expand(front,active,options,dev,eligible):
    # Keep the same comparison group, spread concurrent simulation across distinct cells and paths.
    # First run with two actors. Further admissions use successful full-shard measurements.
    used={(j.get('case'),j.get('cell')) for a in active for j in a.get('items',[a])}
    primary=[x for x in options if (x['case'],x['cell']) not in used]
    if not primary:return None
    first=primary[0]
    result=dict(first)
    if front and eligible(dev,dict(first,resident=True)):result['resident']=True
    use_resident=bool(result.get('resident'))
    family=('P42','BS2-42') if first['case'] in ('P42','BS2-42') else ('F60','U36')
    pool=[x for x in primary[1:] if x['case'] in family]
    cap=capacity(dev,use_resident)
    items=[first]
    for x in pool:
        if len(items)>=cap:break
        proposal=dict(result,items=items+[x])
        if not eligible(dev,proposal):break
        items.append(x)
        result=proposal
    return result

def history(uid,resident):
    return A/'control/concurrency'/(uid+('' if resident else '-shared')+'.json')
def capacity(dev,resident):
    path=history(dev['uuid'],resident)
    state=maybe(path)
    if state.get('pause_until',0)>time.time():return 1
    return max(1,state.get('next',4))
def feedback(rec):
    j=rec['job']
    if j['domain']!=G or j['stage']!='score':return
    uid=rec['device']['uuid'];p=history(uid,j.get('resident'))
    state=maybe(p);items=j.get('items',[j]);n=len(items)
    if rec['code']:
        state.update(next=max(1,n-1),pause_until=rec['stop']+1800,last_failure=rec['log'])
        write(p,state)
        return
    samples=[]
    for a in items:
        for i in range(a['start'],a['stop']):
            f=A/'results'/G/a['case']/'rows'/f"{a['cell']:03}-{i:03}.json"
            if not f.is_file():break
            x=signed(f)
            check(x['producer_pid']==rec['worker_pid'] and verify_row(x)==n,'worker attribution')
            samples.append(x)
    if not samples:return
    elapsed=rec['stop']-rec['started']
    rate=len(samples)*3600/elapsed
    wall=sum(x['episode_s'] for x in samples)
    queue=sum(q.get('queue_s',0) for x in samples for q in x['plans'])
    peak=rec.get('peak_mib',0)
    window=state.get('trials',[])[-19:]
    record=dict(n=n,hourly=rate,rows=len(samples),seconds=elapsed,queued=queue/wall,peak_mib=peak,
                min_free_mib=rec.get('min_free_mib',0),stop=rec['stop'],worker=rec['worker_pid'])
    prev=[z for z in window if z['n']==n-1]
    goal=n
    if n>1 and (record['min_free_mib']<3000 or (prev and rate<.95*prev[-1]['hourly'])):
        goal=n-1
    elif record['queued']<0.30 and record['min_free_mib']>=6500 and (not prev or rate>1.05*prev[-1]['hourly']):
        goal=n+1
    write(p,dict(uuid=uid,next=goal,trials=window+[record]))

def binding():
    return {k:sha(A/'src'/k) for k in ('engine19.py','simfast19.py','textserver19.py','request19.py','episodes19.py','paths19.py','service19.py','resident19.py')}
def release():
    doc=signed(A/'control/RELEASE.json')
    check(doc['code']==binding() and doc['mode'] in ('native','fast') and doc['status']=='READY','release invalid')
    return doc
