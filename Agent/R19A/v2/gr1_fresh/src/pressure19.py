"""Persistent, per-device admission feedback. No running job is evicted."""
from base19 import *
DIRECTORY=A/'control'/'pressure'
def minimum(j):
    if j['stage']=='textbench' or j.get('graphtext'):return 20480
    if j['stage']=='text':return 16200
    if j['stage']=='pilot':return 9550 if j.get('contact_only') else 10800
    if j.get('remote'):return 10000+2300*max(0,len(j.get('items',[]))-1)
    if j['stage']=='placement':return 21000
    if j.get('resident'):
        # 17,332 MiB measured for 4-way validation, 16,725 on one complete active scene.
        return 19200+2750*max(0,len(j.get('items',[]))-1)
    if j['stage'] in ('expert','probe'):return 10192
    if j['domain']=='robotwin':return 19000
    return 11300 if j['stage']=='gate' else 12200+2700*max(0,len(j.get('items',[]))-1)
def path(uuid):
    check(uuid.startswith('GPU-') and '/' not in uuid,'invalid device UUID')
    return DIRECTORY/(uuid+'.json')
def required(j,g):
    q=maybe(path(g['uuid']))
    extra=q.get('extra_mib',0)
    if time.time()>q.get('expires',0):extra=0
    base=minimum(j)
    if j.get('graphtext') and j['stage']=='text':
        # A first CUDA graph probe still needs 20 GiB. After a verified probe
        # and a full second process, use this GPU's larger observed peak with
        # at least 1.5 GiB scratch and the shared 3000 MiB safety allowance.
        records=[read(p) for p in (A/'control/history').glob('robocasa_gr1-text*.json')]
        data=[x for x in records if x['device']['uuid']==g['uuid'] and not x['code']
              and x.get('peak_mib',0)>10000 and (x['job']['stage']=='textbench' or x['job'].get('graphtext'))]
        if {x['job']['stage'] for x in data}=={'textbench','text'}:
            base=max(16200,max(x['peak_mib'] for x in data)+1536+3000)
    return base+extra
def cooled(g):
    return time.time()>=maybe(path(g['uuid'])).get('retry_after',0)
def feedback(rec):
    u=rec['device']['uuid'];p=path(u)
    q=maybe(p)
    oom=any(x in rec.get('error_tail','').lower() for x in ['out of memory','outofmemoryerror','cudaerrormemoryallocation','cuda out_of_memory','vk_error_out_of_device_memory'])
    if not rec['code'] and q and rec['job']['stage'] in ('gate','score','expert'):
        write(p,dict(last_success=rec['stop'],uuid=u,prior_reason=q.get('reason')))
    if not oom:return False
    n=1+int(q.get('count',0)) if rec['stop']-q.get('last',0)<7200 else 1
    extra=max(4096*n,rec['admission']['free_mib']+2048-minimum(rec['job']))
    # Unknown, sudden external allocation. Defer this UUID and require more space on re-entry.
    write(p,dict(uuid=u,count=n,reason=rec['log'],last=rec['stop'],retry_after=rec['stop']+min(1800,300*n),
        extra_mib=min(32768,extra),expires=rec['stop']+7200,stage=rec['job']['stage'],original_job=rec['job']))
    return True
