"""R24 GPU scheduler. Only NVML, process identities, R24 files and shared leases."""
from common24 import *
import leases24,psutil,ctypes as c
from collections import defaultdict,deque
from functools import lru_cache
CUSHION=1536
history=defaultdict(deque)
class Mem(c.Structure):
    _fields_=[('version',c.c_uint),('total',c.c_ulonglong),('reserved',c.c_ulonglong),('free',c.c_ulonglong),('used',c.c_ulonglong)]
class Proc(c.Structure):
    _fields_=[('pid',c.c_uint),('used',c.c_ulonglong),('gi',c.c_uint),('ci',c.c_uint)]
class Util(c.Structure):
    _fields_=[('gpu',c.c_uint),('memory',c.c_uint)]
def ok(rc):check(rc==0,('NVML',rc))
@lru_cache(None)
def nvml():
    n=c.CDLL('libnvidia-ml.so.1')
    ok(n.nvmlInit_v2())
    return n
@lru_cache(None)
def handle(i):
    h=c.c_void_p()
    ok(nvml().nvmlDeviceGetHandleByUUID(DEV[i]['uuid'].encode(),c.byref(h)))
    return h
def free_mib(i):
    m=Mem(version=(2<<24)|c.sizeof(Mem))
    ok(nvml().nvmlDeviceGetMemoryInfo_v2(handle(i),c.byref(m)))
    return m.free//1048576
def raw(i):
    h=handle(i)
    n=nvml()
    values={}
    for api in [n.nvmlDeviceGetComputeRunningProcesses_v3,n.nvmlDeviceGetGraphicsRunningProcesses_v3]:
        rows=(Proc*512)()
        k=c.c_uint(512)
        ok(api(h,c.byref(k),rows))
        for p in rows[:k.value]:
            check(p.used<1<<50,'unknown GPU memory')
            values[p.pid]=max(values.get(p.pid,0),p.used//1048576)
    m=Mem(version=(2<<24)|c.sizeof(Mem))
    ok(n.nvmlDeviceGetMemoryInfo_v2(h,c.byref(m)))
    util=Util()
    ok(n.nvmlDeviceGetUtilizationRates(h,c.byref(util)))
    watts=c.c_uint()
    n.nvmlDeviceGetPowerUsage(h,c.byref(watts))
    return m.free//1048576,values,util.gpu,round(watts.value/1000,1)
def restore():
    prev=get('state/uuid_peaks.json')
    if prev.get('collection')==ident():
        for u,items in prev['devices'].items():
            history[u]=deque((t,m) for t,m in items if time.time()-t<540)
def persist():
    put('state/uuid_peaks.json',dict(collection=ident(),devices={u:list(rows) for u,rows in history.items()}))
def parents(amounts,jobs):
    owned={j['pid'] for j in jobs.values() if j['birth'] and j['birth']==birth(j['pid'])}
    out={}
    for pid,m in amounts.items():
        try:pp=psutil.Process(pid).ppid()
        except psutil.Error:continue
        if pid in owned or pp in owned:out[str(pid)]=[m,pp]
    return out
def sample(i,jobs):
    uid=DEV[i]['uuid']
    free,values,util,watts=raw(i)
    ours=parents(values,jobs)
    now=time.time()
    current={str(p)+'/'+str(birth(p)):m for p,m in values.items() if str(p) not in ours}
    hist=history[uid]
    if hist and now-hist[-1][0]<1:hist.pop()
    hist.append((now,current))
    while hist and now-hist[0][0]>540:hist.popleft()
    jitter={}
    for key,amt in current.items():
        d=max(x.get(key,0) for t,x in hist)-amt
        if d:jitter[int(key.split('/')[0])]=d
    other=leases24.foreign(uid,values)
    extra=leases24.foreign(uid,values,jitter)
    guard=CUSHION+extra
    return dict(uuid=uid,free=free,guard=guard,peer_extra=other,live_peak_extra=extra-other,
            safety_mib=CUSHION,libero_extra=0,foreign=sum(current.values()),ours=ours,
            usable=free-guard,contexts=len(values),reserved=False,util=util,watts=watts)
def snapshot(jobs=None):
    if jobs is None:jobs=get('state/jobs.json')
    return {i:sample(i,jobs) for i in range(8)}
def idle():
    times=psutil.cpu_times_percent(interval=.2,percpu=True)
    return sum(times[i].idle/100 for i in os.sched_getaffinity(0) if i<len(times))
def cost(i,j):
    return max(j.get('device_costs',{}).get(str(i),j['cost']),j.get('device_peaks',{}).get(str(i),0)+128)
def service_devices(j):
    return j.get('devices',[] if j['device'] is None else [j['device']])
def charges(i,card,jobs,active,pricing):
    me=card['ours']
    result={}
    for k,j in jobs.items():
        if i not in service_devices(j) or not j['birth'] or j['birth']!=birth(j['pid']):continue
        used=me.get(str(j['pid']),[0])[0]
        limit=cost(i,j)
        result[k]=dict(worker_pid=j['pid'],worker_birth=j['birth'],observed_mib=used,pending_mib=max(0,limit-used),peak_mib=limit)
    for k,j in jobs.items():
        if j['kind']!='model':continue
        streams=sorted([a for a in active if a['token']==k and a['renderer']==i],key=lambda a:a.get('dispatch_id',0))
        for a in streams:
            child=get('state/child/'+a['attempt']+'.json')
            pid=child.get('pid')
            if not pid or not child.get('birth') or child['birth']!=birth(pid) or child['model']!=j['pid']:pid=None
            used=me.get(str(pid),[0])[0]
            limit=max(pricing(a),used+300)
            result['env-'+sig(a)[:32]]=dict(worker_pid=pid,pending_mib=limit-used,observed_mib=used,peak_mib=limit)
    return result
def transaction(ids,jobs,active,pricing,reserve=None):
    if not ids:return {}
    uuids=[DEV[i]['uuid'] for i in ids]
    with leases24.locked(uuids) as acquired:
        if not acquired:return {}
        snapshots={}
        for i in ids:
            g=sample(i,jobs)
            rows=charges(i,g,jobs,active,pricing)
            pending=sum(x['pending_mib'] for x in rows.values())
            g['pending_ours']=pending
            g['headroom']=g['usable']-pending
            snapshots[i]=(g,rows)
        if reserve and any(snapshots[i][0]['headroom']<reserve[i][1] for i in ids):return {}
        for i,(g,rows) in snapshots.items():
            if reserve:
                key,need=reserve[i]
                rows[key]=dict(worker_pid=None,pending_mib=need,observed_mib=0,peak_mib=need)
            leases24.sync(g['uuid'],rows)
        return {i:g for i,(g,_) in snapshots.items()}
