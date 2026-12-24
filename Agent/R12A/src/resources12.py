"""Admit by UUID and remaining room for R11 and R10F. Never manage external processes."""
from base12 import *
import subprocess
def busy_b1(i):
    s=read(R11/'STATUS.json',{})
    if 'B1' in str(s.get('stage','')).upper() and i==int(s.get('gpu_id',0)):return True
    lease=R11/'runtime/timing11.lock'
    if i==0 and lease.exists():
        with lease.open('rb') as f:
            try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:return True
    return False
def floor():
    r=read(R11/'checks/capacity.json',{})
    f=read(ROOT/'Agent/R10F/STATUS.json',{}).get('phase') or {}
    r10=int(f.get('min_free_MiB',0)) if isinstance(f,dict) else 0
    return max(int(r.get('required_free_MiB',10044)),r10,12288)
def inventory(need=6800):
    topo=locked(R11/'plans/manifest.json')['protocol']['topology']
    def q(x):
        return [line.split(', ') for line in subprocess.check_output(['nvidia-smi','--query-'+x,'--format=csv,noheader,nounits'],text=True,timeout=12).strip().splitlines() if line]
    rows=q('gpu=index,uuid,memory.free,utilization.gpu,pci.bus_id')
    apps=q('compute-apps=gpu_uuid,pid,used_gpu_memory')
    reserve=floor()
    dev=[]
    for i,u,f,util,pci in rows:
        i=int(i)
        assert topo[i]['gpu']==i and u==topo[i]['uuid'] and pci.lower()[-12:]==topo[i]['pci']
        b1=busy_b1(i)
        dev.append(dict(i=i,uuid=u,free=int(f),util=int(util),apps={p:m for uuid,p,m in apps if uuid==u},b1=b1,
                 admitted=not b1 and int(f)>=reserve+need))
    assert len(dev)==8
    snap=dict(devices=dev,reserve=reserve,need=need,cpu=list(os.getloadavg()),io=Path('/proc/pressure/io').read_text().splitlines()[0],
              memory_available=next(x for x in Path('/proc/meminfo').read_text().splitlines() if 'MemAvailable' in x),disk_free_GiB=os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize/2**30)
    log('logs/resources.jsonl',snap)
    return sorted(dev,key=lambda x:-x['free'])
def guard(i,entry=False):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']==locked(R11/'plans/manifest.json')['protocol']['topology'][i]['uuid'] if entry else True
    free=torch.cuda.mem_get_info()[0]//2**20
    if busy_b1(i):return 'R11 B1'
    limit=floor()+(6160 if entry else 0)
    if os.environ.get('R12A_SHARED_UUID')==os.environ['CUDA_VISIBLE_DEVICES']:
        # Measured B4 adds 5622 MiB including its context. Keep at least 10622 MiB
        # while other cards block training. Yield as soon as R10F could scale up.
        state=read(ROOT/'Agent/R10F/STATUS.json')
        others=[x['free_MiB'] for x in state['devices'] if x['i']!=i]
        if (state['stage']!='WAIT_G3' or len(others)!=7 or min(others)>=10622
            or not Path('/proc/'+os.environ['R12A_MANAGER_PID']).exists()):
            return 'return shared headroom to R10F or manager exited'
        if (not entry and free>19500):return 'room to reassign via normal queue'
        limit=max(10622,int(state['phase']['min_free_MiB']),read(R11/'checks/capacity.json')['required_free_MiB'])+(5700 if entry else 0)
    if free<limit:return f'free {free} MiB < {limit} MiB'
    return ''
def check(i,entry=False):
    msg=guard(i,entry)
    if msg:
        log('logs/yields.jsonl',dict(gpu=i,pid=os.getpid(),reason=msg))
        raise SystemExit(75)
def chosen():
    return next(x for x in inventory() if x['admitted'])
