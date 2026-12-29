"""NVML memory and context snapshot including EGL and compute, no CUDA context."""
import ctypes as c
from base19 import *
from functools import lru_cache
from contextlib import contextmanager
import pwd,re,atexit

class Pci(c.Structure):
    _fields_=[('old',c.c_char*16),('domain',c.c_uint),('bus',c.c_uint),('dev',c.c_uint),('id',c.c_uint),('sub',c.c_uint),('bus_id',c.c_char*32)]
class Mem(c.Structure):
    _fields_=[('version',c.c_uint),('total',c.c_ulonglong),('reserved',c.c_ulonglong),('free',c.c_ulonglong),('used',c.c_ulonglong)]
class Usage(c.Structure):
    _fields_=[('gpu',c.c_uint),('memory',c.c_uint)]
class Process(c.Structure):
    _fields_=[('pid',c.c_uint),('used',c.c_ulonglong),('ig',c.c_uint),('ic',c.c_uint)]

def check_nv(rc):
    if rc:raise RuntimeError(f'GPU inventory NVML code {rc}')

@lru_cache(None)
def library():
    n=c.CDLL('libnvidia-ml.so.1')
    check_nv(n.nvmlInit_v2())
    atexit.register(n.nvmlShutdown)
    return n

def process(pid,holder):
    path=Path('/proc',str(pid));cmd='';ppid=None;cwd='';user='?'
    try:
        cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        ppid=int((path/'stat').read_text().rsplit(')',1)[1].split()[1])
        cwd=os.readlink(path/'cwd')
        user=pwd.getpwuid(path.stat().st_uid).pw_name
    except (OSError,KeyError):pass
    owner=next((k for k in ('R19B','R19A','R13B','R13A') if '/Agent/'+k in cwd or '/Agent/'+k in cmd),'external')
    return dict(pid=pid,user=user,cmd=cmd[:190],cwd=cwd,ppid=ppid,kind=holder['kind'],memory=str(holder['used']//1048576)+' MiB',owner=owner,
             vae_encoder=bool(re.search(r'(vae.*encod|ahead\.py|ahead\.sh|train19\.py ahead)',cmd,re.I)),exe=cmd.split(' ')[0])

def inventory(only=None):
    n=library()
    count=c.c_uint()
    check_nv(n.nvmlDeviceGetCount_v2(c.byref(count)))
    info=read(R13/'checks/devices.json')
    check(count.value==len(info)==8,'unexpected physical count')
    for d in info:
        if only is not None and d['id']!=only:continue
        h=c.c_void_p();uid=c.create_string_buffer(128);pci=Pci();mode=c.c_uint()
        check_nv(n.nvmlDeviceGetHandleByIndex_v2(d['id'],c.byref(h)))
        check_nv(n.nvmlDeviceGetUUID(h,uid,len(uid)))
        check_nv(n.nvmlDeviceGetPciInfo_v3(h,c.byref(pci)))
        check(uid.value.decode()==d['uuid'] and pci.bus_id.decode().lower()[-12:]==d['pci'],'physical identity')
        check_nv(n.nvmlDeviceGetComputeMode(h,c.byref(mode)))
        power=c.c_uint()
        d['watts']=round(power.value/1000,1) if not n.nvmlDeviceGetPowerUsage(h,c.byref(power)) else None
        use=Usage()
        check_nv(n.nvmlDeviceGetUtilizationRates(h,c.byref(use)))
        seen={}
        for kind,func in [('C',n.nvmlDeviceGetComputeRunningProcesses_v3),('G',n.nvmlDeviceGetGraphicsRunningProcesses_v3)]:
            rows=(Process*512)();nc=c.c_uint(len(rows))
            check_nv(func(h,c.byref(nc),rows))
            for r in rows[:nc.value]:
                check(r.used<1<<50,'unknown GPU memory')
                if r.pid in seen:
                    seen[r.pid].update(kind='C+G',used=max(seen[r.pid]['used'],r.used))
                else:seen[r.pid]=dict(kind=kind,used=r.used)
        m=Mem(version=(2<<24)|c.sizeof(Mem))
        check_nv(n.nvmlDeviceGetMemoryInfo_v2(h,c.byref(m)))
        d.update(mode='Default' if not mode.value else str(mode.value),free_mib=m.free//1048576,used_mib=m.used//1048576,util=use.gpu,memory_util=use.memory,
                 jobs=[process(pid,row) for pid,row in seen.items()],locks=[],source='NVML')
    return info
