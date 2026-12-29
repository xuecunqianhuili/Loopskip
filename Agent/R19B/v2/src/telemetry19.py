"""Narrow read-only NVML interface. Avoid subprocess and full XML queries during shared admission."""
import ctypes as c
import pwd
import time
from base19 import B,Path,proc,held,owner,LOCKS,OLD,read
U=c.c_uint
L=c.c_ulonglong
class Memory(c.Structure):
    _fields_=[('version',U),('total',L),('reserved',L),('free',L),('used',L)]
class PCI(c.Structure):
    _fields_=[('legacy',c.c_char*16),('fields',U*5),('bus',c.c_char*32)]
class Process(c.Structure):
    _fields_=[('pid',U),('used',L),('instance',U),('compute',U)]
class Utilization(c.Structure):
    _fields_=[('gpu',U),('memory',U)]
class ProcessSample(c.Structure):
    _fields_=[('pid',U),('timestamp',L),('sm',U),('memory',U),('encode',U),('decode',U)]

def sample_processes(nv,dev,processes):
    """Latest per-PID NVML sample in a three-second window. No device-level sum."""
    count=U(1024)
    values=(ProcessSample*count.value)()
    now=time.time_ns()//1000
    fn=getattr(nv,'nvmlDeviceGetProcessUtilization',None)
    if fn is None or fn(dev,values,c.byref(count),L(now-3000000)):return
    for v in values[:count.value]:
        p=processes.get(v.pid)
        if p is None or v.sm>100 or not 0<=now-v.timestamp<=3000000:continue
        if v.timestamp>p.get('sample_us',0):
            p.update(sm_pct=v.sm,sample_us=v.timestamp,age_ms=(now-v.timestamp)//1000)
def fast():
    nv=c.CDLL('libnvidia-ml.so.1')
    def call(fn,*values):
        rc=getattr(nv,'nvml'+fn)(*values)
        if rc:raise OSError('nvml'+fn+' error '+str(rc))
    h=held();result=[]
    ref=read(B.parents[1]/'R13A/checks/devices.json')
    call('Init_v2')
    try:
        count=U();call('DeviceGetCount_v2',c.byref(count))
        assert count.value==len(ref)==8
        for i in range(count.value):
            dev=c.c_void_p();call('DeviceGetHandleByIndex_v2',U(i),c.byref(dev))
            uuid=c.create_string_buffer(96);call('DeviceGetUUID',dev,uuid,U(len(uuid)))
            u=uuid.value.decode();pci=PCI();call('DeviceGetPciInfo_v3',dev,c.byref(pci))
            assert (ref[i]['id'],ref[i]['uuid'],ref[i]['pci'])==(i,u,pci.bus.decode().lower()[-12:])
            mode=U();call('DeviceGetComputeMode',dev,c.byref(mode))
            util=Utilization();call('DeviceGetUtilizationRates',dev,c.byref(util))
            processes={};jobs=[]
            for engine in ('Compute','Graphics'):
                n=U(512);procs=(Process*n.value)()
                call('DeviceGet'+engine+'RunningProcesses_v3',dev,c.byref(n),procs)
                for z in procs[:n.value]:
                    pid=z.pid
                    if pid in processes:
                        processes[pid]['kind']='C+G'
                        continue
                    if z.used==2**64-1:raise OSError('unknown bytes')
                    cmd=proc(pid);user=parent=None
                    try:
                        p=Path('/proc')/str(pid)
                        parent=int((p/'stat').read_text().rsplit(')',1)[1].split()[1])
                        user=pwd.getpwuid(p.stat().st_uid).pw_name
                    except (KeyError,OSError):pass
                    name=next((x for x in ('R13B','R19A','R19B','R14C') if '/Agent/'+x in cmd),'external')
                    processes[pid]=dict(pid=pid,ppid=parent,user=user,kind=engine[0],owner=name,
                        memory=str(z.used>>20)+' MiB',encoding=any(k in cmd for k in ('ahead13','extra19','vae_encoder','train19.py ahead','fill19.py')))
                    if engine=='Compute':jobs.append([pid,str(z.used>>20),name])
            sample_processes(nv,dev,processes)
            m=Memory();m.version=c.sizeof(m)|(2<<24);call('DeviceGetMemoryInfo_v2',dev,c.byref(m))
            assert m.free<=m.total and m.used<=m.total and m.total>0
            result.append(dict(id=i,uuid=u,mode='Default' if not mode.value else 'restricted',
                free_mib=m.free>>20,used_mib=m.used>>20,sm=util.gpu,mem_util=util.memory,processes=list(processes.values()),
                jobs=jobs,r13=owner(OLD/'shared/run'/f'gpu{i}.lock',h),r19=owner(LOCKS/(u+'.lock'),h),reserved=False,
                idle=not mode.value and (m.free>>20)>=5200,source='NVML'))
    finally:call('Shutdown')
    return result
