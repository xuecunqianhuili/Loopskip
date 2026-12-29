"""Bounded NVML queries for GPU headroom and per-process pressure. Does not read command arguments."""
import ctypes as C,time,threading
U=C.c_uint;L=C.c_ulonglong;ptr=C.byref
nv=C.CDLL('libnvidia-ml.so.1')
class Proc(C.Structure):
 _fields_=[('pid',U),('bytes',L),('instance',U),('compute_instance',U)]
class Activity(C.Structure):
 _fields_=[('pid',U),('timestamp',L),('sm',U),('mem',U),('enc',U),('dec',U)]
guard=threading.Lock();handles=[]
def check(rc):
 if rc:raise OSError('NVML return '+str(rc))
def init():
 with guard:
  if not handles:
   check(nv.nvmlInit_v2());n=U();check(nv.nvmlDeviceGetCount_v2(ptr(n)));assert n.value==8
   devices=[]
   for i in range(n.value):
    h=C.c_void_p();uid=C.create_string_buffer(96)
    check(nv.nvmlDeviceGetHandleByIndex_v2(i,ptr(h)))
    check(nv.nvmlDeviceGetUUID(h,uid,len(uid)));name=uid.value.decode()
    assert name.startswith('GPU-');devices.append((h,name))
   handles.extend(devices)
def inventory():
 init();items={}
 for i,(h,name) in enumerate(handles):
  temp,power,cap=U(),U(),U()
  a=(U*2)();m=(L*3)();p=(Proc*1024)();n=U(len(p));acts=(Activity*4096)();count=U(len(acts))
  check(nv.nvmlDeviceGetTemperature(h,0,ptr(temp)))
  check(nv.nvmlDeviceGetPowerUsage(h,ptr(power)))
  check(nv.nvmlDeviceGetPowerManagementLimit(h,ptr(cap)))
  check(nv.nvmlDeviceGetUtilizationRates(h,ptr(a)))
  check(nv.nvmlDeviceGetComputeRunningProcesses_v3(h,ptr(n),p))
  reservations={str(q.pid):q.bytes//2**20 for q in p[:n.value]}
  t=time.time_ns()//1000
  rc=nv.nvmlDeviceGetProcessUtilization(h,acts,ptr(count),L(t-4000000))
  if rc not in (0,6):check(rc)
  recent={}
  if not rc:
   for sample in sorted(acts[:count.value],key=lambda x:x.timestamp):
    if sample.timestamp>=t-4000000:recent[str(sample.pid)]=[int(sample.sm),int(sample.mem)]
  check(nv.nvmlDeviceGetMemoryInfo(h,ptr(m)))
  items[str(i)]=dict(uuid=name,index=i,free=m[1]//2**20,bw=int(a[1]),power=power.value/1000,power_cap=cap.value/1000,temp=temp.value,reservation=reservations,activity=recent,source='NVML',ts_us=t)
 return items
if __name__=='__main__':
 t=time.monotonic();a=inventory();print(time.monotonic()-t)
 for k,v in a.items():print(k,v['uuid'][:13],v['free'],v['temp'],v['power_cap'],v['bw'],sum(v['reservation'].values()),sum(r[0] for r in v['activity'].values()),sum(r[1] for r in v['activity'].values()))
