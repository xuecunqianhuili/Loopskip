"""Single lock owner. Only issue leases to descendant process groups on user-authorized devices."""
import os,time,signal,sys,ctypes as C,subprocess as sp,traceback,fcntl
from guard import P,ROOT,R,read,now,log,atomic,inspect,digest
from paths import need
from journal import locked_asset,encode
class App(C.Structure):
    _fields_=[('pid',C.c_uint),('memory',C.c_ulonglong),('gi',C.c_uint),('ci',C.c_uint)]
class Mem(C.Structure):
    _fields_=[(k,C.c_ulonglong) for k in ('total','free','used')]
class NV:
    def __init__(self,devices):
        self.lib=C.CDLL('libnvidia-ml.so.1')
        self.call('nvmlInit_v2')
        self.gpus={}
        for d in devices:
            h=C.c_void_p();buf=C.create_string_buffer(128)
            self.call('nvmlDeviceGetHandleByIndex_v2',C.c_uint(d['index']),C.byref(h))
            self.call('nvmlDeviceGetUUID',h,buf,C.c_uint(128))
            need(buf.value.decode()==d['uuid'],'NVML UUID')
            self.gpus[d['index']]=h
    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        need(rc==0,(name,rc))
    def poll(self):
        data={}
        for i,h in self.gpus.items():
            m=Mem();self.call('nvmlDeviceGetMemoryInfo',h,C.byref(m))
            owners=set()
            for mode in ('Compute','Graphics'):
                n=C.c_uint(128);apps=(App*128)()
                self.call('nvmlDeviceGet'+mode+'RunningProcesses_v3',h,C.byref(n),apps)
                owners.update(a.pid for a in apps[:n.value])
            data[i]=dict(free=m.free//1048576,pids=sorted(owners))
        return data
def topology(v):
    fixed=read('plans/share.json')
    g={int(r[0]):r for r in v['gpu']}
    need(not v['scheduler'] and not v['scheduler_cli'] and len(g)==8,'scheduler or inventory changed')
    topo=[]
    for k,i in enumerate(fixed['indices']):
        uid=fixed['uuids'][k]
        need(i>0 and g[i][1]==uid,'inventory mismatch')
        bus=g[i][2].lower()[-12:]
        info=P('/proc/driver/nvidia/gpus',bus,'information').read_text()
        need(uid in info and bus in info,'kernel driver mapping')
        cores=v['cpu_allowed'][5*k:5*k+5]
        need(len(cores)==5,'CPU resources')
        topo.append(dict(index=i,uuid=uid,egl_uuid=uid,cores=cores,pci=bus,worker=k))
    return topo
