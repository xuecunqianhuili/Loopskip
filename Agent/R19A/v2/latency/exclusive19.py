"""Read-only physical UUID ownership evidence for R19A single-request timing."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import xml.etree.ElementTree as ET


class Contention(Exception):
    """A non-owner GPU context or a gap in identity verification."""


def xml_sample(uid):
    data=subprocess.check_output(['nvidia-smi','-q','-x','-i',uid],timeout=15)
    nodes=ET.fromstring(data).findall('gpu')
    if len(nodes)!=1 or nodes[0].findtext('uuid')!=uid:
        raise Contention('nvidia-smi did not confirm requested UUID')
    node=nodes[0]
    proc=node.find('processes')
    if proc is None or (proc.text or '').strip() in ['N/A','Not Supported']:
        raise Contention('nvidia-smi process table unavailable')
    rows=[dict(pid=int(p.findtext('pid')),kind=p.findtext('type'),used=p.findtext('used_memory'))
          for p in proc.findall('process_info')]
    return dict(source='nvidia-smi XML',uuid=uid,pci=node.get('id'),jobs=rows,
                used=node.findtext('fb_memory_usage/used'),util=node.findtext('utilization/gpu_util'))


class Process(ct.Structure):
    _fields_=[('pid',ct.c_uint),('used',ct.c_ulonglong),('gpu_instance',ct.c_uint),('compute_instance',ct.c_uint)]


def ok(rc):
    if rc:raise Contention('NVML error '+str(rc))


class NVML:
    def __init__(self,uid):
        self.lib=ct.CDLL('libnvidia-ml.so.1')
        ok(self.lib.nvmlInit_v2())
        self.uid=uid
        self.h=ct.c_void_p()
        ok(self.lib.nvmlDeviceGetHandleByUUID(uid.encode(),ct.byref(self.h)))
        found=ct.create_string_buffer(128)
        ok(self.lib.nvmlDeviceGetUUID(self.h,found,len(found)))
        if found.value.decode()!=uid:raise Contention('NVML UUID mismatch')

    def sample(self):
        jobs=[]
        for kind,f in [('C',self.lib.nvmlDeviceGetComputeRunningProcesses_v3),
                       ('G',self.lib.nvmlDeviceGetGraphicsRunningProcesses_v3)]:
            rows=(Process*512)()
            n=ct.c_uint(len(rows))
            ok(f(self.h,ct.byref(n),rows))
            jobs.extend(dict(pid=r.pid,kind=kind,bytes=r.used) for r in rows[:n.value])
        return dict(source='NVML',uuid=self.uid,jobs=jobs)

    def close(self):
        self.lib.nvmlShutdown()


class Exclusive:
    """The R19A scheduler owns the flock. This independent guard detects nonparticipating jobs."""
    def __init__(self,uid,directory):
        self.uid=uid
        self.pid=os.getpid()
        self.log=Path(directory)/'occupancy.jsonl'
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.issue=None
        self.threads=[]
        self.last={}
        self.require_owner=False

    def sample(self,fn):
        try:
            start=time.time_ns()
            require_owner=self.require_owner
            data=fn()
            data.update(start_ns=start,end_ns=time.time_ns())
            with self.lock:
                with self.log.open('a') as f:
                    print(json.dumps(data,sort_keys=True),file=f)
                self.last[data['source']]=data
            if any(row['pid']!=self.pid for row in data['jobs']):
                raise Contention(str(data))
            if require_owner and not any(row['pid']==self.pid for row in data['jobs']):
                raise Contention('timing PID missing on requested GPU')
        except Exception as exc:
            self.issue=repr(exc)
            self.stop.set()

    def check(self):
        if self.issue is not None:
            raise Contention(self.issue)

    def loop(self,fn,interval):
        while not self.stop.wait(interval):
            self.sample(fn)

    def __enter__(self):
        self.sample(lambda:xml_sample(self.uid))
        self.check()
        try:self.nv=NVML(self.uid)
        except Exception as exc:raise Contention(repr(exc)) from exc
        self.sample(self.nv.sample)
        self.check()
        for fn,interval in [(self.nv.sample,.05),(lambda:xml_sample(self.uid),1.)]:
            t=threading.Thread(target=self.loop,args=(fn,interval),daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def verify_context(self):
        self.check()
        self.sample(self.nv.sample)
        self.sample(lambda:xml_sample(self.uid))
        self.check()
        if any(not any(p['pid']==self.pid for p in d['jobs']) for d in self.last.values()):
            raise Contention('PID not reported by both ownership probes')
        self.require_owner=True

    def __exit__(self,kind,value,tb):
        self.stop.set()
        for t in self.threads:t.join()
        if not self.issue:
            self.sample(self.nv.sample)
            self.sample(lambda:xml_sample(self.uid))
        self.nv.close()
        self.check()
