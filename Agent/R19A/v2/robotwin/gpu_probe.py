"""Leased, policy-free first-frame verification with explicit C/G device audit."""
import argparse
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from runtime19 import p, isolated, protect, _module

MESA='/usr/share/glvnd/egl_vendor.d/50_mesa.json'


class Watch:
    def __init__(self,only=None):
        self.lib=C.CDLL('libnvidia-ml.so.1')
        p.check(self.lib.nvmlInit_v2()==0,'nvml initialize')
        self.cards={}
        for device in p.raw(p.A/'checks/devices.json'):
            if only is not None and only!=device['id']:
                continue
            handle=C.c_void_p()
            p.check(self.lib.nvmlDeviceGetHandleByUUID(device['uuid'].encode(),C.byref(handle))==0,'NVML UUID')
            self.cards[device['id']]=handle
        class Proc(C.Structure):
            _fields_=[('pid',C.c_uint),('used',C.c_uint64),('gpu',C.c_uint),('compute',C.c_uint)]
        self.buffer=(Proc*512)()

    def sample(self,pid):
        result={}
        for i,handle in self.cards.items():
            for key,query in [('C',self.lib.nvmlDeviceGetComputeRunningProcesses_v3),
                              ('G',self.lib.nvmlDeviceGetGraphicsRunningProcesses_v3)]:
                n=C.c_uint(512)
                p.check(query(handle,C.byref(n),self.buffer)==0,'NVML device scan failure')
                for v in self.buffer[:n.value]:
                    if v.pid==pid:
                        result.setdefault(i,{})[key]=v.used>>20
        return result


def child(gpu):
    root=Path.cwd()
    p.check(root==Path(os.environ['OUT']) and root.is_relative_to(p.HERE/'tmp'),'probe cwd')
    protect(root)
    if os.environ.get('R19A_VK_ICD'):
        os.environ['VK_ICD_FILENAMES']=os.environ['R19A_VK_ICD']
    isolated_mode=os.environ.get('R19A_PROBE_SCOPE')=='isolated'
    if isolated_mode:
        from device_scope import restrict
        dev=next(v for v in p.raw(p.A/'checks/devices.json') if v['id']==gpu)
        restrict(dev)
    watch=Watch(only=gpu if isolated_mode else None)
    def stage(label):
        use=watch.sample(os.getpid())
        modules=sorted({Path(line.split()[-1]).name for line in Path('/proc/self/maps').read_text().splitlines()
                        if any(s in line for s in ('libvulkan','libEGL','libGLX'))})
        print('DEVICE',json.dumps(dict(stage=label,pid=os.getpid(),gpu=gpu,use=use,modules=modules)),flush=True)
        if set(use)-{gpu}:
            raise RuntimeError('foreign graphics/compute context at '+label)
        return use
    stage('before_native')
    sys.path.insert(0,str(p.A/'src'))
    nt=_module('_a_v2_probe_native',p.B/'eval_lease/native_twin.py')
    import twin_render
    from worker import describe
    from simulator import _install_guard
    target=p.signed(p.OUT/'screen/000-000.json')['scene']
    _install_guard(nt,[target])
    stage('before_sapien')
    real_bind=twin_render.bind
    def bind():
        import sapien
        import sapien.core
        stage('import_sapien')
        device=real_bind()
        stage('bind_sapien')
        return device
    twin_render.bind=bind
    watch_planner=nt.watch_planner
    def planner(cls):
        stage('torch_curobo')
        return watch_planner(cls)
    nt.watch_planner=planner
    config=nt._configuration
    def configuration(*args):
        stage('script_eval_policy')
        return config(*args)
    nt._configuration=configuration
    real=nt._loop
    seen=[]
    def audit(script,env,args,limit,count,start,plan,commit,trace,verify_prefix=None):
        stage('before_setup')
        def verify(i,text,meta,obs):
            actual=dict(meta,instruction=text,initial_obs=describe('twin',obs),fields=describe('twin',obs,True))
            use=stage('first_observation')
            p.check(i==0 and actual==target and set(use[gpu])=={'C','G'},'000-000 native replay drift')
            seen.append(p.digest(actual))
            print('EXACT',json.dumps(dict(name='000-000',scene=p.digest(actual),
                                         instruction=text,initial_obs=actual['initial_obs'])),flush=True)
        return real(script,env,args,limit,count,start,plan,commit,trace,verify)
    nt._loop=audit
    def forbidden(*args):
        raise RuntimeError('unexpected policy invocation')
    nt.run('adjust_bottle',1,forbidden,forbidden,start=1,condition='clean')
    stage('native_return')
    p.check(seen==[p.digest(target)],'incomplete native verification')


def run(gpu,mode,fd):
    p.check(os.environ.get('R19A_LEASE'),'outer lease required')
    device=next(d for d in p.raw(p.A/'checks/devices.json') if d['id']==gpu)
    p.check(device['uuid']==os.environ.get('CUDA_VISIBLE_DEVICES'),'probe UUID')
    watch=Watch()
    tag=f'gpu-{gpu}-{mode}-{time.time_ns()}'
    folder=p.HERE/'checks'/tag
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=p.HERE/'tmp',prefix='device-') as root:
        env=isolated(root,device)
        env.update(R19A_DEVICE_PROBE=str(Path(__file__).resolve()),R19A_PROBE_SCOPE=mode)
        if mode=='mesa':
            env['__EGL_VENDOR_LIBRARY_FILENAMES']=MESA
        if mode=='egl':
            env['R19A_VK_ICD']=str(p.HERE/'binding/nvidia_headless.json')
            env['__EGL_VENDOR_LIBRARY_FILENAMES']='/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
        script='set -eu; source "$OUT/src/twin_env.sh"; exec "$OUT/env/twin/bin/python" -Bu "$R19A_DEVICE_PROBE" --child --gpu "$R13_GPU"'
        peaks={}
        foreign=[]
        print(folder,flush=True)
        with (folder/'probe.log').open('xb') as out,(folder/'nvml.jsonl').open('x') as audit:
            worker=subprocess.Popen(['bash','-c',script],cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,pass_fds=(fd,))
            print('PID',worker.pid,flush=True)
            try:
                while worker.poll() is None:
                    usage=watch.sample(worker.pid)
                    row=dict(time=time.time(),pid=worker.pid,usage=usage)
                    print(json.dumps(row),file=audit,flush=True)
                    if set(usage)-{gpu}:
                        foreign.append(row)
                        if len(foreign)>=2:
                            worker.terminate()
                            break
                    for i,types in usage.items():
                        for k,v in types.items():
                            peaks.setdefault(i,{})[k]=max(peaks.get(i,{}).get(k,0),v)
                    time.sleep(.3)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                code=worker.wait()
    log=folder/'probe.log'
    ok=not foreign and code==0 and 'EXACT ' in log.read_text(errors='replace')
    report=dict(mode=mode,status='PASS' if ok else 'FAILED',rc=code,foreign=foreign,
                gpu=gpu,uuid=device['uuid'],peaks=peaks,worker_pid=worker.pid,
                transcript=p.reference(log),nvml=p.reference(folder/'nvml.jsonl'),
                scored=False,entry=p.reference(Path(__file__).resolve()))
    p.put(folder/'report.json',report)
    print(json.dumps(report),flush=True)
    return 0 if ok else 65


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--mode',choices=['mesa','inherit','egl','isolated'],default='mesa')
    parser.add_argument('--child',action='store_true')
    args=parser.parse_args()
    if args.child:
        child(args.gpu)
    else:
        with (p.HERE/'expert.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.exit(run(args.gpu,args.mode,f.fileno()))
