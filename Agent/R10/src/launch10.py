"""R10 local ranks, resource admission, private ports and durable launch records."""
from common import *
from devices import now,MAP,env_for,check_proc
import socket,time,subprocess,fcntl,shlex,datetime
RUN=OUT/'runtime'
def log(name,rec):
    with (LOG/name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);print(json.dumps(rec,ensure_ascii=False),file=f,flush=True)
def resources():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    devices=[]
    for i,l in enumerate(raw.splitlines()):
        idx,u,free,used,util=l.split(', ')
        check_proc(i)
        assert int(idx)==i and u==MAP[i]['visible']
        devices.append(dict(gpu=i,uuid=u,free_MiB=int(free),used_MiB=int(used),util=int(util)))
    assert len(devices)==8
    return devices
def minimum(micro,gate=False):
    # One new process per device, never charge a second allocation for the same rank.
    if gate:peak={16:5.60,8:4.5,4:3.9}[micro]
    else:peak=read(C/'G2.json')['peak_reserved_GiB']+.16
    return int((peak+6.5)*1024+.999)
def ddp(micro,script,args,tag,lockfd):
    devs=resources();threshold=minimum(micro,script=='isolate10.py')
    log('admission.jsonl',dict(utc=now(),label=tag,micro=micro,minimum=threshold,devices=devs))
    if min(d['free_MiB'] for d in devs)<threshold:return 75
    env=env_for(list(range(8)))
    with socket.socket() as a,socket.socket() as b:
        for sock in (a,b):sock.bind(('127.0.0.1',0))
        port=a.getsockname()[1]
        env.update(NCCL_RAS_ADDR=f'127.0.0.1:{b.getsockname()[1]}',NCCL_DEBUG='WARN',NCCL_ALGO='Ring',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    prog=[os.environ['TRAIN'],'-m','torch.distributed.run','--nproc_per_node=8','--master_addr=127.0.0.1',f'--master_port={port}','--max_restarts=0','src/'+script,*args]
    return invoke(prog,env,tag,lockfd)
def invoke(prog,env,tag,lockfd):
    path=LOG/f'{tag}_{time.time_ns()}.log'
    start=time.monotonic()
    with path.open('xb') as f:
        proc=subprocess.Popen(prog,env=env,start_new_session=True,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lockfd,))
        rec=dict(label=tag,command=shlex.join(prog),program=prog,cwd=str(OUT),pid=proc.pid,pgid=proc.pid,started=now(),output=str(path),
            env={k:env.get(k) for k in ['CUDA_VISIBLE_DEVICES','CUBLAS_WORKSPACE_CONFIG','NCCL_RAS_ADDR','NCCL_ALGO','OMP_NUM_THREADS']})
        log('commands.jsonl',rec);save(LOG/'active.json',rec)
        print('LAUNCH',now(),tag,path,flush=True)
        rc=proc.wait()
    log('execution.jsonl',dict(**rec,elapsed=time.monotonic()-start,ended=now(),rc=rc))
    if rc and any(k in path.read_text(errors='replace')[-90000:] for k in ('CUDA out of memory','OutOfMemoryError','assert free > 6 * 2**30','insufficient memory')):return 75
    return rc
if __name__=='__main__':
    with (RUN/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert (C/'G0.json').exists() and not (C/'G2.json').exists()
        m=int(sys.argv[1]);sys.exit(ddp(m,'isolate10.py',[str(m)],'G2',lock.fileno()))
